import io, json, secrets, sqlite3, sys, joblib, pandas as pd, matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from flask import Flask, g, request, session, redirect, render_template, flash, abort, send_file
from werkzeug.security import generate_password_hash, check_password_hash
from train import THRESHOLD, season

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)
models = joblib.load("model.joblib")
DB = "app.db"
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
  password TEXT NOT NULL, is_admin INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id),
  created TEXT DEFAULT CURRENT_TIMESTAMP, month INTEGER, inputs TEXT, current_kwh REAL,
  predicted_kwh REAL, bill REAL, probability REAL, high INTEGER);
"""
with sqlite3.connect(DB) as c:
    c.executescript(SCHEMA)

FIELDS = {  # name: (label, min, max, type)
    "members": ("Family members", 1, 20, int), "acs": ("Air conditioners", 0, 10, int),
    "fridges": ("Refrigerators", 0, 5, int), "hours": ("Daily usage hours", 0, 24, float),
    "month": ("Month to predict (1-12)", 1, 12, int), "prev1": ("Last month (kWh)", 0, 3000, float),
    "prev2": ("2 months ago (kWh)", 0, 3000, float), "prev3": ("3 months ago (kWh)", 0, 3000, float),
    "peak": ("Peak-hour usage (%)", 0, 100, float), "tariff": ("Tariff (₹ per kWh)", 1, 50, float)}

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB); g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close(_):
    if "db" in g: g.db.close()

@app.before_request
def guard():
    session.setdefault("csrf", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("csrf") != session["csrf"]:
        abort(400)
    if request.endpoint not in ("login", "register", "static") and "uid" not in session:
        return redirect("/login")

def tips(x, high):
    t = []
    if x["acs"]: t.append("Set the AC to 24-26 °C and clean its filter every month.")
    if x["peak"] > 35: t.append("Run the washing machine, iron and geyser outside peak hours.")
    if x["hours"] > 10: t.append("Switch off appliances at the socket to cut standby use.")
    if x["fridges"] > 1: t.append("Consider unplugging the second refrigerator if it is mostly empty.")
    if high: t.append("Check your meter weekly so you can act before the bill arrives.")
    return t + ["Replace old bulbs and fans with LED lights and BLDC fans."]

def predict(x):
    row = pd.DataFrame([{**x, "season": season(x["month"])}])
    kwh = max(0.0, float(models["lin"].predict(row)[0]))
    prob = float(models["log"].predict_proba(row)[0, 1])
    return kwh, kwh * x["tariff"], prob, int(prob >= .5 or kwh > THRESHOLD)

@app.route("/register", methods=["GET", "POST"])
@app.route("/login", methods=["GET", "POST"])
def login():
    new = request.path == "/register"
    if request.method == "POST":
        name, pw = request.form["username"].strip(), request.form["password"]
        if new:
            if not name or len(pw) < 6:
                flash("Enter a username and a password of at least 6 characters.")
            else:
                try:
                    db().execute("INSERT INTO users(username,password) VALUES(?,?)", (name, generate_password_hash(pw)))
                    db().commit(); flash("Account created. Log in now."); return redirect("/login")
                except sqlite3.IntegrityError:
                    flash("That username is taken. Choose another.")
        else:
            u = db().execute("SELECT * FROM users WHERE username=?", (name,)).fetchone()
            if u and check_password_hash(u["password"], pw):
                session.clear(); session.update(uid=u["id"], name=name, admin=u["is_admin"])
                return redirect("/")
            flash("Wrong username or password.")
    return render_template("auth.html", new=new)

@app.post("/logout")
def logout():
    session.clear(); return redirect("/login")

def mine():
    return db().execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC", (session["uid"],)).fetchall()

@app.route("/")
def dashboard():
    rows = mine()
    last = rows[0] if rows else None
    x = json.loads(last["inputs"]) if last else None
    return render_template("dashboard.html", p=last, x=x, limit=THRESHOLD,
                           tips=tips(x, last["high"]) if x else [])

@app.route("/predict", methods=["GET", "POST"])
def form():
    if request.method == "POST":
        try:
            x = {}
            for k, (label, lo, hi, kind) in FIELDS.items():
                x[k] = kind(request.form[k])
                if not lo <= x[k] <= hi: raise ValueError
        except ValueError:
            flash(f"{label} must be between {lo} and {hi}.")
        else:
            kwh, bill, prob, high = predict(x)
            db().execute("INSERT INTO predictions(user_id,month,inputs,current_kwh,predicted_kwh,bill,probability,high) VALUES(?,?,?,?,?,?,?,?)",
                         (session["uid"], x["month"], json.dumps(x), x["prev1"], kwh, bill, prob, high))
            db().commit()
            return redirect("/")
    return render_template("predict.html", fields=FIELDS)

@app.route("/history")
def history():
    return render_template("history.html", rows=mine())

@app.route("/report/<int:pid>")
def report(pid):
    p = db().execute("SELECT * FROM predictions WHERE id=? AND user_id=?", (pid, session["uid"])).fetchone() or abort(404)
    x = json.loads(p["inputs"])
    fig = Figure(figsize=(8.27, 11.69))
    text = [f"Prediction report for {session['name']}", f"Date: {p['created']} (UTC)", ""]
    text += [f"{FIELDS[k][0].replace('₹', 'Rs')}: {v}" for k, v in x.items()]
    text += ["", f"Predicted use: {p['predicted_kwh']:.0f} kWh", f"Estimated bill: Rs {p['bill']:.0f}",
             f"High-usage probability: {p['probability']:.0%}", "Status: " + ("High Usage Risk" if p["high"] else "Normal Usage"),
             "", "Estimate only. This is not an electrical safety measurement."]
    fig.text(.1, .95, "\n".join(text), va="top", fontsize=11)
    ax = fig.add_axes([.12, .08, .76, .3])
    ax.bar(["3 ago", "2 ago", "Last", "Predicted"], [x["prev3"], x["prev2"], x["prev1"], p["predicted_kwh"]])
    ax.set_ylabel("kWh")
    buf = io.BytesIO()
    with PdfPages(buf) as pdf: pdf.savefig(fig)
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name=f"report_{pid}.pdf", mimetype="application/pdf")

@app.route("/admin")
def admin():
    if not session.get("admin"): abort(403)
    users = db().execute("SELECT u.username, COUNT(p.id) n, SUM(p.high) h FROM users u LEFT JOIN predictions p ON p.user_id=u.id GROUP BY u.id").fetchall()
    return render_template("admin.html", users=users, metrics=json.load(open("metrics.json")))

if __name__ == "__main__":
    if sys.argv[1:2] == ["admin"]:  # python app.py admin <username>
        with sqlite3.connect(DB) as c: c.execute("UPDATE users SET is_admin=1 WHERE username=?", (sys.argv[2],))
        print("Done. Log in again.")
    else:
        app.run(debug=False)
