# Smart Electricity Bill Prediction & Overload Alert System

## Run
    pip install -r requirements.txt
    python train.py            # creates dataset.csv, model.joblib, metrics.json, plots
    python app.py              # open http://127.0.0.1:5000
    python app.py admin NAME   # make a registered user an admin
Internet is needed for Bootstrap and Chart.js.

## Architecture
Browser -> Flask routes -> validation -> Linear + Logistic pipelines -> SQLite -> dashboard / PDF
Files: train.py (data and ML), app.py (backend), templates/, static/.

## Database
users(id, username, password hash, is_admin) 1 --- many predictions(id, user_id, created, month,
inputs, current_kwh, predicted_kwh, bill, probability, high)

## Dataset
Synthetic, 3000 households, one row each. State this clearly in your report.
The UCI "Individual Household Electric Power Consumption" set is real but covers only one home,
so it lacks the household features needed here.
Columns: inputs, next_kwh (regression target), bill, high_risk (next_kwh > 400 kWh).

## ML steps
1. 3% missing values are added on purpose and filled with the median.
2. Numbers are standardised; season (from month) is one-hot encoded.
3. 80/20 stratified split. Pipelines fit on training data only, which prevents leakage.
4. next_kwh, bill and high_risk are never used as inputs.
5. Tariff is not a model feature: bill = predicted kWh x tariff (flat rate, no slabs or fixed charges).
Alert rule: probability >= 50% OR predicted kWh > 400.

## Test cases
| Test | Expected |
|---|---|
| 2 people, 0 AC, previous 150 kWh | Normal Usage |
| 6 people, 3 AC, summer, previous 600 kWh | High Usage Risk |
| Peak = 150% | Validation error |
| Wrong password | Login refused |
| Normal user opens /admin | 403 |

## Viva questions
- Why two models? Linear predicts a number (kWh); Logistic predicts a class probability.
- What is the sigmoid? 1/(1+e^-z), which maps any score to 0-1.
- MAE vs RMSE? RMSE penalises large errors more.
- Precision vs recall? Correct alerts among all alerts vs high users actually caught.
- What is data leakage? Test or target information reaching training.
- Main limitation? Synthetic data, so scores do not show real-world accuracy.
