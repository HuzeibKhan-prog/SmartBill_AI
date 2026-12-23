# ⚡ SmartBill AI – Smart Electricity Bill Prediction & Overload Alert System

SmartBill AI is a machine learning-based web application that predicts a household's next month's electricity consumption and estimated electricity bill. It also identifies the possibility of high electricity usage and generates alerts to help users monitor and manage their electricity consumption.

The system uses **Linear Regression** to predict future electricity consumption and **Logistic Regression** to classify whether a household is at high-consumption risk.

## 🚀 Features

- **User Registration & Login:** Secure user authentication.
- **Electricity Consumption Prediction:** Predicts next month's electricity usage in kWh.
- **Bill Estimation:** Calculates the estimated electricity bill based on predicted consumption and tariff.
- **High Usage Alert:** Identifies households that may exceed the defined consumption threshold.
- **Dashboard:** Displays consumption predictions, estimated bills, and usage information.
- **Prediction History:** Stores and displays previous prediction records.
- **Data Visualization:** Graphs for understanding electricity consumption and model performance.
- **Admin Panel:** Provides administrative access to manage the application.
- **PDF Report:** Supports downloadable prediction reports.

## 🤖 Machine Learning Algorithms

### 1. Linear Regression
Used to predict the next month's electricity consumption in kWh based on household information and previous electricity usage.

### 2. Logistic Regression
Used to classify electricity consumption into normal usage or high-consumption risk.

### Model Evaluation

**Linear Regression:**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

**Logistic Regression:**
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Frontend | HTML, CSS, JavaScript, Bootstrap |
| Backend | Python, Flask |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Chart.js |
| Database | SQLite |
| Model Storage | Joblib |

## 📂 Project Structure

```text
SmartBill_AI/
│
├── app.py
├── train.py
├── dataset.csv
├── model.joblib
├── metrics.json
├── requirements.txt
├── README.md
│
├── static/
│   ├── style.css
│   ├── actual_vs_predicted.png
│   ├── confusion.png
│   └── roc.png
│
├── templates/
│   ├── admin.html
│   ├── auth.html
│   ├── base.html
│   ├── dashboard.html
│   ├── history.html
│   └── predict.html
│
└── app.db
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/HuzeibKhan-prog/SmartBill_AI.git
```

### 2. Open the Project Folder

```bash
cd SmartBill_AI
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the Machine Learning Models

```bash
python train.py
```

This generates the dataset, trained model, evaluation metrics, and visualization plots.

### 6. Run the Flask Application

```bash
python app.py
```

### 7. Open in Browser

```text
http://127.0.0.1:5000
```

## 📊 Dataset Information

The project currently uses a **synthetic dataset containing 3,000 household records** for training and testing the machine learning models.

The dataset includes household and electricity consumption information. The target variables include:

- `next_kwh` – Next month's electricity consumption.
- `bill` – Estimated electricity bill.
- `high_risk` – Indicates whether predicted consumption exceeds 400 kWh.

**Note:** Since the dataset is synthetic, model evaluation scores should not be considered proof of real-world prediction accuracy.

## 🔍 How the System Works

1. The user registers and logs into the application.
2. The user enters household details and previous electricity consumption.
3. Linear Regression predicts next month's electricity consumption.
4. The system estimates the electricity bill using the entered tariff.
5. Logistic Regression estimates the probability of high-consumption risk.
6. The dashboard displays the prediction, estimated bill, and usage alert.
7. The user can view previous predictions and reports.

## ⚠️ Project Limitations

- The current model is trained using synthetic household data.
- Bill estimation uses a flat tariff and does not include fixed charges or slab-based pricing.
- High-consumption alerts are based on the project's prediction rules, not actual electrical overload measurements.

## 🎯 Future Enhancements

- Integration with real electricity meter data.
- Use of real-world household electricity datasets.
- Support for different electricity tariff structures.
- Monthly and yearly consumption comparisons.
- More advanced machine learning models.
- Personalized electricity-saving recommendations.

## 👨‍💻 Project Information

**Project Name:** SmartBill AI – Smart Electricity Bill Prediction & Overload Alert System

**Project Type:** Machine Learning Based Web Application

**Academic Level:** TY BSc IT Final Year Project

**GitHub Repository:** https://github.com/HuzeibKhan-prog/SmartBill_AI

---

⭐ If you find this project useful, consider giving the repository a star.
