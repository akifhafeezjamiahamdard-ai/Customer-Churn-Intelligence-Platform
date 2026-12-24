# AI-Driven Customer Churn Prediction & Customer Intelligence Platform

A machine-learning project that helps analyse customer churn risk and explore customer behaviour through an interactive Streamlit dashboard.

## Project Overview

Customer churn happens when a customer stops using a company's service. This project uses customer account and service information to build machine-learning models that estimate whether a customer is likely to leave.

The project includes a Streamlit dashboard for exploring customer information, reviewing churn predictions, and analysing customer groups.

## Main Features

- Customer churn prediction using machine-learning models.
- Comparison of Logistic Regression, Random Forest, and Gradient Boosting.
- Customer segmentation using K-Means clustering.
- Interactive dashboard built with Streamlit.
- Customer and churn analytics.
- High-risk customer review.
- What-if analysis.
- Batch scoring and report export features provided by the dashboard.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- FPDF / fpdf2 for PDF report generation

## Dataset

The project uses `customer_churn.csv`.

The dataset contains 7,043 rows and 21 columns before cleaning. The project code removes rows with blank `TotalCharges` values before model preparation. The code is set up to use 30 encoded input features.

**Data note:** Before publishing the dataset publicly, check the original dataset source and its redistribution terms. If you do not have permission to redistribute it, do not commit the CSV file. Instead, add instructions explaining where users can obtain it.

## Machine-Learning Approach

1. Load the customer dataset.
2. Clean records with blank `TotalCharges` values.
3. Prepare customer data for machine learning.
4. Convert categorical values into numerical features.
5. Split the data into training and testing sets using an 80/20 split.
6. Train and compare Logistic Regression, Random Forest, and Gradient Boosting models.
7. Use Logistic Regression as the main prediction model in the project.
8. Use K-Means to group customers into four segments.

The project code defines the main model and workflow. Actual model-performance scores should be reported only after running the project and checking its output.

## Project Structure

```text
customer-churn-intelligence/
├── main.py
├── dashboard.py
├── customer_churn.csv
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
└── screenshots/
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-intelligence
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your repository URL.

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Project

Keep `main.py`, `dashboard.py`, and the dataset file in the project folder. Then run:

```bash
streamlit run dashboard.py
```

Streamlit will show a local URL in the terminal. Open that URL in your browser.

## Screenshots

Add genuine screenshots of your running project in the `screenshots/` folder. Suggested screenshots:

- `overview.png` — dashboard overview
- `prediction.png` — customer churn prediction
- `analytics.png` — customer analytics
- `model-performance.png` — model comparison or evaluation

Do not use sample images from other projects as screenshots of this application.

## Current Project Settings

| Setting | Value |
|---|---|
| Main prediction model | Logistic Regression |
| Train/test split | 80/20 |
| Encoded input features | 30 |
| K-Means customer segments | 4 |
| Original dataset size | 7,043 rows |
| Rows after removing blank `TotalCharges` values | 7,032 |

## Future Improvements

- Add automated tests for the data and prediction pipeline.
- Add clearer model evaluation reports.
- Add data validation and input checks.
- Add deployment instructions for a hosted version.

## Author

**Akif Hafeez**

B.Tech Computer Science and Engineering

---

This project was developed for academic learning and demonstration. Prediction results should be evaluated before using them for real business decisions.


### 1. Dashboard Overview
<img width="1467" height="803" alt="overview" src="https://github.com/user-attachments/assets/40e500ec-ef61-464c-a3d8-34f12ceaa2f3" /> 

### 2. Customer Churn Prediction
<img width="868" height="798" alt="prediction" src="https://github.com/user-attachments/assets/616c6697-c7ad-475d-921c-46d3feafd162" />

### 3. Analytics Dashboard
<img width="647" height="823" alt="analytics" src="https://github.com/user-attachments/assets/cdfcd768-748f-410f-9782-e3c170c1058f" />

### 4. Model Performance
<img width="735" height="824" alt="model-performance" src="https://github.com/user-attachments/assets/42106d92-12f3-4521-8e4a-176e6405c8be" />




