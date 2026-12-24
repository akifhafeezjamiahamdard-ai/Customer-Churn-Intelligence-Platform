# AI-Driven Customer Churn Prediction & Customer Intelligence Platform

## 1. Project Introduction

The **AI-Driven Customer Churn Prediction & Customer Intelligence Platform** is an end-to-end machine learning and interactive analytics application designed to help subscription-based businesses understand, predict, and act on customer churn.

Customer churn occurs when an existing customer cancels or stops using a company's service. Acquiring a new customer is typically far more expensive than retaining an existing one. Rather than stopping at a simple "Yes/No" prediction, this platform transforms raw customer data into actionable intelligence by answering four core business questions:

1. **Which customers are likely to leave?** (Leaving probability and risk tier)
2. **Why is the customer at risk?** (Machine learning feature contributions and rule-based business risk signals)
3. **Which customers should we prioritize?** (0–100 Retention Priority Score)
4. **What can the business do about it?** (Structured retention recommendations and an interactive What-If simulator)

---

## 2. Problem Statement

Many organizations possess rich historical customer data—such as tenure, contract types, subscribed services, payment methods, and billing amounts—yet struggle to translate it into proactive retention strategies. Traditional reporting only reveals *who has already left* (reactive analysis) rather than identifying *who is about to leave* (proactive intervention).

Furthermore, "black-box" machine learning predictions are difficult for non-technical business teams to trust or act upon. Businesses need a unified system that combines accurate churn prediction, transparent feature-level explanations, customer segmentation, and decision-support tools in one accessible interface.

---

## 3. Project Objectives

* **Predict Churn Risk:** Estimate the probability of a customer leaving using supervised machine learning models and categorize them into clear risk bands (Low, Medium, and High).
* **Ensure Model Transparency:** Use an explainable primary model (Logistic Regression) so business users can see which specific factors push a customer's prediction toward leaving or staying.
* **Segment the Customer Base:** Group customers into meaningful segments using unsupervised clustering (K-Means) based on tenure and monthly charges.
* **Prioritize Outreach:** Combine churn probability with key business value and risk factors into a unified 0–100 Retention Priority Score.
* **Enable Interactive Exploration:** Provide a modern web dashboard featuring interactive visualizations, a What-If retention simulator, batch CSV scoring, a retention ROI planner, and downloadable PDF/CSV reports.
* **Maintain Pipeline Consistency:** Keep all machine learning logic centralized in a single module (`main.py`) so the training script, dashboard, simulator, and exported reports always share the exact same preprocessing and model.

---

## 4. Main Features

The platform is delivered through an 8-tab interactive **Streamlit** dashboard (`dashboard.py`) backed by the centralized ML engine (`main.py`):

* **Overview Tab:** Executive KPI cards, a visual 10-step platform workflow, dynamically calculated AI Business Insights, churn breakdown charts (donut, bar, and heatmaps), segment distribution, and a top-4 Watchlist of highest-priority customers.
* **Prediction Tab:** Allows users to enter any custom customer profile (or load prebuilt *at-risk* and *loyal* examples) to generate a complete Customer Intelligence Report—including leaving probability, risk level, priority score breakdown, ML explanation, business signals, recommendations, and downloadable PDF export.
* **Customer 360° Tab:** Search and inspect any existing customer from the dataset to view their complete profile, segment, risk ring, model explanations, and retention plan.
* **What-If Retention Simulator:** Test hypothetical changes—such as upgrading a month-to-month contract to a two-year plan, switching to automatic payments, or adding online security/tech support—and watch the model's estimated leaving probability and priority score update in real time. Includes one-click presets and a single-lever impact chart. *(Includes explicit warnings that price what-ifs are unreliable due to multicollinearity in the dataset.)*
* **High-Risk Command Center:** A filterable, searchable, and sortable table of customers with filters for risk level, retention priority, segment, contract, and internet service, plus summary metrics, CSV export, and inline customer inspection.
* **Analytics Center:** Interactive Plotly visualizations exploring churn rates by contract, internet service, payment method, and tech support, along with dynamic feature comparison charts, tenure/charge distributions, box plots, segment heatmaps, and priority breakdowns.
* **Model Performance Tab:** Side-by-side comparison of Logistic Regression, Random Forest, and Gradient Boosting using the same unseen test split, complete with interactive ROC curves, an adjustable-threshold confusion matrix, global Logistic Regression coefficient rankings, and plain-English metric explanations.
* **Action Center:** Includes an interactive **Retention ROI Planner** (to estimate campaign cost, expected saved revenue, and net gain), full **Customer Risk Report** CSV downloads, and **Batch Scoring** (upload any matching CSV to score multiple customers at once using a downloadable template).

---

## 5. Technologies and Libraries Used

| Category | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Language** | Python | Core programming language for data processing, ML, and UI |
| **Data Manipulation** | Pandas, NumPy | Loading CSV data, cleaning, one-hot encoding, and numerical computation |
| **Machine Learning** | Scikit-learn | Model training (Logistic Regression, Random Forest, Gradient Boosting), K-Means clustering, scaling, train-test split, and evaluation metrics |
| **Frontend / Dashboard** | Streamlit | Building the interactive multi-tab web application |
| **Visualization** | Plotly | Interactive dark-themed charts (bar, donut, gauge, ROC curve, confusion matrix, histogram, box plot, heatmap) |
| **PDF Generation** | FPDF2 | Generating downloadable single-customer PDF risk reports |

---

## 6. Dataset Description

The platform uses the **IBM Telco Customer Churn** dataset (`customer_churn.csv`):

* **Original Dimensions:** 7,043 rows (customers) and 21 columns.
* **Cleaned Dimensions:** 7,032 rows after removing 11 brand-new customers (`tenure = 0`) with blank `TotalCharges` values and deduplicating by `customerID`.
* **Encoded Features:** 30 numerical features used for machine learning (created via one-hot encoding with `drop_first=True`).
* **Feature Categories:**
  * *Demographics:* `gender`, `SeniorCitizen`, `Partner`, `Dependents`
  * *Account & Billing:* `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
  * *Subscribed Services:* `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
  * *Identifier & Target:* `customerID` (identifier) and `Churn` (`Yes` / `No`, converted to binary `ChurnFlag` 1 / 0)

---

## 7. Machine Learning Models Used

All three supervised classification models are trained and evaluated on the exact same stratified 80:20 train-test split:

1. **Logistic Regression *(Main Model)*:** Chosen as the primary engine powering the platform because it is fast, well-calibrated for probability estimates, and directly explainable feature by feature through standardized coefficients.
2. **Random Forest Classifier:** An ensemble of decision trees trained on bootstrapped data subsets to capture non-linear feature interactions for comparison.
3. **Gradient Boosting Classifier:** A sequential ensemble method that builds shallow decision trees where each new tree corrects errors made by previous ones.

In addition, the platform applies unsupervised learning:

4. **K-Means Clustering (`n_clusters=4`):** Segments customers into 4 distinct groups based on standardized `tenure` and `MonthlyCharges`, automatically labeled from each cluster's real calculated averages.

---

## 8. Project Architecture

The repository is structured around three primary files to maintain a clean separation between data, machine learning logic, and presentation:

```text
customer-churn-platform/
├── customer_churn.csv      # Raw dataset (7,043 rows × 21 columns)
├── main.py                 # Centralized ML pipeline, scoring, clustering, PDF/CSV export & self-checks
└── dashboard.py            # Streamlit interactive dashboard & Plotly visualizations
```

### Data & Execution Flow
1. **`customer_churn.csv`** is ingested and cleaned by `main.py` (7,032 usable rows).
2. **`main.py`** handles one-hot encoding (30 features), stratified 80:20 splitting, feature scaling (`StandardScaler` fit on training data only), model training/comparison, K-Means segmentation, Retention Priority scoring, rule-based business signals, and recommendation generation.
3. **`dashboard.py`** imports `main.py` as `engine`, caches the trained pipeline using `@st.cache_resource`, and renders all 8 interactive tabs, Plotly charts, What-If simulations, batch scoring, and PDF/CSV downloads.

---

## 9. Installation and Execution Overview

### Prerequisites
* Python 3.9 or higher recommended
* `pip` package manager

### Setup & Installation
1. Clone the repository and navigate into the project directory:
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```
2. Install the required Python libraries:
   ```bash
   pip install numpy pandas scikit-learn streamlit plotly fpdf2
   ```
3. Ensure `customer_churn.csv`, `main.py`, and `dashboard.py` are in the same directory.

### Running the Project
* **Run the ML Pipeline Only (CLI mode with self-checks and CSV exports):**
  ```bash
  python main.py
  ```
  This executes data cleaning, trains and compares all three models, runs K-Means clustering, prints insights, exports `customer_risk_report.csv`, `model_comparison.csv`, and `customer_segment_summary.csv`, and runs automated self-checks.

* **Launch the Interactive Web Dashboard:**
  ```bash
  streamlit run dashboard.py
  ```
  This starts the local Streamlit server and opens the platform in your web browser.

---

## 10. Real-World Applications

* **Telecommunications:** Identify subscribers on month-to-month contracts or fiber optic plans who are likely to switch carriers, and offer targeted contract incentives or tech support bundles.
* **SaaS & Subscription Platforms:** Monitor early-tenure users (first 12 months) and prioritize onboarding check-ins for accounts showing elevated churn risk.
* **Customer Success & Retention Teams:** Use the 0–100 Retention Priority Score and High-Risk Command Center to allocate limited retention budgets toward high-value, urgent-priority accounts first.
* **Executive Planning:** Use the Retention ROI Planner to evaluate whether a proposed discount or outreach campaign is financially viable before launching it.

---

## 11. Limitations and Future Scope

### Limitations
* **Correlation vs. Causation:** Predictions, feature contributions, and business insights reflect statistical patterns in the historical dataset; they do not prove the exact root cause of why a customer leaves.
* **Unreliable Price What-Ifs:** In this dataset, `MonthlyCharges` moves strongly with the number of subscribed add-on services. As a result, Logistic Regression can assign a negative weight to monthly price, occasionally causing a simulated price cut to show *increased* churn risk. Contract, support, security, and payment levers are more reliable for scenario testing.
* **Probabilities, Not Guarantees:** Risk scores are model estimates rather than certainties, and recommended actions do not guarantee customer retention.
* **Static Snapshot Data:** The dataset represents a single point-in-time snapshot without longitudinal behavioral logs (such as support ticket text, call frequency, or app login trends).

### Future Scope
* **Model Explainability Enhancements:** Integrate SHAP (SHapley Additive exPlanations) to provide feature-level explanations for tree-based models (Random Forest and Gradient Boosting).
* **Real-Time Data Integration:** Connect the pipeline to live CRM databases or REST APIs for automated, scheduled churn scoring.
* **Time-Series & Behavioral Features:** Incorporate customer interaction logs, complaint history, and billing delay patterns to improve predictive context.
* **Causal Inference:** Apply uplift modeling to accurately measure the true causal effect of price discounts and retention offers.
