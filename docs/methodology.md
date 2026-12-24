# Methodology — AI-Driven Customer Churn Prediction & Customer Intelligence Platform

This document explains the end-to-end technical workflow implemented in `main.py` and surfaced through `dashboard.py`, written in clear and accessible language.

---

## 1. Dataset Collection and Description

The platform operates on the **IBM Telco Customer Churn** dataset (`customer_churn.csv`). Each row represents a single telecom customer, and the columns describe their demographics, subscribed services, account terms, billing amounts, and whether they left the company (`Churn`).

* **Original dataset size:** 7,043 rows × 21 columns
* **Identifier column:** `customerID` (excluded from model training; used for tracking, deduplication, and search)
* **Target column:** `Churn` (`Yes` / `No`), mapped to a binary numeric target `ChurnFlag` (`1` for Yes, `0` for No)
* **Raw input features (19 total):**
  * **Numeric (3):** `tenure`, `MonthlyCharges`, `TotalCharges`
  * **Binary indicator (1):** `SeniorCitizen` (0 or 1)
  * **Categorical (15):** `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`

---

## 2. Data Cleaning and Preprocessing

Before any model training occurs, `load_and_clean_data()` validates and cleans the raw CSV file:

1. **Column Validation:** Strips whitespace from column names and verifies that all required columns (`customerID`, `Churn`, and the 19 raw features) exist.
2. **Type Conversion:** Converts `TotalCharges` and `MonthlyCharges` explicitly to numeric values using `pd.to_numeric(..., errors="coerce")`, turning blank strings into `NaN` (missing values).
3. **Deduplication:** Removes any duplicate records based on `customerID` and resets the DataFrame index.
4. **Target Standardization:** Normalizes the `Churn` text values (`"yes"`, `"1"`, `"true"`) into a clean binary `ChurnFlag` (0/1) while retaining human-readable `"Yes"`/`"No"` labels for charts.

Additionally, for single-customer predictions and What-If simulations, `normalize_customer()` enforces dataset consistency rules:
* If `InternetService == "No"`, all six internet add-ons (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) are automatically set to `"No internet service"`.
* If `PhoneService == "No"`, `MultipleLines` is automatically set to `"No phone service"`.
* If `TotalCharges` is missing for a custom profile, it is calculated as `tenure × MonthlyCharges`.

---

## 3. Handling Missing Values

In the raw dataset, **11 rows** correspond to brand-new customers (`tenure = 0`) whose `TotalCharges` field is blank. Because these customers have no billing history yet, they are removed using `dropna(subset=["TotalCharges", "MonthlyCharges"])`.

* **Rows before cleaning:** 7,043
* **Rows removed:** 11
* **Rows after cleaning:** **7,032**

In batch scoring (`score_customers()`), rows with missing values across any of the 19 required raw features are similarly dropped prior to encoding and prediction.

---

## 4. Categorical Data Encoding

Machine learning algorithms require numerical inputs, so text categories (such as `"Month-to-month"`, `"One year"`, `"Two year"`) must be converted into binary 0/1 columns using **one-hot encoding**.

* **During Training (`build_training_matrix()`):**
  `pd.get_dummies(df[RAW_FEATURES], drop_first=True, dtype=int)` is applied. Setting `drop_first=True` drops one baseline category per categorical column to prevent redundant, perfectly correlated columns (the "dummy variable trap"). This produces exactly **30 encoded features**.
* **During Prediction (`encode_customers()`):**
  Applying `drop_first=True` to a single customer would mistakenly erase all of their categorical values. Instead, the platform runs `pd.get_dummies()` without dropping categories and then calls `.reindex(columns=feature_columns, fill_value=0)` to match the exact 30 training columns. This guarantees 100% consistency between training, batch scoring, single-customer prediction, and What-If simulation.

---

## 5. Feature Preparation

To prevent features with large numeric ranges (like `TotalCharges`, which can reach thousands of dollars) from dominating features with small ranges (like 0/1 flags or `tenure`), the platform applies **`StandardScaler`** from Scikit-learn.

Standardization transforms each feature so that it has a mean of 0 and a standard deviation of 1:

$$z = \frac{x - \mu}{\sigma}$$

**Preventing Data Leakage:** The scaler is fit **only** on the training data (`StandardScaler().fit(X_train)`). The resulting mean ($\mu$) and standard deviation ($\sigma$) are then used to transform both the training set and the unseen test set, ensuring that test-set information never leaks into training.

---

## 6. Train-Test Split (80:20)

The cleaned dataset of 7,032 customers is divided into two disjoint subsets using `train_test_split`:

* **Training Set (80%):** Used to fit the scaler and train the classification models.
* **Testing Set (20%):** Held out completely during training to provide an honest evaluation on unseen customers.
* **Stratification (`stratify=y`):** Preserves the exact same proportion of churned vs. non-churned customers in both the training and test sets.
* **Reproducibility (`random_state=42`):** Ensures the same split is generated every time the pipeline runs.

---

## 7. Logistic Regression *(Main Classification Model)*

**Logistic Regression** is a linear classification algorithm that estimates the probability that a customer belongs to the churn class (`1`) by passing a weighted sum of input features through the sigmoid function, outputting a value strictly between `0` and `1`.

* **Configuration:** `LogisticRegression(max_iter=2000, random_state=42)`
* **Why it is the main model:** Unlike complex tree ensembles, Logistic Regression provides direct, transparent feature-level explanations. For any individual customer, the platform computes:
  $$\text{Contribution} = \text{Standardized Feature Value} \times \text{Model Coefficient}$$
  * A **positive contribution** pushes the prediction *toward leaving*.
  * A **negative contribution** pushes the prediction *toward staying*.
  * Inactive one-hot categories (value `0`) are hidden so users only see factors that actually apply to that customer.

---

## 8. Random Forest

**Random Forest** is an ensemble learning algorithm that builds many independent decision trees on random subsets of the training data and features, then averages their predictions to reduce overfitting and capture non-linear interactions.

* **Configuration:** `RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)`
* **Role in the platform:** Trained and evaluated on the exact same 80:20 split as Logistic Regression to benchmark predictive performance in the **Model** tab.

---

## 9. Gradient Boosting

**Gradient Boosting** is a sequential ensemble method that builds shallow decision trees one after another. Each new tree focuses on correcting the residual prediction errors made by the combined previous trees.

* **Configuration:** `GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42)`
* **Role in the platform:** Trained and evaluated alongside Logistic Regression and Random Forest on the same split to compare metrics and ROC curves.

---

## 10. K-Means Clustering (4 Customer Segments)

In addition to predicting churn, the platform performs unsupervised customer segmentation using **K-Means Clustering** to group similar customers together without using the churn label.

* **Input Features:** `tenure` and `MonthlyCharges` (standardized with a dedicated `StandardScaler`).
* **Configuration:** `KMeans(n_clusters=4, n_init=10, random_state=42)`
* **Automatic Naming:** Each of the 4 clusters is labeled directly from its calculated average `tenure` and average `MonthlyCharges` relative to the dataset medians:
  * **New / High-Charge Customers** (below median tenure, at or above median charge)
  * **New / Lower-Charge Customers** (below median tenure, below median charge)
  * **Loyal / High-Value Customers** (at or above median tenure, at or above median charge)
  * **Loyal / Standard-Value Customers** (at or above median tenure, below median charge)
  * *(If two clusters fall into the same quadrant, the code appends `(Group 1)` and `(Group 2)` to guarantee unique names.)*
* **Quality Check:** Segmentation quality is measured using the **Silhouette Score** on a random sample of up to 2,000 customers.

---

## 11. Model Evaluation Metrics

Because customer churn datasets are typically imbalanced (most customers stay), **accuracy alone can be misleading**. All three classification models are evaluated on the unseen 20% test set using five standard metrics:

* **Accuracy:** The overall proportion of customers correctly classified as staying or leaving.
* **Precision:** Out of all customers predicted to leave, the proportion who actually left. High precision reduces wasted retention offers.
* **Recall:** Out of all customers who actually left, the proportion the model successfully caught. High recall prevents missed churners.
* **F1 Score:** The harmonic mean of Precision and Recall, providing a single balanced score for imbalanced data.
* **ROC-AUC:** Measures how well the model separates churners from non-churners across all probability thresholds (0.5 is random guessing; 1.0 is perfect separation).

The platform also generates a **Confusion Matrix** showing True Negatives (correctly predicted stayed), False Positives (false alarms), False Negatives (missed churners), and True Positives (caught churners), with an interactive decision threshold slider (default `0.50`) in the dashboard.

*(Note: Specific metric scores are computed dynamically when running `main.py` or `dashboard.py` and are intentionally not hard-coded here.)*

---

## 12. Churn Risk Classification (Low, Medium, High)

Raw churn probabilities (0% to 100%) are converted into three intuitive risk bands by `get_risk_level()` and `risk_levels()`:

| Risk Band | Probability Range | Default Meaning |
| :--- | :--- | :--- |
| **Low Risk** | Below 30% (`< 0.30`) | Customer shows low estimated likelihood of leaving |
| **Medium Risk** | 30% to below 60% (`0.30` to `< 0.60`) | Moderate estimated risk; worth monitoring |
| **High Risk** | 60% and above (`≥ 0.60`) | High estimated risk; prime candidate for retention outreach |

*In the Streamlit dashboard sidebar, users can interactively adjust the Medium and High risk threshold sliders, and all KPIs, charts, and tables update dynamically.*

### Retention Priority Score (0–100)
Alongside risk bands, the platform computes a **0–100 Retention Priority Score** combining five weighted business factors:
* **Leaving probability:** up to 50 points (from Logistic Regression)
* **Customer value:** up to 20 points (normalized `MonthlyCharges`)
* **Early tenure:** up to 10 points (exponentially decaying over ~24 months)
* **Contract risk:** up to 10 points (Month-to-month = 10, One year = 5, Two year = 0)
* **Other risk indicators:** up to 10 points (no tech support, no online security, fiber optic service, electronic check payment)

Priority levels are mapped as: **0–29 Low**, **30–49 Medium**, **50–74 High**, and **75–100 Urgent**.

---

## 13. Prediction Workflow

When analyzing a single customer (in the Prediction tab, Customer 360° tab, or PDF export) or running a What-If simulation, `analyze_customer()` executes the following pipeline:

1. **Normalize Profile:** Enforce dataset rules via `normalize_customer()` (e.g., internet add-ons when `InternetService == "No"`).
2. **Encode Features:** Convert the 19 raw inputs into the exact 30 training columns via `encode_customers()`.
3. **Scale Features:** Apply the pre-fitted `StandardScaler` learned from the training split.
4. **Predict Probability:** Compute the leaving probability using the trained Logistic Regression model (`predict_proba`).
5. **Assign Risk Level:** Classify the probability as Low, Medium, or High Risk.
6. **Assign Customer Segment:** Predict one of the 4 K-Means clusters using standardized `tenure` and `MonthlyCharges`.
7. **Compute Retention Priority Score:** Calculate the 0–100 weighted priority score and corresponding level (Low, Medium, High, Urgent).
8. **Generate ML Explanations:** Extract the top active positive (pushing toward leaving) and negative (pushing toward staying) feature contributions.
9. **Evaluate Business Rules:** Match the customer against predefined rule-based business risk signals (separate from ML explanations) and generate prioritized retention recommendations.
10. **Simulate or Export:** Optionally test changes via `what_if_simulation()` or export the complete summary as a formatted PDF using `build_customer_pdf()`.

---

## 14. System Limitations

* **Multicollinearity in Price Simulations:** Because `MonthlyCharges` strongly correlates with the number of subscribed add-on services in this dataset, Logistic Regression can assign a negative weight to monthly charges. Consequently, simulating a price cut in the What-If tool can occasionally cause the predicted churn risk to rise. Decisions should prioritize contract, support, security, and payment levers rather than raw price changes.
* **Patterns, Not Proof of Cause:** Both Logistic Regression feature contributions and rule-based business signals describe historical associations, not proven cause-and-effect relationships.
* **Rule-Based Recommendations:** Retention recommendations are generated from predefined domain rules rather than learned causal uplift models, so their expected goals are not guaranteed outcomes.
* **Dataset Scope:** The model is trained solely on the static IBM Telco dataset (7,032 rows after cleaning). Performance and segment definitions may differ if applied to a different industry or changing market conditions without retraining.
