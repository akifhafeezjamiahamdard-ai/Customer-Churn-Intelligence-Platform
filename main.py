

"""
AI-Driven Customer Churn Prediction & Customer Intelligence Platform
=====================================================================
main.py  ->  the complete machine-learning pipeline (no user interface).
dashboard.py imports this file, so the dashboard and this script always use
EXACTLY the same preprocessing, model, scoring and what-if logic.

Run the pipeline on its own:      python main.py
Run the dashboard:                streamlit run dashboard.py

The pipeline answers 4 business questions:
  1. Which customers are likely to leave?        -> leaving probability + risk level
  2. Why is the customer at risk?                -> ML explanation + business risk signals
  3. Which customers should we prioritise?       -> Retention Priority Score (0-100)
  4. What can the business do about it?          -> structured recommendations + what-if simulator

Sections
  STEP 1   Settings
  STEP 2   Data loading and cleaning
  STEP 3   Feature encoding (one function used everywhere -> no train/predict mismatch)
  STEP 4   Risk levels
  STEP 5   Retention Priority Score
  STEP 6   Customer segmentation (K-Means)
  STEP 7   Business risk signals + smart recommendations (rule based)
  STEP 8   Model training and comparison
  STEP 9   ML model explanation (Logistic Regression)
  STEP 10  Customer prediction, analysis and What-If simulator
  STEP 11  Full pipeline, reports and self-checks
"""

import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =============================================================================
# STEP 1 - SETTINGS
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "customer_churn.csv")

RANDOM_STATE = 42          # same seed everywhere -> reproducible results
TEST_SIZE = 0.20           # 80% training / 20% unseen test data
DECISION_THRESHOLD = 0.50  # probability at which a customer is classed as "will leave"
N_SEGMENTS = 4             # number of K-Means customer segments

# Risk levels (the dashboard sidebar lets the user change these two numbers)
LOW_MAX = 0.30             # below 30%  -> Low Risk
HIGH_MIN = 0.60            # 60% and above -> High Risk (in between = Medium Risk)

# Retention Priority Score: how many of the 100 points each factor can add
PRIORITY_WEIGHTS = {
    "Leaving probability": 50,   # what the ML model predicts
    "Customer value": 20,        # monthly charges = revenue we could lose
    "Early tenure": 10,          # newer customers are easier to lose
    "Contract risk": 10,         # month-to-month = no commitment
    "Other risk indicators": 10, # tech support / security / fiber / e-check
}
CONTRACT_RISK = {"Month-to-month": 1.0, "One year": 0.5, "Two year": 0.0}
TENURE_DECAY_MONTHS = 24         # early-tenure points fade smoothly over ~2 years

ID_COL = "customerID"
TARGET_COL = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
CATEGORICAL_FEATURES = [c for c in RAW_FEATURES if c not in NUMERIC_FEATURES + ["SeniorCitizen"]]
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                   "StreamingTV", "StreamingMovies"]

CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]
PAYMENT_OPTIONS = ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                   "Credit card (automatic)"]
PRIORITY_LEVELS = ["Low", "Medium", "High", "Urgent"]
RISK_LEVELS = ["Low Risk", "Medium Risk", "High Risk"]

FEATURE_LABELS = {
    "gender": "Gender", "Partner": "Partner", "Dependents": "Dependents",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract",
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
}
NUMERIC_LABELS = {"tenure": "Tenure (months)", "MonthlyCharges": "Monthly charges",
                  "TotalCharges": "Total charges", "SeniorCitizen": "Senior citizen"}


# =============================================================================
# STEP 2 - DATA LOADING AND CLEANING
# =============================================================================
def load_and_clean_data(path=DATA_FILE):
    """Read the CSV, fix data types and remove rows that cannot be used.

    In the IBM Telco file, 11 brand-new customers (tenure = 0) have a blank
    TotalCharges value. They have no billing history yet, so we drop them.
    That leaves 7,032 customers.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: {path}\nPut customer_churn.csv in the same folder as main.py.")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    missing = [c for c in [ID_COL, TARGET_COL] + RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError("The dataset is missing these columns: " + ", ".join(missing))

    rows_before = len(df)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks -> NaN
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges", "MonthlyCharges"])
    df = df.drop_duplicates(subset=[ID_COL]).reset_index(drop=True)

    # Churn column: keep readable "Yes"/"No" and add a 0/1 flag for the models
    churn_text = df[TARGET_COL].astype(str).str.strip().str.lower()
    df["ChurnFlag"] = churn_text.isin(["yes", "1", "true"]).astype(int)
    df[TARGET_COL] = np.where(df["ChurnFlag"] == 1, "Yes", "No")

    df.attrs["rows_removed"] = rows_before - len(df)
    return df


# =============================================================================
# STEP 3 - FEATURE ENCODING (ONE function used for training AND prediction)
# =============================================================================
def build_training_matrix(df):
    """One-hot encode the customer table. drop_first=True removes one 'baseline'
    category per column (this gives the 30 ML features)."""
    X = pd.get_dummies(df[RAW_FEATURES], drop_first=True, dtype=int)
    y = df["ChurnFlag"]
    return X, y


def encode_customers(raw, feature_columns):
    """Encode ANY number of customers (1 or 7,000) exactly like the training data.

    Why not get_dummies(drop_first=True) here? With a single customer every
    category is the 'first' one, so drop_first would erase ALL categorical
    information. Instead we encode everything and then reindex() to the training
    columns: baseline categories simply disappear and unknown ones become 0.
    """
    encoded = pd.get_dummies(raw[RAW_FEATURES], dtype=int)
    return encoded.reindex(columns=feature_columns, fill_value=0)


def customer_to_frame(customer):
    """Turn one customer (dict or Series) into a 1-row DataFrame."""
    return pd.DataFrame([{c: customer[c] for c in RAW_FEATURES}])


def normalize_customer(customer):
    """Make a customer profile follow the dataset's own rules.

    - no internet  -> all internet add-ons must be 'No internet service'
    - has internet -> add-ons must be Yes/No
    - no phone     -> 'No phone service'
    - TotalCharges missing -> tenure x monthly charges
    """
    c = {k: (v.item() if hasattr(v, "item") else v) for k, v in dict(customer).items()}
    c["tenure"] = float(c["tenure"])
    c["MonthlyCharges"] = float(c["MonthlyCharges"])
    total = c.get("TotalCharges")
    if total is None or pd.isna(total):
        total = c["tenure"] * c["MonthlyCharges"]
    c["TotalCharges"] = float(total)
    c["SeniorCitizen"] = int(c["SeniorCitizen"])

    if c["InternetService"] == "No":
        for col in INTERNET_ADDONS:
            c[col] = "No internet service"
    else:
        for col in INTERNET_ADDONS:
            if c[col] == "No internet service":
                c[col] = "No"
    if c["PhoneService"] == "No":
        c["MultipleLines"] = "No phone service"
    elif c["MultipleLines"] == "No phone service":
        c["MultipleLines"] = "No"
    return c


def build_reference_values(df):
    """Dataset-wide numbers used by the priority score and the business rules."""
    return {
        "charge_min": float(df["MonthlyCharges"].min()),
        "charge_max": float(df["MonthlyCharges"].max()),
        "high_charge": float(df["MonthlyCharges"].quantile(0.75)),  # top-25% bill
        "median_tenure": float(df["tenure"].median()),
        "median_charge": float(df["MonthlyCharges"].median()),
    }


# =============================================================================
# STEP 4 - RISK LEVELS
# =============================================================================
def get_risk_level(probability, low_max=LOW_MAX, high_min=HIGH_MIN):
    """Low / Medium / High risk for ONE probability (0-1)."""
    if probability >= high_min:
        return "High Risk"
    if probability >= low_max:
        return "Medium Risk"
    return "Low Risk"


def risk_levels(probabilities, low_max=LOW_MAX, high_min=HIGH_MIN):
    """Same as get_risk_level but for many customers at once."""
    p = np.asarray(probabilities, dtype=float)
    return np.select([p >= high_min, p >= low_max], ["High Risk", "Medium Risk"], default="Low Risk")


# =============================================================================
# STEP 5 - RETENTION PRIORITY SCORE (0-100)
# =============================================================================
def compute_priority_components(frame, probability, ref):
    """Points each factor contributes (they add up to the 0-100 score)."""
    w = PRIORITY_WEIGHTS
    probability = np.asarray(probability, dtype=float)

    spread = max(ref["charge_max"] - ref["charge_min"], 1e-9)
    value = ((frame["MonthlyCharges"].to_numpy(float) - ref["charge_min"]) / spread).clip(0, 1)
    early = np.exp(-frame["tenure"].to_numpy(float) / TENURE_DECAY_MONTHS)
    contract = frame["Contract"].map(CONTRACT_RISK).fillna(0.5).to_numpy(float)
    flags = ((frame["TechSupport"] == "No").astype(int)
             + (frame["OnlineSecurity"] == "No").astype(int)
             + (frame["InternetService"] == "Fiber optic").astype(int)
             + (frame["PaymentMethod"] == "Electronic check").astype(int))

    return pd.DataFrame({
        "Leaving probability": probability * w["Leaving probability"],
        "Customer value": value * w["Customer value"],
        "Early tenure": early * w["Early tenure"],
        "Contract risk": contract * w["Contract risk"],
        "Other risk indicators": flags.to_numpy(float) / 4 * w["Other risk indicators"],
    }, index=frame.index)


def compute_priority_scores(frame, probability, ref):
    """Retention Priority Score between 0 and 100."""
    parts = compute_priority_components(frame, probability, ref)
    return parts.sum(axis=1).clip(0, 100).round(1).to_numpy()


def get_priority_level(score):
    """0-29 Low | 30-49 Medium | 50-74 High | 75-100 Urgent."""
    if score >= 75:
        return "Urgent"
    if score >= 50:
        return "High"
    if score >= 30:
        return "Medium"
    return "Low"


def priority_levels(scores):
    s = np.asarray(scores, dtype=float)
    return np.select([s >= 75, s >= 50, s >= 30], ["Urgent", "High", "Medium"], default="Low")


# =============================================================================
# STEP 6 - CUSTOMER SEGMENTATION (K-Means)
# =============================================================================
SEGMENT_FEATURES = ["tenure", "MonthlyCharges"]


def segment_label(row, median_tenure, median_charge):
    """Name a cluster from its REAL average tenure and charges (never guessed)."""
    is_new = row["AvgTenure"] < median_tenure
    is_high = row["AvgMonthlyCharges"] >= median_charge
    if is_new:
        return "New / High-Charge Customers" if is_high else "New / Lower-Charge Customers"
    return "Loyal / High-Value Customers" if is_high else "Loyal / Standard-Value Customers"


def make_labels_unique(labels, summary):
    """If two clusters earn the same name, add 'Group 1', 'Group 2' so names stay unique."""
    unique = {}
    for name in sorted(set(labels.values())):
        ids = [i for i, label in labels.items() if label == name]
        if len(ids) == 1:
            unique[ids[0]] = name
            continue
        ids.sort(key=lambda i: summary.loc[i, "AvgMonthlyCharges"])
        for rank, i in enumerate(ids, start=1):
            unique[i] = f"{name} (Group {rank})"
    return unique


def build_segments(df, ref, n_segments=N_SEGMENTS):
    """Cluster customers on tenure + monthly charges, then name every cluster
    from its calculated characteristics."""
    seg_scaler = StandardScaler().fit(df[SEGMENT_FEATURES])
    scaled = seg_scaler.transform(df[SEGMENT_FEATURES])
    kmeans = KMeans(n_clusters=n_segments, n_init=10, random_state=RANDOM_STATE).fit(scaled)
    ids = kmeans.predict(scaled)

    summary = (df.assign(SegmentID=ids).groupby("SegmentID")
               .agg(Customers=(ID_COL, "count"),
                    AvgTenure=("tenure", "mean"),
                    AvgMonthlyCharges=("MonthlyCharges", "mean"),
                    AvgTotalCharges=("TotalCharges", "mean"),
                    LeavingRatePercent=("ChurnFlag", lambda s: s.mean() * 100)))
    labels = {i: segment_label(r, ref["median_tenure"], ref["median_charge"])
              for i, r in summary.iterrows()}
    labels = make_labels_unique(labels, summary)
    summary.insert(0, "Segment", summary.index.map(labels))
    summary["SharePercent"] = summary["Customers"] / summary["Customers"].sum() * 100
    summary = summary.round(2)

    sample = min(2000, len(df))
    quality = float(silhouette_score(scaled, ids, sample_size=sample, random_state=RANDOM_STATE))
    return {"scaler": seg_scaler, "kmeans": kmeans, "labels": labels, "ids": ids,
            "summary": summary, "silhouette": quality}


def predict_segment(tenure, monthly_charges, segmenter):
    """Segment name for any (tenure, monthly charges) pair."""
    point = pd.DataFrame([[float(tenure), float(monthly_charges)]], columns=SEGMENT_FEATURES)
    cluster = int(segmenter["kmeans"].predict(segmenter["scaler"].transform(point))[0])
    return segmenter["labels"][cluster]


# =============================================================================
# STEP 7 - BUSINESS RISK SIGNALS + SMART RECOMMENDATIONS (rule based)
# =============================================================================
# IMPORTANT: these are predefined business rules. They are NOT machine-learning
# explanations and they do NOT prove why a customer will leave.
# Each rule: when does it fire, what is the signal, what do we suggest, and why.
BUSINESS_RULES = [
    dict(key="contract", base="HIGH",
         test=lambda c, ref: c["Contract"] == "Month-to-month",
         signal="Month-to-month contract",
         action="Offer a discounted 1-year or 2-year contract",
         reason="Customer is on a month-to-month contract, so nothing commits them to the service.",
         goal="Reduce contract-related leaving risk."),
    dict(key="new", base="HIGH",
         test=lambda c, ref: c["tenure"] <= 12,
         signal="New customer (12 months or less)",
         action="Start an early-life check-in and onboarding programme",
         reason="Customers in their first year leave more often than long-term customers in this dataset.",
         goal="Improve early satisfaction and build loyalty."),
    dict(key="support", base="HIGH",
         test=lambda c, ref: c["TechSupport"] == "No",
         signal="No tech support",
         action="Offer tech support (free trial or bundle)",
         reason="Customer has internet service without tech support; such customers leave more often in this dataset.",
         goal="Reduce service-frustration risk."),
    dict(key="security", base="MEDIUM",
         test=lambda c, ref: c["OnlineSecurity"] == "No",
         signal="No online security",
         action="Offer an online security add-on",
         reason="Customer has internet service without online security.",
         goal="Increase product stickiness and perceived value."),
    dict(key="fiber", base="MEDIUM",
         test=lambda c, ref: c["InternetService"] == "Fiber optic",
         signal="Fiber optic service",
         action="Review service quality, speed and price for this customer",
         reason="Fiber optic customers show a higher leaving rate in this dataset, which can point to price or quality concerns.",
         goal="Find and fix service or price dissatisfaction."),
    dict(key="echeck", base="MEDIUM",
         test=lambda c, ref: c["PaymentMethod"] == "Electronic check",
         signal="Electronic check payment",
         action="Encourage automatic payment (bank transfer or card)",
         reason="Electronic-check customers leave more often than customers who pay automatically.",
         goal="Make billing effortless and increase stickiness."),
    dict(key="charges", base="MEDIUM",
         test=lambda c, ref: c["MonthlyCharges"] >= ref["high_charge"],
         signal="High monthly charges (top 25% of bills)",
         action="Offer a personalised discount or a better-value plan",
         reason="Customer pays one of the highest monthly bills, and price sensitivity can drive leaving.",
         goal="Reduce price-related leaving risk while protecting revenue."),
]
PRIORITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "URGENT": 3}


def get_business_signals(customer, ref):
    """List of rule-based risk signals that apply to this customer."""
    return [r["signal"] for r in BUSINESS_RULES if r["test"](customer, ref)]


def action_priority(base_priority, retention_priority):
    """Combine the rule's own importance with the customer's overall Retention Priority."""
    if retention_priority == "Low":
        return "LOW"
    if retention_priority == "Urgent":
        return {"HIGH": "URGENT", "MEDIUM": "HIGH"}.get(base_priority, base_priority)
    return base_priority


def get_recommendations(customer, retention_priority, ref):
    """Structured recommendations: Priority / Action / Reason / Expected goal.
    We never promise a guaranteed reduction in leaving risk."""
    recs = []
    for r in BUSINESS_RULES:
        if r["test"](customer, ref):
            recs.append({"Priority": action_priority(r["base"], retention_priority),
                         "Action": r["action"], "Reason": r["reason"], "Goal": r["goal"]})
    if not recs:
        recs.append({"Priority": "LOW",
                     "Action": "Keep the relationship warm (loyalty reward or thank-you message)",
                     "Reason": "No rule-based risk signals were found for this customer.",
                     "Goal": "Maintain satisfaction and loyalty."})
    recs.sort(key=lambda x: -PRIORITY_RANK[x["Priority"]])  # stable: keeps rule order inside a level
    return recs


def add_signals_and_actions(frame, ref):
    """Add BusinessRiskSignals / RecommendedActions / TopAction columns to a scored table."""
    signals, actions, top = [], [], []
    for _, row in frame.iterrows():
        s = get_business_signals(row, ref)
        r = get_recommendations(row, row["RetentionPriority"], ref)
        signals.append("; ".join(s) if s else "None")
        actions.append("; ".join(x["Action"] for x in r))
        top.append(r[0]["Action"])
    frame = frame.copy()
    frame["BusinessRiskSignals"] = signals
    frame["RecommendedActions"] = actions
    frame["TopAction"] = top
    return frame


# =============================================================================
# STEP 8 - MODEL TRAINING AND COMPARISON
# =============================================================================
MAIN_MODEL = "Logistic Regression"   # the explainable model that powers the platform


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                                random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                                        max_depth=3, random_state=RANDOM_STATE),
    }


def compute_metrics(y_true, probability, threshold=DECISION_THRESHOLD):
    """Accuracy, Precision, Recall, F1 and ROC-AUC (churn is imbalanced -> not accuracy alone)."""
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    pred = (probability >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1 Score": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probability),
    }


def confusion(y_true, probability, threshold=DECISION_THRESHOLD):
    pred = (np.asarray(probability) >= threshold).astype(int)
    return confusion_matrix(np.asarray(y_true), pred, labels=[0, 1])


# =============================================================================
# STEP 9 - ML MODEL EXPLANATION (Logistic Regression)
# =============================================================================
def is_one_hot(feature_name):
    """One-hot columns look like 'Contract_One year'. SeniorCitizen is also a 0/1 switch."""
    return "_" in feature_name or feature_name == "SeniorCitizen"


def pretty_feature_name(name):
    if name in NUMERIC_LABELS:
        return NUMERIC_LABELS[name]
    base, _, value = name.partition("_")
    return f"{FEATURE_LABELS.get(base, base)}: {value}"


def get_model_factors(customer_encoded, bundle, top_n=5):
    """Actual feature contributions of the Logistic Regression for ONE customer.

    contribution = standardised feature value x model coefficient
      positive -> pushes the prediction toward LEAVING
      negative -> pushes the prediction toward STAYING
    Inactive one-hot categories (value 0) are hidden: they describe a category the
    customer does NOT have.
    """
    cols = bundle["feature_columns"]
    scaled = bundle["scaler"].transform(customer_encoded)
    contributions = scaled[0] * bundle["model"].coef_[0]
    factors = pd.DataFrame({"Feature": cols, "Contribution": contributions,
                            "CustomerValue": customer_encoded.iloc[0].to_numpy()})
    active = [(not is_one_hot(f)) or v == 1 for f, v in zip(factors["Feature"], factors["CustomerValue"])]
    factors = factors[active].copy()
    factors["Label"] = factors["Feature"].map(pretty_feature_name)
    positive = factors[factors["Contribution"] > 0].nlargest(top_n, "Contribution")
    negative = factors[factors["Contribution"] < 0].nsmallest(top_n, "Contribution")
    return positive, negative


def get_global_coefficients(bundle):
    """Model-wide feature weights (used for the 'strongest drivers' chart)."""
    coef = pd.DataFrame({"Feature": bundle["feature_columns"], "Coefficient": bundle["model"].coef_[0]})
    coef["Label"] = coef["Feature"].map(pretty_feature_name)
    return coef


# =============================================================================
# STEP 10 - PREDICTION, ANALYSIS AND WHAT-IF SIMULATOR
# =============================================================================
def prepare_customer_for_prediction(customer, feature_columns):
    """One customer -> 1-row encoded table with the exact training columns."""
    return encode_customers(customer_to_frame(normalize_customer(customer)), feature_columns)


def predict_customer_probability(customer, bundle):
    """Leaving probability (0-1) for one customer profile."""
    x = prepare_customer_for_prediction(customer, bundle["feature_columns"])
    return float(bundle["model"].predict_proba(bundle["scaler"].transform(x))[0][1])


def analyze_customer(customer, bundle, low_max=LOW_MAX, high_min=HIGH_MIN):
    """Everything the platform knows about ONE customer, in one dictionary.
    Used by the Prediction tab, Customer 360, What-If simulator and PDF report."""
    c = normalize_customer(customer)
    frame = customer_to_frame(c)
    x = prepare_customer_for_prediction(c, bundle["feature_columns"])
    probability = float(bundle["model"].predict_proba(bundle["scaler"].transform(x))[0][1])

    parts = compute_priority_components(frame, [probability], bundle["reference"]).iloc[0]
    score = round(float(parts.sum()), 1)
    priority = get_priority_level(score)
    positive, negative = get_model_factors(x, bundle)
    return {
        "customer": c,
        "probability": probability,
        "risk_level": get_risk_level(probability, low_max, high_min),
        "priority_score": min(score, 100.0),
        "priority_level": priority,
        "priority_parts": parts.round(1).to_dict(),
        "segment": predict_segment(c["tenure"], c["MonthlyCharges"], bundle["segmenter"]),
        "signals": get_business_signals(c, bundle["reference"]),
        "recommendations": get_recommendations(c, priority, bundle["reference"]),
        "positive_factors": positive,
        "negative_factors": negative,
    }


def what_if_simulation(customer, changes, bundle, low_max=LOW_MAX, high_min=HIGH_MIN):
    """Change some fields of a customer and see how the MODEL's prediction moves.

    This is a model simulation, NOT a guarantee that the customer will stay.
    RiskChangePercentagePoints = new risk - current risk  (negative = safer).

    Caution about price changes: in this dataset MonthlyCharges is strongly tied to the
    services a customer has (correlation ~0.7 with add-ons), so Logistic Regression gives it a
    NEGATIVE weight. A simulated price CUT can therefore raise the predicted risk. Treat price
    what-ifs as unreliable; contract, support, security and payment changes behave sensibly.
    """
    current = normalize_customer(customer)
    simulated = dict(current)
    notes = []
    for field, value in changes.items():
        if field in INTERNET_ADDONS and current["InternetService"] == "No":
            notes.append(f"{field} ignored: this customer has no internet service.")
            continue
        simulated[field] = value

    # A new price also changes the billing history the model sees (keeps the profile consistent)
    if "MonthlyCharges" in changes and "TotalCharges" not in changes:
        old, new = current["MonthlyCharges"], float(simulated["MonthlyCharges"])
        simulated["TotalCharges"] = (current["TotalCharges"] * new / old) if old > 0 else current["tenure"] * new
    simulated = normalize_customer(simulated)

    before = analyze_customer(current, bundle, low_max, high_min)
    after = analyze_customer(simulated, bundle, low_max, high_min)
    return {
        "CurrentRiskPercent": round(before["probability"] * 100, 2),
        "NewRiskPercent": round(after["probability"] * 100, 2),
        "RiskChangePercentagePoints": round((after["probability"] - before["probability"]) * 100, 2),
        "CurrentRiskLevel": before["risk_level"],
        "NewRiskLevel": after["risk_level"],
        "CurrentPriorityScore": before["priority_score"],
        "NewPriorityScore": after["priority_score"],
        "CurrentPriority": before["priority_level"],
        "NewPriority": after["priority_level"],
        "Notes": notes,
    }


def score_customers(raw, bundle, low_max=LOW_MAX, high_min=HIGH_MIN):
    """Score a whole uploaded table (batch scoring). Rows are expected to follow RAW_FEATURES."""
    data = raw.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["MonthlyCharges"] = pd.to_numeric(data["MonthlyCharges"], errors="coerce")
    data = data.dropna(subset=RAW_FEATURES).reset_index(drop=True)
    if data.empty:
        return data
    x = encode_customers(data, bundle["feature_columns"])
    p = bundle["model"].predict_proba(bundle["scaler"].transform(x))[:, 1]
    data["LeavingProbability"] = p
    data["RiskLevel"] = risk_levels(p, low_max, high_min)
    data["RetentionPriorityScore"] = compute_priority_scores(data, p, bundle["reference"])
    data["RetentionPriority"] = priority_levels(data["RetentionPriorityScore"])
    seg = bundle["segmenter"]
    ids = seg["kmeans"].predict(seg["scaler"].transform(data[SEGMENT_FEATURES].astype(float)))
    data["CustomerSegment"] = [seg["labels"][i] for i in ids]
    return add_signals_and_actions(data, bundle["reference"])


# =============================================================================
# STEP 11 - FULL PIPELINE, REPORTS AND SELF-CHECKS
# =============================================================================
def run_pipeline(path=DATA_FILE):
    """Run everything once and return a dictionary with all the results."""
    df = load_and_clean_data(path)
    ref = build_reference_values(df)

    # --- encode + split (the scaler learns from TRAINING data only -> no leakage)
    X, y = build_training_matrix(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    # --- train + compare the 3 models on the SAME split
    models = make_models()
    probas, matrices, rows = {}, {}, {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        probas[name] = model.predict_proba(X_test_s)[:, 1]
        rows[name] = compute_metrics(y_test, probas[name])
        matrices[name] = confusion(y_test, probas[name])
    comparison = pd.DataFrame(rows).T
    comparison.index.name = "Model"
    best_model = comparison.sort_values(["ROC-AUC", "F1 Score"], ascending=False).index[0]

    # --- score EVERY customer with the explainable Logistic Regression
    lr = models[MAIN_MODEL]
    p_all = lr.predict_proba(scaler.transform(X))[:, 1]
    results = df.copy()
    results["LeavingProbability"] = p_all
    results["LeavingProbabilityPercent"] = (p_all * 100).round(2)
    results["RiskLevel"] = risk_levels(p_all)
    results["DataSplit"] = np.where(results.index.isin(X_test.index), "Test (unseen)", "Train")
    results["RetentionPriorityScore"] = compute_priority_scores(results, p_all, ref)
    results["RetentionPriority"] = priority_levels(results["RetentionPriorityScore"])

    # --- segments
    segmenter = build_segments(df, ref)
    results["SegmentID"] = segmenter["ids"]
    results["CustomerSegment"] = results["SegmentID"].map(segmenter["labels"])

    # --- rule-based signals and recommendations
    results = add_signals_and_actions(results, ref)

    return {
        "df": df, "results": results, "reference": ref,
        "X": X, "y": y, "feature_columns": list(X.columns),
        "scaler": scaler, "model": lr, "models": models,
        "comparison": comparison, "best_model": best_model,
        "probas": probas, "confusions": matrices,
        "y_test": y_test.to_numpy(), "test_index": X_test.index, "train_index": X_train.index,
        "n_train": len(X_train), "n_test": len(X_test),
        "segmenter": segmenter, "segment_summary": segmenter["summary"],
        "rows_removed": df.attrs.get("rows_removed", 0),
    }



def generate_business_insights(frame, max_items=5):
    """AI Business Insights: short facts calculated from the ACTUAL data (nothing hard-coded).
    They describe patterns in the data; they do not prove cause and effect."""
    out = []
    # 1. contract type
    by = frame.groupby("Contract")["ChurnFlag"].agg(["mean", "size"])
    by = by[by["size"] >= 20]
    if len(by) >= 2:
        hi, lo = by["mean"].idxmax(), by["mean"].idxmin()
        out.append({"icon": "📄", "title": "Contract type",
                    "text": f"**{hi}** customers leave at **{by.loc[hi, 'mean'] * 100:.1f}%**, "
                            f"compared with **{by.loc[lo, 'mean'] * 100:.1f}%** on **{lo}** contracts."})
    # 2. early tenure
    new = frame["tenure"] <= 12
    if new.sum() >= 20 and (~new).sum() >= 20:
        r_new, r_old = frame.loc[new, "ChurnFlag"].mean() * 100, frame.loc[~new, "ChurnFlag"].mean() * 100
        gone = frame["ChurnFlag"] == 1
        share = (gone & new).sum() / gone.sum() * 100 if gone.sum() else 0
        out.append({"icon": "⏳", "title": "First-year customers",
                    "text": f"Customers in their first 12 months leave at **{r_new:.1f}%** versus **{r_old:.1f}%** afterwards. "
                            f"**{share:.0f}%** of all customers who left did so in year one."})
    # 3. tech support (internet customers only)
    net = frame[frame["InternetService"] != "No"]
    no_sup, has_sup = net[net["TechSupport"] == "No"], net[net["TechSupport"] == "Yes"]
    if len(no_sup) >= 20 and len(has_sup) >= 20:
        out.append({"icon": "🛟", "title": "Tech support",
                    "text": f"Internet customers **without tech support** leave at **{no_sup['ChurnFlag'].mean() * 100:.1f}%**, "
                            f"versus **{has_sup['ChurnFlag'].mean() * 100:.1f}%** with it."})
    # 4. riskiest segment
    if "CustomerSegment" in frame.columns:
        seg = frame.groupby("CustomerSegment")["ChurnFlag"].agg(["mean", "size"])
        seg = seg[seg["size"] >= 20]
        if len(seg):
            name = seg["mean"].idxmax()
            out.append({"icon": "🧩", "title": "Riskiest segment",
                        "text": f"**{name}** is the riskiest segment: **{seg.loc[name, 'mean'] * 100:.1f}%** leave "
                                f"({int(seg.loc[name, 'size']):,} customers)."})
    # 5. revenue at risk
    if "RiskLevel" in frame.columns and "RetentionPriority" in frame.columns:
        high = frame["RiskLevel"] == "High Risk"
        urgent = frame["RetentionPriority"] == "Urgent"
        out.append({"icon": "💸", "title": "Revenue at risk",
                    "text": f"**{int(high.sum()):,}** customers are high risk, representing "
                            f"**${frame.loc[high, 'MonthlyCharges'].sum():,.0f}** of monthly revenue. "
                            f"**{int(urgent.sum()):,}** are Urgent retention priority."})
    return out[:max_items]


def build_customer_pdf(analysis):
    """One-customer PDF report (needs:  pip install fpdf2). Returns the PDF as bytes."""
    from fpdf import FPDF

    def safe(text):  # the built-in PDF font only supports latin-1 characters
        return str(text).encode("latin-1", "replace").decode("latin-1")

    c = analysis["customer"]
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 30, "F")
    pdf.set_xy(10, 8)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, safe("Customer Risk Report"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(165, 180, 200)
    pdf.cell(0, 6, safe(f"Customer: {c.get('customerID', 'Custom profile')}   |   AI-Driven Customer Intelligence Platform"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(38)

    def heading(text):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(37, 99, 235)
        pdf.cell(0, 8, safe(text), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 41, 59)

    def row(label, value):
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(55, 6, safe(label))
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, safe(value), new_x="LMARGIN", new_y="NEXT")

    def paragraph(text, size=10, style=""):
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 5.5, safe(text), new_x="LMARGIN", new_y="NEXT")

    heading("Risk summary")
    row("Leaving probability", f"{analysis['probability'] * 100:.1f}%")
    row("Risk level", analysis["risk_level"])
    row("Retention priority", f"{analysis['priority_level']} (score {analysis['priority_score']:.1f} / 100)")
    row("Customer segment", analysis["segment"])

    heading("Customer profile")
    row("Tenure", f"{c['tenure']:.0f} month" + ("" if round(c["tenure"]) == 1 else "s"))
    row("Contract", c["Contract"])
    row("Internet service", c["InternetService"])
    row("Monthly charges", f"${c['MonthlyCharges']:.2f}")
    row("Total charges", f"${c['TotalCharges']:.2f}")
    row("Payment method", c["PaymentMethod"])

    heading("ML model explanation (Logistic Regression)")
    paragraph("Positive = pushes the prediction toward leaving. Negative = pushes toward staying. "
              "This describes the model's behaviour; it is not proof of cause.", 9, "I")
    for _, f in analysis["positive_factors"].iterrows():
        paragraph(f"+ {f['Label']}  ({f['Contribution']:+.3f})")
    for _, f in analysis["negative_factors"].iterrows():
        paragraph(f"- {f['Label']}  ({f['Contribution']:+.3f})")

    heading("Business risk signals (rule based)")
    paragraph("Predefined business indicators. They are not machine-learning explanations and not causal.", 9, "I")
    for s in analysis["signals"] or ["No rule-based signals found."]:
        paragraph(f"- {s}")

    heading("Recommended retention actions")
    for r in analysis["recommendations"]:
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 6, safe(f"[{r['Priority']}] {r['Action']}"), new_x="LMARGIN", new_y="NEXT")
        paragraph(f"Reason: {r['Reason']}")
        paragraph(f"Expected goal: {r['Goal']} (not guaranteed)")
        pdf.ln(1)

    pdf.ln(2)
    paragraph("Model estimates are probabilities, not certainties. Use them to prioritise outreach, "
              "not as a guarantee of customer behaviour.", 8, "I")
    return bytes(pdf.output())


REPORT_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "InternetService", "OnlineSecurity", "TechSupport", "Contract", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "LeavingProbabilityPercent", "RiskLevel",
    "RetentionPriorityScore", "RetentionPriority", "CustomerSegment",
    "BusinessRiskSignals", "RecommendedActions",
]


def build_risk_report(frame):
    """Customer risk report (the CSV the business downloads)."""
    data = frame.copy()
    if "LeavingProbabilityPercent" not in data.columns:
        data["LeavingProbabilityPercent"] = (data["LeavingProbability"] * 100).round(2)
    cols = [c for c in REPORT_COLUMNS if c in data.columns]
    return (data[cols].sort_values(["RetentionPriorityScore", "LeavingProbabilityPercent"],
                                   ascending=False).reset_index(drop=True))


def export_reports(bundle, folder="."):
    os.makedirs(folder, exist_ok=True)
    build_risk_report(bundle["results"]).to_csv(os.path.join(folder, "customer_risk_report.csv"), index=False)
    bundle["comparison"].round(4).to_csv(os.path.join(folder, "model_comparison.csv"))
    bundle["segment_summary"].to_csv(os.path.join(folder, "customer_segment_summary.csv"))
    return ["customer_risk_report.csv", "model_comparison.csv", "customer_segment_summary.csv"]


def run_self_checks(bundle):
    """Small automatic tests. They catch the classic bugs (train/predict mismatch, bad scores)."""
    r = bundle["results"]
    checks = []

    # 1. single-customer prediction must equal the batch prediction (encoding consistency)
    sample = r.sample(60, random_state=1)
    single = np.array([predict_customer_probability(row, bundle) for _, row in sample.iterrows()])
    checks.append(("Single-customer prediction == batch prediction",
                   bool(np.allclose(single, sample["LeavingProbability"].to_numpy(), atol=1e-9))))
    # 2. numbers are in the right ranges
    checks.append(("Probabilities are between 0 and 1", bool(r["LeavingProbability"].between(0, 1).all())))
    checks.append(("Priority scores are between 0 and 100", bool(r["RetentionPriorityScore"].between(0, 100).all())))
    # 3. encoding uses the same columns everywhere
    x_one = prepare_customer_for_prediction(r.iloc[0], bundle["feature_columns"])
    checks.append(("Dashboard encoding uses the 30 training columns",
                   list(x_one.columns) == bundle["feature_columns"]))
    # 4. what-if sanity
    c0 = r[r["Contract"] == "Month-to-month"].iloc[0]
    same = what_if_simulation(c0, {}, bundle)
    checks.append(("What-if with no change gives 0 difference", same["RiskChangePercentagePoints"] == 0))
    better = what_if_simulation(c0, {"Contract": "Two year"}, bundle)
    checks.append(("What-if: month-to-month -> two year lowers risk", better["RiskChangePercentagePoints"] < 0))
    # 5. segmentation + models
    checks.append(("Every customer has a segment", bool(r["CustomerSegment"].notna().all())))
    checks.append(("Segment names are unique", r["CustomerSegment"].nunique() == N_SEGMENTS))
    checks.append(("All 3 models were compared on the same test split",
                   all(len(p) == bundle["n_test"] for p in bundle["probas"].values())))
    checks.append(("Business insights are generated from data", len(generate_business_insights(r)) >= 3))
    try:
        checks.append(("PDF report builds", build_customer_pdf(analyze_customer(r.iloc[0], bundle))[:4] == b"%PDF"))
    except ImportError:
        checks.append(("PDF report builds (install fpdf2 to enable)", True))
    checks.append(("No customer appears in both train and test",
                   len(set(bundle["train_index"]) & set(bundle["test_index"])) == 0))
    return checks


def _print_title(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def main():
    bundle = run_pipeline()
    r, df = bundle["results"], bundle["df"]

    _print_title("DATA")
    print(f"Customers after cleaning : {len(df):,}  ({bundle['rows_removed']} rows removed: blank TotalCharges)")
    print(f"ML features              : {len(bundle['feature_columns'])}")
    print(f"Leaving rate (actual)    : {df['ChurnFlag'].mean() * 100:.1f}%")
    print(f"Train / test customers   : {bundle['n_train']:,} / {bundle['n_test']:,}")

    _print_title("MODEL COMPARISON (same test split)")
    print(bundle["comparison"].round(4).to_string())
    print(f"\nBest model by ROC-AUC     : {bundle['best_model']}")
    print(f"Explainable main model    : {MAIN_MODEL} (kept for explanations and what-if)")
    print("\nConfusion matrix (Logistic Regression)  rows = actual, columns = predicted")
    print(pd.DataFrame(bundle["confusions"][MAIN_MODEL], index=["Stayed", "Left"],
                       columns=["Stayed", "Left"]).to_string())

    _print_title("RISK LEVELS (all customers)")
    print(r["RiskLevel"].value_counts().reindex(RISK_LEVELS).to_string())

    _print_title("RETENTION PRIORITY")
    print(r["RetentionPriority"].value_counts().reindex(PRIORITY_LEVELS).to_string())

    _print_title("CUSTOMER SEGMENTS")
    print(bundle["segment_summary"].to_string())
    print(f"\nSilhouette score: {bundle['segmenter']['silhouette']:.3f}")

    _print_title("AI BUSINESS INSIGHTS (calculated from the data)")
    for item in generate_business_insights(r):
        print(item["icon"], item["text"].replace("**", ""))

    _print_title("TOP 10 CUSTOMERS TO RETAIN FIRST")
    top = r.sort_values("RetentionPriorityScore", ascending=False).head(10)
    print(top[["customerID", "LeavingProbabilityPercent", "RiskLevel", "RetentionPriorityScore",
               "RetentionPriority", "CustomerSegment"]].to_string(index=False))

    _print_title("WHAT-IF DEMO (model simulation, not a guarantee)")
    demo = top.iloc[0]
    changes = {"Contract": "Two year", "PaymentMethod": "Credit card (automatic)"}
    if demo["InternetService"] != "No":
        changes.update({"TechSupport": "Yes", "OnlineSecurity": "Yes"})
    sim = what_if_simulation(demo, changes, bundle)
    print(f"Customer {demo['customerID']}  changes: {changes}")
    print(f"Current risk {sim['CurrentRiskPercent']}% ({sim['CurrentRiskLevel']})  ->  "
          f"simulated {sim['NewRiskPercent']}% ({sim['NewRiskLevel']})  "
          f"change {sim['RiskChangePercentagePoints']:+} percentage points")

    _print_title("EXPORTING REPORTS")
    for name in export_reports(bundle):
        print("✓", name)

    _print_title("SELF-CHECKS")
    results = run_self_checks(bundle)
    for name, ok in results:
        print(("✓" if ok else "✗ FAILED"), name)
    print("\n" + ("PROJECT PIPELINE COMPLETED SUCCESSFULLY" if all(ok for _, ok in results)
                  else "SOME CHECKS FAILED - see above"))
    return bundle


if __name__ == "__main__":
    main()











