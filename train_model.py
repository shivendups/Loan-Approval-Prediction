# ============================
# Loan Approval Prediction
# Train Model Script
# ============================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

print("="*50)
print("Loan Approval Prediction Model Training")
print("="*50)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("train.csv")

print("\nDataset Loaded Successfully")
print(df.head())

# -----------------------------
# Drop Loan_ID
# -----------------------------

if "Loan_ID" in df.columns:
    df.drop("Loan_ID", axis=1, inplace=True)

print("\nColumns:")
print(df.columns)

# -----------------------------
# Split Features & Target
# -----------------------------

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# -----------------------------
# Numerical & Categorical Columns
# -----------------------------

categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numerical_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

print("\nCategorical Columns:")
print(categorical_cols)

print("\nNumerical Columns:")
print(numerical_cols)

# -----------------------------
# Preprocessing Pipelines
# -----------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain Shape :", X_train.shape)
print("Test Shape  :", X_test.shape)

# -----------------------------
# Logistic Regression Pipeline
# -----------------------------

lr_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_acc = accuracy_score(y_test, lr_pred)

print("\nLogistic Regression Accuracy :", round(lr_acc,4))

# -----------------------------
# Decision Tree Pipeline
# -----------------------------

dt_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)

print("Decision Tree Accuracy      :", round(dt_acc, 4))

# -----------------------------
# Random Forest Pipeline
# -----------------------------

rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy      :", round(rf_acc, 4))

# -----------------------------
# Model Comparison
# -----------------------------

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        lr_acc,
        dt_acc,
        rf_acc
    ]
})

results = results.sort_values(by="Accuracy", ascending=False)

print("\n==============================")
print("Model Comparison")
print("==============================")
print(results)
# -----------------------------
# Select Best Model
# -----------------------------

best_model = rf_model
best_accuracy = rf_acc

if lr_acc > best_accuracy:
    best_model = lr_model
    best_accuracy = lr_acc

if dt_acc > best_accuracy:
    best_model = dt_model
    best_accuracy = dt_acc

print("\n==============================")
print(f"Best Model Accuracy : {best_accuracy:.4f}")
print("==============================")

# -----------------------------
# Save Best Model
# -----------------------------

joblib.dump(best_model, "loan_model.pkl")

print("\n✅ loan_model.pkl saved successfully!")

# -----------------------------
# Test Prediction
# -----------------------------

sample = pd.DataFrame({
    "Gender": ["Male"],
    "Married": ["Yes"],
    "Dependents": ["0"],
    "Education": ["Graduate"],
    "Self_Employed": ["No"],
    "ApplicantIncome": [5000],
    "CoapplicantIncome": [2000],
    "LoanAmount": [150],
    "Loan_Amount_Term": [360],
    "Credit_History": [1.0],
    "Property_Area": ["Urban"]
})

prediction = best_model.predict(sample)

print("\nSample Prediction:", prediction[0])

print("\n🎉 Training Completed Successfully!")