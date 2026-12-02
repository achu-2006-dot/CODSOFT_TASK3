import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# 1. Load data
df = pd.read_csv("data/Churn_Modelling.csv")
print(df.shape)
print(df["Exited"].value_counts())
print("Missing values:", df.isnull().sum().sum())

# 2. Prepare features
# RowNumber, CustomerId and Surname are identifiers, not useful for prediction
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

X = df.drop(columns=["Exited"]).astype(float)
y = df["Exited"]

# 3. Split (stratify keeps the churn ratio the same in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scale (needed for Logistic Regression)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 5. Models
models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced"), True),
    "Random Forest": (RandomForestClassifier(n_estimators=200, max_depth=10,
                                             class_weight="balanced", random_state=42), False),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42), False),
}

for name, (model, needs_scaling) in models.items():
    Xtr, Xte = (X_train_s, X_test_s) if needs_scaling else (X_train, X_test)
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    print(f"\n===== {name} =====")
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, digits=4))

# 6. Which features matter most? (from Random Forest)
rf = models["Random Forest"][0]
importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature importance (Random Forest):")
print(importance.round(4))