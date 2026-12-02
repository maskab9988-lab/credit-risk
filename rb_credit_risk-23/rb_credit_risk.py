import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data
train = pd.read_csv("training_data.csv")
test  = pd.read_csv("test_data.csv")

# 2. Handle missing values
for col in ["Saving accounts", "Checking account"]:
    train[col] = train[col].fillna("unknown")
    test[col]  = test[col].fillna("unknown")

# 3. Encode categorical columns
cat_cols = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col])
    # Handle unseen categories in test
    test[col] = test[col].map(lambda x: x if x in le.classes_ else "unknown")
    # Re-fit including 'unknown' if needed
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]]).astype(str)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col]  = le.transform(test[col].astype(str))
    encoders[col] = le

# 4. Prepare features and target
features = ["Age", "Sex", "Job", "Housing", "Saving accounts",
            "Checking account", "Credit amount", "Duration", "Purpose"]

X = train[features]
y = train["Risk"].map({"good": 1, "bad": 0})   # good=1, bad=0

X_test = test[features]

# 5. Train / validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_val)
print("Validation Accuracy:", accuracy_score(y_val, y_pred))
print(classification_report(y_val, y_pred, target_names=["bad", "good"]))

# 8. Predict on test set
test_pred = model.predict(X_test)
test["Predicted_Risk"] = pd.Series(test_pred).map({1: "good", 0: "bad"})

# 9. Save predictions
test[["ID", "Predicted_Risk"]].to_csv("predictions.csv", index=False)
print("\nPredictions saved to predictions.csv")
print(test["Predicted_Risk"].value_counts())