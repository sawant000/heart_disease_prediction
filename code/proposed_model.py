from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

from preprocessing import load_and_preprocess


# Optional SMOTE
from imblearn.over_sampling import SMOTE


print("Running Proposed Model...\n")

data = load_and_preprocess()

if data is None:
    exit()

X_train, X_test, y_train, y_test = data

# ✅ Apply SMOTE only if dataset is large enough
if len(y_train) > 50:
    print("Applying SMOTE balancing...")
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)
else:
    print("Dataset too small → Skipping SMOTE")

# Feature Selection using RFE
print("Applying Feature Selection...")
selector = RFE(LogisticRegression(), n_features_to_select=8)
X_train_fs = selector.fit_transform(X_train, y_train)
X_test_fs = selector.transform(X_test)

# Proposed Model: XGBoost
print("Training XGBoost Model...")
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)

model.fit(X_train_fs, y_train)
pred = model.predict(X_test_fs)

print("\n----- Proposed Model Results -----")
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))