import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from preprocessing import load_and_preprocess


# Optional SMOTE
from imblearn.over_sampling import SMOTE


print("Generating Visualizations...\n")

data = load_and_preprocess()

if data is None:
    exit()

X_train, X_test, y_train, y_test = data

# Apply SMOTE only if dataset is large enough
if len(y_train) > 50:
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

# Feature Selection
selector = RFE(LogisticRegression(), n_features_to_select=8)
X_train_fs = selector.fit_transform(X_train, y_train)
X_test_fs = selector.transform(X_test)

# Train Model
model = XGBClassifier()
model.fit(X_train_fs, y_train)

# Confusion Matrix
ConfusionMatrixDisplay.from_estimator(model, X_test_fs, y_test)
plt.title("Confusion Matrix - Proposed Model")
plt.show()

# ROC Curve
y_prob = model.predict_proba(X_test_fs)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label="AUC = " + str(round(roc_auc, 3)))
plt.title("ROC Curve - Proposed Model")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()