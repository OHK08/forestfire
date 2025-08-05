
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib
import matplotlib.pyplot as plt

# -------------------------------
# Step 1: Load the dataset
# -------------------------------
df = pd.read_csv("viirs_preprocessed.csv")

# -------------------------------
# Step 2: Filter out 'low' confidence fires
# -------------------------------
df = df[df['confidence'].isin(['nominal', 'high'])]

# -------------------------------
# Step 3: Label fire severity based on FRP
# -------------------------------
def classify_severity(frp):
    if frp < 10:
        return 'Low'
    elif 10 <= frp < 30:
        return 'Medium'
    else:
        return 'High'

df['severity'] = df['frp'].apply(classify_severity)

# -------------------------------
# Step 4: Encode categorical variables
# -------------------------------
le_conf = LabelEncoder()
le_daynight = LabelEncoder()
df['confidence_encoded'] = le_conf.fit_transform(df['confidence'])  # 'nominal'/'high' -> 0/1
df['daynight_encoded'] = le_daynight.fit_transform(df['daynight'])  # 'D'/'N' -> 0/1

# -------------------------------
# Step 5: Feature selection
# -------------------------------
features = ['bright_ti4', 'bright_ti5', 'scan', 'track', 'confidence_encoded', 'daynight_encoded']
X = df[features]
y = df['severity']

# -------------------------------
# Step 6: Split into training and test sets
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Step 7: Apply SMOTE to balance classes
# -------------------------------
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X_train, y_train)

# -------------------------------
# Step 8: Train the classifier
# -------------------------------
model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_resampled, y_resampled)

# -------------------------------
# Step 9: Evaluate the model
# -------------------------------
y_pred = model.predict(X_test)

print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------------
# Step 10: Compute ROC AUC Score
# -------------------------------
classes = ['Low', 'Medium', 'High']
y_test_bin = label_binarize(y_test, classes=classes)
y_pred_prob = model.predict_proba(X_test)

roc_auc = roc_auc_score(y_test_bin, y_pred_prob, average='macro', multi_class='ovr')
print(f"ROC AUC Score (macro avg): {roc_auc:.4f}")

# -------------------------------
# Step 11: Save the model
# -------------------------------
joblib.dump(model, "fire_severity_model_SMOTE.pkl")
print("Trained model saved as 'fire_severity_model_SMOTE.pkl'")

# -------------------------------
# Step 12: Feature Importance Plot
# -------------------------------
importances = model.feature_importances_
feature_names = X.columns

plt.figure(figsize=(8, 5))
plt.barh(feature_names, importances)
plt.xlabel("Feature Importance Score")
plt.title("Feature Importance - Fire Severity Classification (SMOTE)")
plt.tight_layout()
plt.show()

# | Metric           | Before SMOTE | After SMOTE        |
# | ---------------- | ------------ | ------------------ |
# | High Recall      | 0.55         | 0.59 improved    |
# | Medium Recall    | 0.46         | 0.52 improved    |
# | Low Accuracy     | 0.94         | 0.89 dropped    |
# | Overall Accuracy | 81%          | 80%  slight drop |
# | ROC AUC (macro)  | 0.3260       | 0.3179  dropped  |
# SMOTE improved class balance, but did not improve the ROC AUC. In fact, it slightly decreased it.
