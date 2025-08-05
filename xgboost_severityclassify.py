
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder, label_binarize
import joblib
import matplotlib.pyplot as plt
import xgboost as xgb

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
le_severity = LabelEncoder()

df['confidence_encoded'] = le_conf.fit_transform(df['confidence'])      # 'nominal'/'high'
df['daynight_encoded'] = le_daynight.fit_transform(df['daynight'])      # 'D'/'N'
df['severity_encoded'] = le_severity.fit_transform(df['severity'])      # 'Low', 'Medium', 'High'

# -------------------------------
# Step 5: Feature selection
# -------------------------------
features = ['bright_ti4', 'bright_ti5', 'scan', 'track', 'confidence_encoded', 'daynight_encoded']
X = df[features]
y = df['severity_encoded']

# -------------------------------
# Step 6: Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Step 7: Train XGBoost model
# -------------------------------
model = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=3,
    eval_metric='mlogloss',
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# Step 8: Predict and Evaluate
# -------------------------------
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

# Convert numeric predictions back to labels
y_test_labels = le_severity.inverse_transform(y_test)
y_pred_labels = le_severity.inverse_transform(y_pred)

print("Classification Report:\n", classification_report(y_test_labels, y_pred_labels))
print("Confusion Matrix:\n", confusion_matrix(y_test_labels, y_pred_labels))

# -------------------------------
# Step 9: ROC AUC Score
# -------------------------------
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
roc_auc = roc_auc_score(y_test_bin, y_pred_proba, average='macro', multi_class='ovr')
print(f"ROC AUC Score (macro avg): {roc_auc:.4f}")

# -------------------------------
# Step 10: Save the model
# -------------------------------
joblib.dump(model, "fire_severity_model_xgboost.pkl")
print("Trained XGBoost model saved as 'fire_severity_model_xgboost.pkl'")

# -------------------------------
# Step 11: Feature Importance Plot
# -------------------------------
plt.figure(figsize=(8, 5))
xgb.plot_importance(model, height=0.6)
plt.title("Feature Importance - XGBoost Model")
plt.tight_layout()
plt.show()

# XGBoost is better without smote
# | Metric / Class      | With SMOTE                  | Without SMOTE                          |
# | ------------------- | --------------------------- | -------------------------------------- |
# | Accuracy        | ~80%                       | 84%                           |
# | High Recall     | 59%                         | 56%                            |
# | Medium Recall   | 55%                         | 50%                            |
# | Low Recall      | 89%                         | 96%                         |
# | ROC AUC (macro) | 0.8971                      | 0.9157                       |
# | F1 (macro avg)  | 0.67                        | 0.70                         |
# | Confusion       | More confusion in Low class | Better separation                    |
# | Training data   | SMOTE-balanced              | Natural/Real distribution            |
