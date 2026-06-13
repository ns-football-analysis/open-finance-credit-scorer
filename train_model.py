import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib

print("🤖 Initializing Machine Learning pipeline...")

# 1. Load our engineered master feature dataset
df = pd.read_csv('master_features.csv')

# 2. Separate Features (X) and Target (y)
# We drop user_id (just an index) and archetype (that's our "cheat sheet" label)
X = df.drop(columns=['user_id', 'archetype', 'Defaulted'])
y = df['Defaulted']

# 3. Handle Categorical Data (One-Hot Encoding)
# This converts columns like 'housing_status' (Rent/Mortgage) into 1s and 0s so the math works
X = pd.get_dummies(X, columns=['employment_status', 'housing_status'], drop_first=True)

# 4. Train-Test Split (80% to train the model, 20% to test how smart it actually is)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

print(f"📈 Training data shape: {X_train.shape} | Testing data shape: {X_test.shape}")

# 5. Train a Grade-A Risk Model (Random Forest Classifier)
# We use Random Forest because it handles non-linear banking behaviors perfectly and works natively with SHAP later.
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
model.fit(X_train, y_train)

# 6. Evaluate Performance
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1] # This is the crucial Probability of Default (PD)

print("\n📊 --- MODEL PERFORMANCE REPORT ---")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_prob)
print(f"🎯 ROC-AUC Score: {roc_auc:.4f} (Closer to 1.0 means an elite model)")

# 7. Check Feature Importance (What is the bank's model actually looking at?)
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n🔍 Top 5 Most Predictive Risk Features:")
print(importances.head(5))

# 8. Save the trained model and features list for our Streamlit App later
joblib.dump(model, 'credit_risk_model.pkl')
X_train.to_csv('X_train_sample.csv', index=False) # Saving this to feed SHAP later

print("\n💾 Model artifacts successfully saved to disk as 'credit_risk_model.pkl'!")