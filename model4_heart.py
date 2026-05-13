import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("=" * 50)
print("AROGYA TWIN+ | Model 4: Heart Disease Risk Predictor")
print("=" * 50)

# ── STEP 1: Load Data ──────────────────────────────
df = pd.read_csv('heart.csv')
print(f"\n✅ Data Loaded: {df.shape[0]} patients, {df.shape[1]} columns")
print(f"\nColumns: {list(df.columns)}")

# ── STEP 2: Explore Data ───────────────────────────
print(f"\n📊 Heart Disease Cases: {df['target'].value_counts().to_dict()}")
print(f"Missing Values: {df.isnull().sum().sum()}")

# ── STEP 3: Prepare Data ──────────────────────────
X = df.drop('target', axis=1)
y = df['target']

# ── STEP 4: Scale Data ────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✅ Data Scaled")

# ── STEP 5: Split Data ────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"✅ Training: {len(X_train)} | Testing: {len(X_test)}")

# ── STEP 6: Train Model ───────────────────────────
model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    random_state=42
)
model.fit(X_train, y_train)
print("✅ Model Trained!")

# ── STEP 7: Evaluate ──────────────────────────────
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")
print("\n📊 Detailed Report:")
print(classification_report(y_test, predictions))

# ── STEP 8: Save Model ────────────────────────────
joblib.dump(model, 'model4_heart.pkl')
joblib.dump(scaler, 'scaler4.pkl')
joblib.dump(list(X.columns), 'heart_columns.pkl')
print("✅ Model saved as model4_heart.pkl")
print("✅ Scaler saved as scaler4.pkl")

# ── STEP 9: Live Prediction Test ──────────────────
print("\n" + "=" * 50)
print("LIVE PREDICTION TEST")
print("=" * 50)

# Sample patient with high heart disease risk
sample_patient = {
    'age': 55,
    'sex': 1,
    'cp': 3,
    'trestbps': 140,
    'chol': 250,
    'fbs': 1,
    'restecg': 1,
    'thalach': 150,
    'exang': 1,
    'oldpeak': 2.5,
    'slope': 2,
    'ca': 1,
    'thal': 2
}

sample_df = pd.DataFrame([sample_patient])
sample_scaled = scaler.transform(sample_df)
prediction = model.predict(sample_scaled)
risk_probability = model.predict_proba(sample_scaled)[0][1] * 100

print(f"\nPatient: Age {sample_patient['age']}, {'Male' if sample_patient['sex']==1 else 'Female'}")
print(f"Cholesterol: {sample_patient['chol']} | BP: {sample_patient['trestbps']}")
print(f"\n❤️  Heart Disease Risk: {risk_probability:.1f}%")
print(f"📋 Diagnosis: {'HIGH RISK - Consult Cardiologist' if prediction[0] == 1 else 'LOW RISK - Stay Healthy'}")

# ── STEP 10: Feature Importance ───────────────────
print("\n" + "=" * 50)
print("TOP RISK FACTORS FOR HEART DISEASE")
print("=" * 50)
feature_names = list(X.columns)
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

for i in range(5):
    print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]*100:.1f}%")