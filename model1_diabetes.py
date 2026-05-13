import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("=" * 50)
print("AROGYA TWIN+ | Model 1: Diabetes Risk Predictor")
print("=" * 50)

# ── STEP 1: Load Data ──────────────────────────────
df = pd.read_csv('diabetes.csv')
print(f"\n✅ Data Loaded: {df.shape[0]} patients, {df.shape[1]} columns")

# ── STEP 2: Clean Data ─────────────────────────────
# Replace 0s with average (0 is impossible for glucose, BP, BMI etc.)
cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_to_fix:
    df[col] = df[col].replace(0, df[col].mean())
print("✅ Data Cleaned")

# ── STEP 3: Separate Input & Output ───────────────
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# ── STEP 4: Scale the data ────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✅ Data Scaled")

# ── STEP 5: Split Data ────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"✅ Training samples: {len(X_train)} | Testing samples: {len(X_test)}")

# ── STEP 6: Train Model ───────────────────────────
model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=10)
model.fit(X_train, y_train)
print("✅ Model Trained!")

# ── STEP 7: Test Model ────────────────────────────
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")
print("\n📊 Detailed Report:")
print(classification_report(y_test, predictions))

# ── STEP 8: Save Model & Scaler ───────────────────
joblib.dump(model, 'model1_diabetes.pkl')
joblib.dump(scaler, 'scaler1.pkl')
print("✅ Model saved as model1_diabetes.pkl")
print("✅ Scaler saved as scaler1.pkl")

# ── STEP 9: Test with a Real Prediction ───────────
print("\n" + "=" * 50)
print("LIVE PREDICTION TEST")
print("=" * 50)

sample_patient = {
    'Pregnancies': 6,
    'Glucose': 148,
    'BloodPressure': 72,
    'SkinThickness': 35,
    'Insulin': 0,
    'BMI': 33.6,
    'DiabetesPedigreeFunction': 0.627,
    'Age': 50
}

sample_df = pd.DataFrame([sample_patient])
sample_scaled = scaler.transform(sample_df)
prediction = model.predict(sample_scaled)
risk_probability = model.predict_proba(sample_scaled)[0][1] * 100

print(f"\nPatient Data: {sample_patient}")
print(f"\n🔴 Diabetes Risk: {risk_probability:.1f}%")
print(f"📋 Diagnosis: {'HIGH RISK - Consult Doctor' if prediction[0] == 1 else 'LOW RISK - Stay Healthy'}")