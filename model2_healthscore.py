import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

print("=" * 50)
print("AROGYA TWIN+ | Model 2: Health Score Generator")
print("=" * 50)

# ── STEP 1: Generate Training Data ────────────────
# (No public dataset for health scores exists,
#  so we generate synthetic but realistic data)
np.random.seed(42)
n = 2000

data = {
    'sleep_hours':     np.random.uniform(4, 9, n),
    'exercise_mins':   np.random.uniform(0, 90, n),
    'water_litres':    np.random.uniform(0.5, 4, n),
    'stress_level':    np.random.uniform(1, 10, n),
    'diet_quality':    np.random.uniform(1, 10, n),
    'smoking':         np.random.randint(0, 2, n),
    'alcohol':         np.random.randint(0, 2, n),
    'bmi':             np.random.uniform(16, 40, n),
}

df = pd.DataFrame(data)

# ── STEP 2: Calculate Health Score ────────────────
# Formula based on medical wellness research
df['health_score'] = (
    (df['sleep_hours'] / 9) * 20 +
    (df['exercise_mins'] / 90) * 25 +
    (df['water_litres'] / 4) * 10 +
    ((10 - df['stress_level']) / 10) * 20 +
    (df['diet_quality'] / 10) * 15 +
    (1 - df['smoking']) * 5 +
    (1 - df['alcohol']) * 5 -
    (np.abs(df['bmi'] - 22) / 18) * 10
).clip(0, 100)

print(f"✅ Generated {n} synthetic patient records")
print(f"✅ Health Score Range: {df['health_score'].min():.1f} - {df['health_score'].max():.1f}")

# ── STEP 3: Prepare Data ──────────────────────────
X = df.drop('health_score', axis=1)
y = df['health_score']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ── STEP 4: Train Model ───────────────────────────
model = GradientBoostingRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print("✅ Model Trained!")

# ── STEP 5: Evaluate ──────────────────────────────
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"\n🎯 Mean Absolute Error: {mae:.2f} points")
print(f"🎯 R2 Score: {r2:.4f} (1.0 = perfect)")

# ── STEP 6: Save Model ────────────────────────────
joblib.dump(model, 'model2_healthscore.pkl')
joblib.dump(scaler, 'scaler2.pkl')
print("✅ Model saved as model2_healthscore.pkl")

# ── STEP 7: Live Test ─────────────────────────────
print("\n" + "=" * 50)
print("LIVE HEALTH SCORE TEST")
print("=" * 50)

sample_user = {
    'sleep_hours': 6,
    'exercise_mins': 20,
    'water_litres': 2,
    'stress_level': 7,
    'diet_quality': 5,
    'smoking': 0,
    'alcohol': 1,
    'bmi': 27
}

sample_df = pd.DataFrame([sample_user])
sample_scaled = scaler.transform(sample_df)
score = model.predict(sample_scaled)[0]

print(f"\nUser Lifestyle: {sample_user}")
print(f"\n💚 Health Score: {score:.1f} / 100")

if score >= 75:
    status = "EXCELLENT - Keep it up!"
elif score >= 55:
    status = "MODERATE - Room for improvement"
elif score >= 35:
    status = "POOR - Lifestyle changes needed"
else:
    status = "CRITICAL - Immediate attention required"

print(f"📋 Status: {status}")