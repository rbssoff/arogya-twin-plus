import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

print("=" * 50)
print("AROGYA TWIN+ | Model 5: Gut Health Score Engine")
print("=" * 50)

# ── STEP 1: Generate Realistic Gut Health Data ────
np.random.seed(42)
n = 3000

data = {
    # Diet factors
    'fiber_intake_g':        np.random.uniform(5, 40, n),
    'probiotic_foods':       np.random.uniform(0, 10, n),
    'processed_food_score':  np.random.uniform(1, 10, n),
    'sugar_intake_g':        np.random.uniform(10, 100, n),
    'water_litres':          np.random.uniform(0.5, 4, n),
    'fermented_foods':       np.random.uniform(0, 10, n),

    # Lifestyle factors
    'stress_level':          np.random.uniform(1, 10, n),
    'sleep_hours':           np.random.uniform(4, 9, n),
    'exercise_mins':         np.random.uniform(0, 90, n),
    'antibiotic_usage':      np.random.randint(0, 2, n),

    # Symptoms (0=none, 10=severe)
    'bloating_score':        np.random.uniform(0, 10, n),
    'digestion_score':       np.random.uniform(0, 10, n),
    'bowel_regularity':      np.random.uniform(0, 10, n),
}

df = pd.DataFrame(data)

# ── STEP 2: Calculate Gut Health Score ────────────
# Based on gut microbiome research
df['gut_score'] = (
    # Base score starts at 40
    40 +

    # Positive factors
    (df['fiber_intake_g'] / 40) * 20 +
    (df['probiotic_foods'] / 10) * 10 +
    (df['fermented_foods'] / 10) * 8 +
    (df['water_litres'] / 4) * 8 +
    (df['exercise_mins'] / 90) * 7 +
    (df['sleep_hours'] / 9) * 7 +

    # Negative factors
    -((df['processed_food_score'] / 10) * 15) +
    -((df['sugar_intake_g'] / 100) * 15) +
    -((df['stress_level'] / 10) * 10) +
    -(df['antibiotic_usage'] * 5) +
    -((df['bloating_score'] / 10) * 8) +
    -((df['digestion_score'] / 10) * 8) +
    (df['bowel_regularity'] / 10) * 8
).clip(0, 100)


print(f"✅ Generated {n} synthetic gut health records")
print(f"✅ Gut Score Range: {df['gut_score'].min():.1f} - {df['gut_score'].max():.1f}")

# ── STEP 3: Prepare Data ──────────────────────────
X = df.drop('gut_score', axis=1)
y = df['gut_score']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ── STEP 4: Train Model ───────────────────────────
model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    random_state=42
)
model.fit(X_train, y_train)
print("✅ Model Trained!")

# ── STEP 5: Evaluate ──────────────────────────────
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"\n🎯 Mean Absolute Error: {mae:.2f} points")
print(f"🎯 R2 Score: {r2:.4f} (1.0 = perfect)")

# ── STEP 6: Save Model ────────────────────────────
joblib.dump(model, 'model5_gut.pkl')
joblib.dump(scaler, 'scaler5.pkl')
print("✅ Model saved as model5_gut.pkl")
print("✅ Scaler saved as scaler5.pkl")

# ── STEP 7: Live Test ─────────────────────────────
print("\n" + "=" * 50)
print("LIVE GUT HEALTH TEST")
print("=" * 50)

# Typical Indian urban person
sample_user = {
    'fiber_intake_g': 12,
    'probiotic_foods': 3,
    'processed_food_score': 7,
    'sugar_intake_g': 60,
    'water_litres': 1.5,
    'fermented_foods': 2,
    'stress_level': 8,
    'sleep_hours': 6,
    'exercise_mins': 15,
    'antibiotic_usage': 1,
    'bloating_score': 6,
    'digestion_score': 5,
    'bowel_regularity': 5
}

sample_df = pd.DataFrame([sample_user])
sample_scaled = scaler.transform(sample_df)
gut_score = model.predict(sample_scaled)[0]
gut_score = float(np.clip(gut_score, 0, 100))

print(f"\nUser Profile: Typical Urban Indian")
print(f"High stress, low fiber, processed food diet")
print(f"\n🦠 Gut Health Score: {gut_score:.1f} / 100")

if gut_score >= 75:
    status = "EXCELLENT - Healthy gut microbiome!"
    advice = "Keep eating fiber rich foods and probiotics!"
elif gut_score >= 55:
    status = "MODERATE - Room for improvement"
    advice = "Add more curd, idli, dosa to your diet!"
elif gut_score >= 35:
    status = "POOR - Gut needs attention"
    advice = "Increase fiber, reduce processed foods, manage stress!"
else:
    status = "CRITICAL - Immediate dietary changes needed"
    advice = "Consult a gastroenterologist immediately!"

print(f"📋 Status: {status}")
print(f"💡 Advice: {advice}")

# ── STEP 8: Gut Bacteria Balance Simulation ────────
print("\n" + "=" * 50)
print("GUT BACTERIA BALANCE SIMULATION")
print("=" * 50)

good_bacteria = gut_score * 0.8
bad_bacteria = (100 - gut_score) * 0.6

print(f"\n✅ Good Bacteria Level : {good_bacteria:.1f}%")
print(f"❌ Bad Bacteria Level  : {bad_bacteria:.1f}%")
print(f"⚖️  Balance Status     : {'BALANCED' if good_bacteria > bad_bacteria else 'IMBALANCED'}")

# ── STEP 9: What Affects Your Gut ─────────────────
print("\n" + "=" * 50)
print("PERSONALIZED GUT RECOMMENDATIONS")
print("=" * 50)

recommendations = []
if sample_user['fiber_intake_g'] < 20:
    recommendations.append("🥗 Increase fiber — eat more sabzi, dal, fruits")
if sample_user['probiotic_foods'] < 5:
    recommendations.append("🥛 Add probiotics — curd, buttermilk daily")
if sample_user['fermented_foods'] < 5:
    recommendations.append("🍚 Eat fermented foods — idli, dosa, kanji")
if sample_user['water_litres'] < 2:
    recommendations.append("💧 Drink more water — minimum 2.5L daily")
if sample_user['stress_level'] > 6:
    recommendations.append("🧘 Reduce stress — try yoga or meditation")
if sample_user['processed_food_score'] > 5:
    recommendations.append("🚫 Avoid processed foods — maida, packaged snacks")
if sample_user['sugar_intake_g'] > 40:
    recommendations.append("🍬 Reduce sugar — avoid sugary drinks and sweets")

for r in recommendations:
    print(r)