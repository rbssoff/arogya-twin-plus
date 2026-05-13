import pandas as pd
import numpy as np
import joblib

print("=" * 50)
print("AROGYA TWIN+ | Model 3: What-If Simulation Engine")
print("=" * 50)

# ── Load Already Trained Models ───────────────────
diabetes_model = joblib.load('model1_diabetes.pkl')
diabetes_scaler = joblib.load('scaler1.pkl')
health_model = joblib.load('model2_healthscore.pkl')
health_scaler = joblib.load('scaler2.pkl')
print("✅ All models loaded!")

# ── Core Prediction Functions ─────────────────────
def get_diabetes_risk(patient_data):
    df = pd.DataFrame([patient_data])
    scaled = diabetes_scaler.transform(df)
    risk = diabetes_model.predict_proba(scaled)[0][1] * 100
    return round(risk, 1)

def get_health_score(lifestyle_data):
    df = pd.DataFrame([lifestyle_data])
    scaled = health_scaler.transform(df)
    score = health_model.predict(scaled)[0]
    return round(float(np.clip(score, 0, 100)), 1)

# ── What-If Simulation Function ───────────────────
def simulate_whatif(current_lifestyle, current_patient, changes):
    print("\n📊 SIMULATION RESULTS")
    print("=" * 50)

    # Current state
    current_score = get_health_score(current_lifestyle)
    current_risk = get_diabetes_risk(current_patient)

    print(f"\n🔴 CURRENT STATE:")
    print(f"   Health Score  : {current_score}/100")
    print(f"   Diabetes Risk : {current_risk}%")

    # Apply changes
    new_lifestyle = current_lifestyle.copy()
    new_patient = current_patient.copy()

    for key, value in changes.items():
        if key in new_lifestyle:
            new_lifestyle[key] = value
        if key in new_patient:
            new_patient[key] = value

    # New state
    new_score = get_health_score(new_lifestyle)
    new_risk = get_diabetes_risk(new_patient)

    score_change = new_score - current_score
    risk_change = new_risk - current_risk

    print(f"\n🟢 AFTER YOUR CHANGES:")
    print(f"   Health Score  : {new_score}/100  ({'+' if score_change >= 0 else ''}{score_change:.1f})")
    print(f"   Diabetes Risk : {new_risk}%  ({'+' if risk_change >= 0 else ''}{risk_change:.1f}%)")

    print(f"\n💡 WHAT CHANGED:")
    for key, value in changes.items():
        print(f"   {key}: {value}")

    print(f"\n🎯 VERDICT:")
    if score_change > 5 and risk_change < 0:
        print("   EXCELLENT CHOICE! These changes significantly")
        print("   improve your health and reduce disease risk.")
    elif score_change > 0 or risk_change < 0:
        print("   GOOD DIRECTION! Small but positive impact.")
        print("   Keep pushing for more changes.")
    else:
        print("   NO IMPROVEMENT. Try different lifestyle changes.")

    return {
        'current_score': current_score,
        'new_score': new_score,
        'score_change': round(score_change, 1),
        'current_risk': current_risk,
        'new_risk': new_risk,
        'risk_change': round(risk_change, 1)
    }

# ── SIMULATION 1: Adding Daily Exercise ───────────
print("\n" + "=" * 50)
print("SIMULATION 1: What if I start exercising daily?")
print("=" * 50)

current_lifestyle = {
    'sleep_hours': 6,
    'exercise_mins': 10,
    'water_litres': 1.5,
    'stress_level': 8,
    'diet_quality': 4,
    'smoking': 0,
    'alcohol': 1,
    'bmi': 29
}

current_patient = {
    'Pregnancies': 2,
    'Glucose': 140,
    'BloodPressure': 80,
    'SkinThickness': 30,
    'Insulin': 100,
    'BMI': 29,
    'DiabetesPedigreeFunction': 0.5,
    'Age': 35
}

simulate_whatif(
    current_lifestyle,
    current_patient,
    changes={
        'exercise_mins': 45,
        'stress_level': 5,
        'bmi': 26
    }
)

# ── SIMULATION 2: Improving Diet & Sleep ──────────
print("\n" + "=" * 50)
print("SIMULATION 2: What if I fix my diet and sleep?")
print("=" * 50)

simulate_whatif(
    current_lifestyle,
    current_patient,
    changes={
        'sleep_hours': 8,
        'diet_quality': 8,
        'water_litres': 3,
        'Glucose': 110
    }
)

# ── SIMULATION 3: Quitting Alcohol ────────────────
print("\n" + "=" * 50)
print("SIMULATION 3: What if I quit alcohol?")
print("=" * 50)

simulate_whatif(
    current_lifestyle,
    current_patient,
    changes={
        'alcohol': 0,
        'diet_quality': 6,
        'water_litres': 2.5
    }
)