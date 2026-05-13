import joblib
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from groq import Groq
import os

load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# ── Load All Models ────────────────────────────────
diabetes_model = joblib.load('model1_diabetes.pkl')
diabetes_scaler = joblib.load('scaler1.pkl')
heart_model = joblib.load('model4_heart.pkl')
heart_scaler = joblib.load('scaler4.pkl')
heart_columns = joblib.load('heart_columns.pkl')
health_model = joblib.load('model2_healthscore.pkl')
health_scaler = joblib.load('scaler2.pkl')
gut_model = joblib.load('model5_gut.pkl')
gut_scaler = joblib.load('scaler5.pkl')
print("✅ All models loaded!")

# ── Risk Level Helper ──────────────────────────────
def get_risk_level(percentage):
    if percentage >= 70:
        return "🔴 CRITICAL"
    elif percentage >= 50:
        return "🟠 HIGH"
    elif percentage >= 30:
        return "🟡 MODERATE"
    else:
        return "🟢 LOW"

def get_score_level(score):
    if score >= 75:
        return "🟢 EXCELLENT"
    elif score >= 55:
        return "🟡 MODERATE"
    elif score >= 35:
        return "🟠 POOR"
    else:
        return "🔴 CRITICAL"

# ── Core Radar Function ────────────────────────────
def run_preventive_risk_radar(patient_data, lifestyle_data, gut_data):
    print("\n" + "=" * 50)
    print("🎯 AROGYA TWIN+ | PREVENTIVE RISK RADAR")
    print("=" * 50)
    print("Scanning all health parameters...")
    print("=" * 50)

    results = {}

    # ── 1. Diabetes Risk ──────────────────────────
    df1 = pd.DataFrame([patient_data])
    scaled1 = diabetes_scaler.transform(df1)
    diabetes_risk = diabetes_model.predict_proba(scaled1)[0][1] * 100
    results['diabetes_risk'] = round(float(diabetes_risk), 1)

    # ── 2. Heart Disease Risk ─────────────────────
    heart_data = {
        'age': patient_data['Age'],
        'sex': lifestyle_data.get('sex', 1),
        'cp': lifestyle_data.get('cp', 1),
        'trestbps': patient_data['BloodPressure'],
        'chol': lifestyle_data.get('chol', 200),
        'fbs': 1 if patient_data['Glucose'] > 120 else 0,
        'restecg': lifestyle_data.get('restecg', 0),
        'thalach': lifestyle_data.get('thalach', 150),
        'exang': lifestyle_data.get('exang', 0),
        'oldpeak': lifestyle_data.get('oldpeak', 1.0),
        'slope': lifestyle_data.get('slope', 1),
        'ca': lifestyle_data.get('ca', 0),
        'thal': lifestyle_data.get('thal', 2)
    }
    df2 = pd.DataFrame([heart_data])
    scaled2 = heart_scaler.transform(df2)
    heart_risk = heart_model.predict_proba(scaled2)[0][1] * 100
    results['heart_risk'] = round(float(heart_risk), 1)

    # ── 3. Health Score ───────────────────────────
    df3 = pd.DataFrame([lifestyle_data])
    lifestyle_cols = ['sleep_hours', 'exercise_mins', 'water_litres',
                     'stress_level', 'diet_quality', 'smoking', 'alcohol', 'bmi']
    df3 = df3[lifestyle_cols]
    scaled3 = health_scaler.transform(df3)
    health_score = float(np.clip(health_model.predict(scaled3)[0], 0, 100))
    results['health_score'] = round(health_score, 1)

    # ── 4. Gut Health Score ───────────────────────
    df4 = pd.DataFrame([gut_data])
    scaled4 = gut_scaler.transform(df4)
    gut_score = float(np.clip(gut_model.predict(scaled4)[0], 0, 100))
    results['gut_score'] = round(gut_score, 1)

    # ── 5. Overall Risk Score ─────────────────────
    overall_risk = (
        results['diabetes_risk'] * 0.30 +
        results['heart_risk'] * 0.30 +
        (100 - results['health_score']) * 0.20 +
        (100 - results['gut_score']) * 0.20
    )
    results['overall_risk'] = round(float(overall_risk), 1)

    # ── Display Radar Results ─────────────────────
    print(f"\n{'='*50}")
    print("📊 COMPLETE HEALTH RADAR REPORT")
    print(f"{'='*50}")
    print(f"\n❤️  Heart Disease Risk  : {results['heart_risk']}%   {get_risk_level(results['heart_risk'])}")
    print(f"🩸 Diabetes Risk       : {results['diabetes_risk']}%   {get_risk_level(results['diabetes_risk'])}")
    print(f"💚 Overall Health Score: {results['health_score']}/100  {get_score_level(results['health_score'])}")
    print(f"🦠 Gut Health Score    : {results['gut_score']}/100  {get_score_level(results['gut_score'])}")
    print(f"\n⚡ OVERALL RISK INDEX  : {results['overall_risk']}%   {get_risk_level(results['overall_risk'])}")

    # ── Early Warning Alerts ──────────────────────
    print(f"\n{'='*50}")
    print("🚨 EARLY WARNING ALERTS")
    print(f"{'='*50}")

    alerts = []
    if results['diabetes_risk'] >= 50:
        alerts.append("🔴 HIGH DIABETES RISK — Get HbA1c test done immediately")
    elif results['diabetes_risk'] >= 30:
        alerts.append("🟡 MODERATE DIABETES RISK — Monitor glucose levels weekly")

    if results['heart_risk'] >= 50:
        alerts.append("🔴 HIGH HEART RISK — Consult cardiologist immediately")
    elif results['heart_risk'] >= 30:
        alerts.append("🟡 MODERATE HEART RISK — Get ECG done this month")

    if results['health_score'] < 40:
        alerts.append("🔴 POOR HEALTH SCORE — Immediate lifestyle changes needed")
    elif results['health_score'] < 60:
        alerts.append("🟡 MODERATE HEALTH — Focus on sleep and exercise")

    if results['gut_score'] < 40:
        alerts.append("🔴 POOR GUT HEALTH — Add probiotics and fiber to diet")
    elif results['gut_score'] < 60:
        alerts.append("🟡 MODERATE GUT HEALTH — Reduce processed foods")

    if not alerts:
        alerts.append("🟢 ALL PARAMETERS NORMAL — Keep up the healthy lifestyle!")

    for alert in alerts:
        print(f"\n{alert}")

    # ── AI Generated Health Summary ───────────────
    print(f"\n{'='*50}")
    print("🤖 AI HEALTH SUMMARY")
    print(f"{'='*50}")

    prompt = f"""
    Based on this patient's health radar scan:
    - Heart Disease Risk: {results['heart_risk']}%
    - Diabetes Risk: {results['diabetes_risk']}%
    - Overall Health Score: {results['health_score']}/100
    - Gut Health Score: {results['gut_score']}/100
    - Overall Risk Index: {results['overall_risk']}%

    Give a short, friendly 5-6 line health summary for an Indian patient.
    Include 3 specific actionable steps they should take this week.
    Be encouraging but honest. Use simple language.
    """

    ai_response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are Arogya AI, a friendly Indian health assistant."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=300,
        temperature=0.7
    )

    print(f"\n{ai_response.choices[0].message.content}")

    return results

# ── Test The Radar ─────────────────────────────────
if __name__ == '__main__':

    # Sample Patient
    patient_data = {
        'Pregnancies': 2,
        'Glucose': 145,
        'BloodPressure': 85,
        'SkinThickness': 30,
        'Insulin': 100,
        'BMI': 29,
        'DiabetesPedigreeFunction': 0.5,
        'Age': 42
    }

    lifestyle_data = {
        'sleep_hours': 6,
        'exercise_mins': 15,
        'water_litres': 1.5,
        'stress_level': 8,
        'diet_quality': 4,
        'smoking': 0,
        'alcohol': 1,
        'bmi': 29,
        'sex': 1,
        'cp': 2,
        'chol': 230,
        'restecg': 0,
        'thalach': 148,
        'exang': 0,
        'oldpeak': 1.5,
        'slope': 1,
        'ca': 0,
        'thal': 2
    }

    gut_data = {
        'fiber_intake_g': 12,
        'probiotic_foods': 3,
        'processed_food_score': 7,
        'sugar_intake_g': 60,
        'water_litres': 1.5,
        'fermented_foods': 2,
        'stress_level': 8,
        'sleep_hours': 6,
        'exercise_mins': 15,
        'antibiotic_usage': 0,
        'bloating_score': 5,
        'digestion_score': 5,
        'bowel_regularity': 5
    }

    run_preventive_risk_radar(patient_data, lifestyle_data, gut_data)