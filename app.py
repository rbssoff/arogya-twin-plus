from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
from groq import Groq
from dotenv import load_dotenv
import os

# ── Setup ──────────────────────────────────────────
load_dotenv()
app = Flask(__name__)
CORS(app)
groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# ── Load All Models ────────────────────────────────
print("Loading all models...")
diabetes_model  = joblib.load('model1_diabetes.pkl')
diabetes_scaler = joblib.load('scaler1.pkl')
health_model    = joblib.load('model2_healthscore.pkl')
health_scaler   = joblib.load('scaler2.pkl')
heart_model     = joblib.load('model4_heart.pkl')
heart_scaler    = joblib.load('scaler4.pkl')
gut_model       = joblib.load('model5_gut.pkl')
gut_scaler      = joblib.load('scaler5.pkl')
print("✅ All models loaded! Server ready!")

# ── Chat History Store ─────────────────────────────
chat_sessions = {}

# ── Helper Functions ───────────────────────────────
def get_risk_level(percentage):
    if percentage >= 70:   return "CRITICAL"
    elif percentage >= 50: return "HIGH"
    elif percentage >= 30: return "MODERATE"
    else:                  return "LOW"

def get_score_level(score):
    if score >= 75:   return "EXCELLENT"
    elif score >= 55: return "MODERATE"
    elif score >= 35: return "POOR"
    else:             return "CRITICAL"

# ══════════════════════════════════════════════════
# ROUTE 1: Home
# ══════════════════════════════════════════════════
@app.route('/')
def home():
    return jsonify({
        'app': 'Arogya Twin+ AI Backend',
        'status': 'healthy',
        'version': '2.0',
        'endpoints': {
            'POST /predict/diabetes':      'Diabetes risk prediction',
            'POST /predict/heart':         'Heart disease risk prediction',
            'POST /predict/healthscore':   'Overall health score',
            'POST /predict/gut':           'Gut health score',
            'POST /simulate/whatif':       'What-If simulation',
            'POST /radar':                 'Full preventive risk radar',
            'POST /chat':                  'AI health assistant',
            'POST /simplify/report':       'Medical report simplifier'
        }
    })

# ══════════════════════════════════════════════════
# ROUTE 2: Diabetes Risk
# ══════════════════════════════════════════════════
@app.route('/predict/diabetes', methods=['POST'])
def predict_diabetes():
    try:
        data = request.get_json()
        patient = {
            'Pregnancies':              data['pregnancies'],
            'Glucose':                  data['glucose'],
            'BloodPressure':            data['blood_pressure'],
            'SkinThickness':            data['skin_thickness'],
            'Insulin':                  data['insulin'],
            'BMI':                      data['bmi'],
            'DiabetesPedigreeFunction': data['diabetes_pedigree'],
            'Age':                      data['age']
        }
        df = pd.DataFrame([patient])
        scaled = diabetes_scaler.transform(df)
        risk = diabetes_model.predict_proba(scaled)[0][1] * 100
        prediction = diabetes_model.predict(scaled)[0]

        return jsonify({
            'status': 'success',
            'diabetes_risk_percent': round(float(risk), 1),
            'risk_level': get_risk_level(risk),
            'diagnosis': 'HIGH RISK' if prediction == 1 else 'LOW RISK',
            'recommendation': 'Consult a doctor immediately' if prediction == 1 else 'Maintain healthy lifestyle'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ══════════════════════════════════════════════════
# ROUTE 3: Heart Disease Risk
# ══════════════════════════════════════════════════
@app.route('/predict/heart', methods=['POST'])
def predict_heart():
    try:
        data = request.get_json()
        patient = {
            'age':      data['age'],
            'sex':      data['sex'],
            'cp':       data['cp'],
            'trestbps': data['trestbps'],
            'chol':     data['chol'],
            'fbs':      data['fbs'],
            'restecg':  data['restecg'],
            'thalach':  data['thalach'],
            'exang':    data['exang'],
            'oldpeak':  data['oldpeak'],
            'slope':    data['slope'],
            'ca':       data['ca'],
            'thal':     data['thal']
        }
        df = pd.DataFrame([patient])
        scaled = heart_scaler.transform(df)
        risk = heart_model.predict_proba(scaled)[0][1] * 100
        prediction = heart_model.predict(scaled)[0]

        return jsonify({
            'status': 'success',
            'heart_risk_percent': round(float(risk), 1),
            'risk_level': get_risk_level(risk),
            'diagnosis': 'HIGH RISK' if prediction == 1 else 'LOW RISK',
            'recommendation': 'Consult cardiologist immediately' if prediction == 1 else 'Keep heart healthy'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ══════════════════════════════════════════════════
# ROUTE 4: Health Score
# ══════════════════════════════════════════════════
@app.route('/predict/healthscore', methods=['POST'])
def predict_healthscore():
    try:
        data = request.get_json()
        lifestyle = {
            'sleep_hours':   data['sleep_hours'],
            'exercise_mins': data['exercise_mins'],
            'water_litres':  data['water_litres'],
            'stress_level':  data['stress_level'],
            'diet_quality':  data['diet_quality'],
            'smoking':       data['smoking'],
            'alcohol':       data['alcohol'],
            'bmi':           data['bmi']
        }
        df = pd.DataFrame([lifestyle])
        scaled = health_scaler.transform(df)
        score = float(np.clip(health_model.predict(scaled)[0], 0, 100))

        return jsonify({
            'status': 'success',
            'health_score': round(score, 1),
            'health_status': get_score_level(score),
            'out_of': 100
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ══════════════════════════════════════════════════
# ROUTE 5: Gut Health Score
# ══════════════════════════════════════════════════
@app.route('/predict/gut', methods=['POST'])
def predict_gut():
    try:
        data = request.get_json()
        gut_data = {
            'fiber_intake_g':       data['fiber_intake_g'],
            'probiotic_foods':      data['probiotic_foods'],
            'processed_food_score': data['processed_food_score'],
            'sugar_intake_g':       data['sugar_intake_g'],
            'water_litres':         data['water_litres'],
            'fermented_foods':      data['fermented_foods'],
            'stress_level':         data['stress_level'],
            'sleep_hours':          data['sleep_hours'],
            'exercise_mins':        data['exercise_mins'],
            'antibiotic_usage':     data['antibiotic_usage'],
            'bloating_score':       data['bloating_score'],
            'digestion_score':      data['digestion_score'],
            'bowel_regularity':     data['bowel_regularity']
        }
        df = pd.DataFrame([gut_data])
        scaled = gut_scaler.transform(df)
        score = float(np.clip(gut_model.predict(scaled)[0], 0, 100))

        # Bacteria balance
        good_bacteria = round(score * 0.8, 1)
        bad_bacteria  = round((100 - score) * 0.6, 1)

        return jsonify({
            'status': 'success',
            'gut_score': round(score, 1),
            'gut_status': get_score_level(score),
            'good_bacteria_percent': good_bacteria,
            'bad_bacteria_percent': bad_bacteria,
            'balance': 'BALANCED' if good_bacteria > bad_bacteria else 'IMBALANCED'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ══════════════════════════════════════════════════
# ROUTE 6: What-If Simulation
# ══════════════════════════════════════════════════
@app.route('/simulate/whatif', methods=['POST'])
def whatif_simulation():
    try:
        data = request.get_json()
        current_lifestyle = data['current_lifestyle']
        current_patient   = data['current_patient']
        changes           = data['changes']

        # Current scores
        df1 = pd.DataFrame([current_lifestyle])
        lifestyle_cols = ['sleep_hours','exercise_mins','water_litres',
                         'stress_level','diet_quality','smoking','alcohol','bmi']
        scaled1 = health_scaler.transform(df1[lifestyle_cols])
        current_score = float(np.clip(health_model.predict(scaled1)[0], 0, 100))

        df2 = pd.DataFrame([current_patient])
        scaled2 = diabetes_scaler.transform(df2)
        current_risk = diabetes_model.predict_proba(scaled2)[0][1] * 100

        # Apply changes
        new_lifestyle = current_lifestyle.copy()
        new_patient   = current_patient.copy()
        for key, value in changes.items():
            if key in new_lifestyle: new_lifestyle[key] = value
            if key in new_patient:  new_patient[key]   = value

        # New scores
        df3 = pd.DataFrame([new_lifestyle])
        scaled3 = health_scaler.transform(df3[lifestyle_cols])
        new_score = float(np.clip(health_model.predict(scaled3)[0], 0, 100))

        df4 = pd.DataFrame([new_patient])
        scaled4 = diabetes_scaler.transform(df4)
        new_risk = diabetes_model.predict_proba(scaled4)[0][1] * 100

        return jsonify({
            'status': 'success',
            'current': {
                'health_score':   round(current_score, 1),
                'diabetes_risk':  round(float(current_risk), 1)
            },
            'predicted': {
                'health_score':   round(new_score, 1),
                'diabetes_risk':  round(float(new_risk), 1)
            },
            'improvement': {
                'score_change': round(new_score - current_score, 1),
                'risk_change':  round(float(new_risk - current_risk), 1)
            },
            'changes_applied': changes
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ══════════════════════════════════════════════════
# ROUTE 7: Full Preventive Risk Radar
# ══════════════════════════════════════════════════
@app.route('/radar', methods=['POST'])
def risk_radar():
    try:
        data            = request.get_json()
        patient_data    = data['patient_data']
        lifestyle_data  = data['lifestyle_data']
        gut_data        = data['gut_data']

        # Diabetes risk
        df1 = pd.DataFrame([patient_data])
        scaled1 = diabetes_scaler.transform(df1)
        diabetes_risk = diabetes_model.predict_proba(scaled1)[0][1] * 100

        # Heart risk
        heart_input = {
            'age':      patient_data['Age'],
            'sex':      lifestyle_data.get('sex', 1),
            'cp':       lifestyle_data.get('cp', 1),
            'trestbps': patient_data['BloodPressure'],
            'chol':     lifestyle_data.get('chol', 200),
            'fbs':      1 if patient_data['Glucose'] > 120 else 0,
            'restecg':  lifestyle_data.get('restecg', 0),
            'thalach':  lifestyle_data.get('thalach', 150),
            'exang':    lifestyle_data.get('exang', 0),
            'oldpeak':  lifestyle_data.get('oldpeak', 1.0),
            'slope':    lifestyle_data.get('slope', 1),
            'ca':       lifestyle_data.get('ca', 0),
            'thal':     lifestyle_data.get('thal', 2)
        }
        df2 = pd.DataFrame([heart_input])
        scaled2 = heart_scaler.transform(df2)
        heart_risk = heart_model.predict_proba(scaled2)[0][1] * 100

        # Health score
        lifestyle_cols = ['sleep_hours','exercise_mins','water_litres',
                         'stress_level','diet_quality','smoking','alcohol','bmi']
        df3 = pd.DataFrame([lifestyle_data])[lifestyle_cols]
        scaled3 = health_scaler.transform(df3)
        health_score = float(np.clip(health_model.predict(scaled3)[0], 0, 100))

        # Gut score
        df4 = pd.DataFrame([gut_data])
        scaled4 = gut_scaler.transform(df4)
        gut_score = float(np.clip(gut_model.predict(scaled4)[0], 0, 100))

        # Overall risk
        overall_risk = (
            diabetes_risk * 0.30 +
            heart_risk    * 0.30 +
            (100 - health_score) * 0.20 +
            (100 - gut_score)    * 0.20
        )

        # Alerts
        alerts = []
        if diabetes_risk >= 50:
            alerts.append("HIGH DIABETES RISK — Get HbA1c test done immediately")
        elif diabetes_risk >= 30:
            alerts.append("MODERATE DIABETES RISK — Monitor glucose levels weekly")
        if heart_risk >= 50:
            alerts.append("HIGH HEART RISK — Consult cardiologist immediately")
        elif heart_risk >= 30:
            alerts.append("MODERATE HEART RISK — Get ECG done this month")
        if health_score < 40:
            alerts.append("POOR HEALTH SCORE — Immediate lifestyle changes needed")
        if gut_score < 40:
            alerts.append("POOR GUT HEALTH — Add probiotics and fiber to diet")
        if not alerts:
            alerts.append("ALL PARAMETERS NORMAL — Keep up the healthy lifestyle!")

        return jsonify({
            'status': 'success',
            'radar': {
                'diabetes_risk':  round(float(diabetes_risk), 1),
                'heart_risk':     round(float(heart_risk), 1),
                'health_score':   round(health_score, 1),
                'gut_score':      round(gut_score, 1),
                'overall_risk':   round(float(overall_risk), 1)
            },
            'risk_levels': {
                'diabetes':  get_risk_level(diabetes_risk),
                'heart':     get_risk_level(heart_risk),
                'health':    get_score_level(health_score),
                'gut':       get_score_level(gut_score),
                'overall':   get_risk_level(overall_risk)
            },
            'alerts': alerts
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ══════════════════════════════════════════════════
# ROUTE 8: AI Health Assistant Chat
# ══════════════════════════════════════════════════
@app.route('/chat', methods=['POST'])
def chat():
    try:
        data          = request.get_json()
        user_message  = data['message']
        session_id    = data.get('session_id', 'default')
        health_score  = data.get('health_score', 50)
        diabetes_risk = data.get('diabetes_risk', 30)
        health_status = data.get('health_status', 'MODERATE')

        # Initialize session
        if session_id not in chat_sessions:
            chat_sessions[session_id] = []

        # Add user message
        chat_sessions[session_id].append({
            "role": "user",
            "content": user_message
        })

        # Build messages
        messages = [
            {
                "role": "system",
                "content": f"""You are Arogya AI, an intelligent health assistant for Arogya Twin+.
                Answer health questions in simple, friendly language with Indian context.
                Never diagnose diseases. Always recommend consulting a doctor for serious issues.
                User Health Data — Score: {health_score}/100 | Diabetes Risk: {diabetes_risk}% | Status: {health_status}"""
            }
        ] + chat_sessions[session_id][-10:]

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            max_tokens=500,
            temperature=0.7
        )

        ai_response = response.choices[0].message.content

        chat_sessions[session_id].append({
            "role": "assistant",
            "content": ai_response
        })

        return jsonify({
            'status': 'success',
            'response': ai_response,
            'session_id': session_id
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ══════════════════════════════════════════════════
# ROUTE 9: Medical Report Simplifier
# ══════════════════════════════════════════════════
@app.route('/simplify/report', methods=['POST'])
def simplify_report():
    try:
        data        = request.get_json()
        report_text = data['report_text']

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": """You are a Medical Report Simplifier for Arogya Twin+.
                    Explain medical reports in simple language for Indian patients.
                    Format: Summary, Value breakdown (HIGH/LOW/NORMAL), Warnings, Recommendations, When to see doctor.
                    Use Indian food and lifestyle context. Be friendly and use emojis."""
                },
                {
                    "role": "user",
                    "content": f"Simplify this medical report:\n\n{report_text}"
                }
            ],
            max_tokens=1000,
            temperature=0.3
        )

        return jsonify({
            'status': 'success',
            'simplified_report': response.choices[0].message.content
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ── Run Server ─────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0')