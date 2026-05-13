# Arogya Twin+ — Complete API Documentation
## Version 2.0 | Built by RB Sarrvesh Sai (AI/ML)

---

## 🚀 Getting Started

### Base URL (Local)
http://localhost:5000

### Base URL (Network — for teammates)
http://192.168.1.10:5000

### How to Start the Server
```bash
python app.py
```

### Required Libraries
```bash
pip install scikit-learn pandas numpy joblib flask groq python-dotenv
```

---

## 📡 ALL ENDPOINTS

---

### 1. 🏠 Health Check
**GET** `/`

**Description:** Check if server is running

**Response:**
```json
{
  "app": "Arogya Twin+ AI Backend",
  "status": "healthy",
  "version": "2.0"
}
```

---

### 2. 🩸 Diabetes Risk Prediction
**POST** `/predict/diabetes`

**Request Body:**
```json
{
  "pregnancies": 2,
  "glucose": 145,
  "blood_pressure": 85,
  "skin_thickness": 30,
  "insulin": 100,
  "bmi": 29.0,
  "diabetes_pedigree": 0.5,
  "age": 42
}
```

**Response:**
```json
{
  "status": "success",
  "diabetes_risk_percent": 50.7,
  "risk_level": "HIGH",
  "diagnosis": "HIGH RISK",
  "recommendation": "Consult a doctor immediately"
}
```

**Risk Levels:** LOW / MODERATE / HIGH / CRITICAL

---

### 3. ❤️ Heart Disease Risk Prediction
**POST** `/predict/heart`

**Request Body:**
```json
{
  "age": 55,
  "sex": 1,
  "cp": 3,
  "trestbps": 140,
  "chol": 250,
  "fbs": 1,
  "restecg": 1,
  "thalach": 150,
  "exang": 1,
  "oldpeak": 2.5,
  "slope": 2,
  "ca": 1,
  "thal": 2
}
```

**Field Guide:**
| Field | Meaning | Values |
|-------|---------|--------|
| sex | Gender | 1=Male, 0=Female |
| cp | Chest pain type | 0-3 |
| trestbps | Resting blood pressure | mmHg |
| chol | Cholesterol | mg/dL |
| fbs | Fasting blood sugar >120 | 1=Yes, 0=No |
| restecg | Resting ECG | 0-2 |
| thalach | Max heart rate | bpm |
| exang | Exercise induced angina | 1=Yes, 0=No |
| oldpeak | ST depression | 0-6 |
| slope | Slope of ST segment | 0-2 |
| ca | Major vessels colored | 0-4 |
| thal | Thalassemia | 0-3 |

**Response:**
```json
{
  "status": "success",
  "heart_risk_percent": 95.8,
  "risk_level": "CRITICAL",
  "diagnosis": "HIGH RISK",
  "recommendation": "Consult cardiologist immediately"
}
```

---

### 4. 💚 Overall Health Score
**POST** `/predict/healthscore`

**Request Body:**
```json
{
  "sleep_hours": 6,
  "exercise_mins": 20,
  "water_litres": 2.0,
  "stress_level": 7,
  "diet_quality": 5,
  "smoking": 0,
  "alcohol": 1,
  "bmi": 27.0
}
```

**Field Guide:**
| Field | Range | Meaning |
|-------|-------|---------|
| sleep_hours | 4-9 | Hours of sleep per night |
| exercise_mins | 0-90 | Minutes of exercise per day |
| water_litres | 0.5-4 | Litres of water per day |
| stress_level | 1-10 | 1=No stress, 10=Extreme stress |
| diet_quality | 1-10 | 1=Very poor, 10=Excellent |
| smoking | 0 or 1 | 0=No, 1=Yes |
| alcohol | 0 or 1 | 0=No, 1=Yes |
| bmi | 16-40 | Body Mass Index |

**Response:**
```json
{
  "status": "success",
  "health_score": 39.1,
  "health_status": "POOR",
  "out_of": 100
}
```

**Health Status:** EXCELLENT / MODERATE / POOR / CRITICAL

---

### 5. 🦠 Gut Health Score
**POST** `/predict/gut`

**Request Body:**
```json
{
  "fiber_intake_g": 12,
  "probiotic_foods": 3,
  "processed_food_score": 7,
  "sugar_intake_g": 60,
  "water_litres": 1.5,
  "fermented_foods": 2,
  "stress_level": 8,
  "sleep_hours": 6,
  "exercise_mins": 15,
  "antibiotic_usage": 0,
  "bloating_score": 5,
  "digestion_score": 5,
  "bowel_regularity": 5
}
```

**Field Guide:**
| Field | Range | Meaning |
|-------|-------|---------|
| fiber_intake_g | 5-40 | Grams of fiber per day |
| probiotic_foods | 0-10 | Probiotic food servings |
| processed_food_score | 1-10 | 10=Lots of processed food |
| sugar_intake_g | 10-100 | Grams of sugar per day |
| fermented_foods | 0-10 | Fermented food servings |
| antibiotic_usage | 0 or 1 | Recent antibiotic use |
| bloating_score | 0-10 | 10=Severe bloating |
| digestion_score | 0-10 | 10=Severe digestion issues |
| bowel_regularity | 0-10 | 10=Very regular |

**Response:**
```json
{
  "status": "success",
  "gut_score": 22.9,
  "gut_status": "CRITICAL",
  "good_bacteria_percent": 18.4,
  "bad_bacteria_percent": 46.2,
  "balance": "IMBALANCED"
}
```

---

### 6. 🔮 What-If Simulation
**POST** `/simulate/whatif`

**Request Body:**
```json
{
  "current_lifestyle": {
    "sleep_hours": 6,
    "exercise_mins": 10,
    "water_litres": 1.5,
    "stress_level": 8,
    "diet_quality": 4,
    "smoking": 0,
    "alcohol": 1,
    "bmi": 29
  },
  "current_patient": {
    "Pregnancies": 2,
    "Glucose": 140,
    "BloodPressure": 80,
    "SkinThickness": 30,
    "Insulin": 100,
    "BMI": 29,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 35
  },
  "changes": {
    "exercise_mins": 45,
    "stress_level": 5,
    "bmi": 26
  }
}
```

**Response:**
```json
{
  "status": "success",
  "current": {
    "health_score": 34.3,
    "diabetes_risk": 41.2
  },
  "predicted": {
    "health_score": 46.5,
    "diabetes_risk": 41.2
  },
  "improvement": {
    "score_change": 12.2,
    "risk_change": 0.0
  },
  "changes_applied": {
    "exercise_mins": 45,
    "stress_level": 5,
    "bmi": 26
  }
}
```

---

### 7. 🎯 Full Preventive Risk Radar
**POST** `/radar`

**Request Body:**
```json
{
  "patient_data": {
    "Pregnancies": 2,
    "Glucose": 145,
    "BloodPressure": 85,
    "SkinThickness": 30,
    "Insulin": 100,
    "BMI": 29,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 42
  },
  "lifestyle_data": {
    "sleep_hours": 6,
    "exercise_mins": 15,
    "water_litres": 1.5,
    "stress_level": 8,
    "diet_quality": 4,
    "smoking": 0,
    "alcohol": 1,
    "bmi": 29,
    "sex": 1,
    "cp": 2,
    "chol": 230,
    "restecg": 0,
    "thalach": 148,
    "exang": 0,
    "oldpeak": 1.5,
    "slope": 1,
    "ca": 0,
    "thal": 2
  },
  "gut_data": {
    "fiber_intake_g": 12,
    "probiotic_foods": 3,
    "processed_food_score": 7,
    "sugar_intake_g": 60,
    "water_litres": 1.5,
    "fermented_foods": 2,
    "stress_level": 8,
    "sleep_hours": 6,
    "exercise_mins": 15,
    "antibiotic_usage": 0,
    "bloating_score": 5,
    "digestion_score": 5,
    "bowel_regularity": 5
  }
}
```

**Response:**
```json
{
  "status": "success",
  "radar": {
    "diabetes_risk": 50.7,
    "heart_risk": 95.8,
    "health_score": 35.1,
    "gut_score": 27.0,
    "overall_risk": 71.5
  },
  "risk_levels": {
    "diabetes": "HIGH",
    "heart": "CRITICAL",
    "health": "POOR",
    "gut": "CRITICAL",
    "overall": "CRITICAL"
  },
  "alerts": [
    "HIGH DIABETES RISK — Get HbA1c test done immediately",
    "HIGH HEART RISK — Consult cardiologist immediately",
    "POOR HEALTH SCORE — Immediate lifestyle changes needed",
    "POOR GUT HEALTH — Add probiotics and fiber to diet"
  ]
}
```

---

### 8. 🤖 AI Health Assistant Chat
**POST** `/chat`

**Request Body:**
```json
{
  "message": "My glucose is high, what should I eat?",
  "session_id": "user_123",
  "health_score": 39.1,
  "diabetes_risk": 50.7,
  "health_status": "POOR"
}
```

**Notes:**
- `session_id` — unique ID per user to maintain conversation history
- `health_score`, `diabetes_risk`, `health_status` — pass user's current scores
- Send same `session_id` for follow up messages in same conversation

**Response:**
```json
{
  "status": "success",
  "response": "High glucose levels can be a concern...",
  "session_id": "user_123"
}
```

---

### 9. 📋 Medical Report Simplifier
**POST** `/simplify/report`

**Request Body:**
```json
{
  "report_text": "Hemoglobin: 10.2 g/dL (Normal: 13.5-17.5)\nWBC Count: 11,500 cells/mcL..."
}
```

**Response:**
```json
{
  "status": "success",
  "simplified_report": "📋 REPORT SUMMARY\n..."
}
```

---

## ⚠️ Error Response Format

All endpoints return this on error:
```json
{
  "status": "error",
  "message": "Description of what went wrong"
}
```

---

## 📁 Files Needed to Run Server
Arogya Twin+/
├── app.py                  ← Main server file
├── model1_diabetes.pkl     ← Diabetes model
├── scaler1.pkl             ← Diabetes scaler
├── model2_healthscore.pkl  ← Health score model
├── scaler2.pkl             ← Health score scaler
├── model4_heart.pkl        ← Heart model
├── scaler4.pkl             ← Heart scaler
├── heart_columns.pkl       ← Heart columns
├── model5_gut.pkl          ← Gut model
├── scaler5.pkl             ← Gut scaler
├── .env                    ← API keys
└── diabetes.csv            ← Dataset

---

## 👥 Team Integration Guide

### For Vijayalakshmi (Backend):
1. Get the entire `Arogya Twin+` folder from Sarrvesh
2. Install libraries: `pip install scikit-learn pandas numpy joblib flask groq python-dotenv`
3. Add GROQ_API_KEY to `.env` file
4. Run: `python app.py`
5. Server starts at `http://localhost:5000`
6. Call any endpoint using HTTP POST requests

### For Varshini (Frontend):
1. All API calls are simple HTTP POST requests
2. Send JSON data → Get JSON response
3. Base URL: `http://localhost:5000`
4. Use fetch() or axios in React to call endpoints
5. Display the returned scores and risk levels in UI

---

*Built with ❤️ by Vision Vortex Team | Arogya Twin+ | AI4India Hackathon*