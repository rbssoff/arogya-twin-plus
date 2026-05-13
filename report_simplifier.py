from groq import Groq
from dotenv import load_dotenv
import os

# ── Load API Key ───────────────────────────────────
load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# ── System Prompt ──────────────────────────────────
SYSTEM_PROMPT = """You are a Medical Report Simplifier for Arogya Twin+.
Your job is to take complex medical reports and blood test results and 
explain them in simple, easy to understand language for Indian patients.

Rules:
- Explain every medical term in simple English
- Give normal ranges for each value
- Clearly say if a value is HIGH, LOW or NORMAL
- Use simple Indian context where possible
- Be reassuring but honest
- Always recommend consulting a doctor
- Format your response clearly with sections
- Use emojis to make it friendly and readable

Response Format:
1. 📋 REPORT SUMMARY (2-3 lines overview)
2. 🔬 VALUE BY VALUE BREAKDOWN (explain each value)
3. ⚠️ THINGS TO WATCH OUT FOR
4. ✅ WHAT IS NORMAL
5. 💡 LIFESTYLE RECOMMENDATIONS
6. 👨‍⚕️ WHEN TO SEE A DOCTOR"""

def simplify_report(report_text):
    print("\n🔄 Analyzing your medical report...")
    print("=" * 50)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Please simplify this medical report:\n\n{report_text}"}
        ],
        max_tokens=1000,
        temperature=0.3
    )

    return response.choices[0].message.content

# ── Test With Sample Reports ───────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("AROGYA TWIN+ | Medical Report Simplifier")
    print("=" * 50)

    # Sample Blood Test Report
    sample_report_1 = """
    COMPLETE BLOOD COUNT (CBC) REPORT
    Patient: Male, 35 years
    
    Hemoglobin: 10.2 g/dL (Normal: 13.5-17.5)
    WBC Count: 11,500 cells/mcL (Normal: 4,500-11,000)
    Platelet Count: 420,000/mcL (Normal: 150,000-400,000)
    RBC Count: 3.8 million/mcL (Normal: 4.5-5.5)
    Hematocrit: 31% (Normal: 41-53%)
    MCV: 72 fL (Normal: 80-100)
    MCH: 24 pg (Normal: 27-33)
    Neutrophils: 78% (Normal: 50-70%)
    Lymphocytes: 18% (Normal: 20-40%)
    """

    print("\n📄 TEST 1: Blood Count Report")
    result1 = simplify_report(sample_report_1)
    print(result1)

    print("\n" + "=" * 50)

    # Sample Diabetes Report
    sample_report_2 = """
    DIABETES SCREENING REPORT
    Patient: Female, 45 years
    
    Fasting Blood Glucose: 126 mg/dL (Normal: 70-100)
    HbA1c: 7.2% (Normal: Below 5.7%)
    Post Prandial Glucose: 198 mg/dL (Normal: Below 140)
    Insulin Fasting: 18 uIU/mL (Normal: 2-25)
    C-Peptide: 3.2 ng/mL (Normal: 0.8-3.1)
    Creatinine: 0.9 mg/dL (Normal: 0.6-1.1)
    eGFR: 82 mL/min (Normal: Above 60)
    """

    print("\n📄 TEST 2: Diabetes Report")
    result2 = simplify_report(sample_report_2)
    print(result2)

    print("\n" + "=" * 50)
    print("✅ Medical Report Simplifier Working!")
    print("\n💡 In the app, users can paste their own reports")
    print("   and get instant plain English explanations!")