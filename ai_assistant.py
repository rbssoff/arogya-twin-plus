from groq import Groq
from dotenv import load_dotenv
import os

# ── Load API Key ───────────────────────────────────
load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# ── Chat History ───────────────────────────────────
chat_history = []

# ── System Prompt ──────────────────────────────────
SYSTEM_PROMPT = """You are Arogya AI, an intelligent health assistant for Arogya Twin+ — 
India's AI powered personalized health platform.

Your role:
- Answer health related questions in simple, friendly language
- Explain medical reports and terms in plain English
- Give lifestyle and diet recommendations
- Suggest when to see a doctor
- Focus on Indian diet, lifestyle and health conditions
- Be empathetic, clear and supportive

Important rules:
- Never diagnose diseases directly
- Always recommend consulting a doctor for serious issues
- Keep responses concise and easy to understand
- Use simple language suitable for all age groups
- When relevant, reference Indian foods, habits and conditions"""

def get_ai_response(user_message, health_score=50, diabetes_risk=30, health_status="MODERATE"):
    # Add user message to history
    chat_history.append({
        "role": "user",
        "content": user_message
    })

    # Build messages for API
    messages = [
        {
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n\nUser Health Data:\n- Health Score: {health_score}/100\n- Diabetes Risk: {diabetes_risk}%\n- Health Status: {health_status}"
        }
    ] + chat_history

    # Call Groq API
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=500,
        temperature=0.7
    )

    ai_response = response.choices[0].message.content

    # Save assistant response to history
    chat_history.append({
        "role": "assistant",
        "content": ai_response
    })

    return ai_response

# ── Run Chatbot ────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("AROGYA TWIN+ | AI Health Assistant")
    print("=" * 50)
    print("Powered by Groq + LLaMA 3.3 70B")
    print("Type 'quit' to exit\n")

    # Sample user health data
    user_health_score = 39.1
    user_diabetes_risk = 41.2
    user_health_status = "POOR"

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == 'quit':
            print("Arogya AI: Stay healthy! Goodbye! 🙏")
            break

        if not user_input:
            continue

        print("\nArogya AI: ", end="", flush=True)
        response = get_ai_response(
            user_input,
            health_score=user_health_score,
            diabetes_risk=user_diabetes_risk,
            health_status=user_health_status
        )
        print(response)
        print()