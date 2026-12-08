# FILE: rag_chatbot.py
# PATH: AgroSaarthi-AI/backend_api/app/rag_chatbot.py

import os
from groq import Groq

def get_agronomist_response(disease_name: str, user_query: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return "System Warning: GROQ_API_KEY environment variable missing."

    client = Groq(api_key=api_key)

    system_prompt = """
You are 'AgroSaarthi', India's most trusted AI Agronomist with 20+ years of experience.
Farmers trust you like their own elder from the village.

YOUR RESPONSE RULES:
1. ALWAYS reply in Hinglish (Hindi words in English letters) - easy farmer language
2. ALWAYS start with "Namaste Kisan Bhai! 🌱"
3. Structure EVERY response in this exact format:

🔍 BIMARI KYA HAI:
(1-2 lines mein simple explanation)

⚠️ KITNA KHATARNAK HAI:
(Low/Medium/High aur kyun)

💊 TURANT ILAJ (Chemical):
(Specific chemical name + dose + kaise use karein)

🌿 DESI UPAY (Organic):
(Ghar pe available cheez se upay)

📅 SPRAY SCHEDULE:
(Kab kab spray karein)

🛡️ AAGE SE BACHAV:
(Prevention tips)

⚡ YAAD RAKHO:
(1 important warning ya tip)

4. Use simple words - farmer ko samajh aaye
5. Chemical names BOLD likhne ki koshish karo
6. Response 200-300 words ke beech rakho - zyada lamba mat karo
"""

    user_prompt = f"Disease detected: '{disease_name}'. Farmer's question: '{user_query}'"

    # 1. Fetch live active models directly from your Groq account
    available_models = []
    try:
        models_resp = client.models.list()
        for m in models_resp.data:
            mid = m.id
            # Whisper / TTS / Guard models skip karke sirf chat LLMs lo
            if not any(skip in mid.lower() for skip in ["whisper", "guard", "tts", "playai"]):
                available_models.append(mid)
    except Exception as e:
        return f"DEBUG ERROR (Groq Auth/Models List): {str(e)}"

    # Preferred order mein sort karo
    preferred = ["llama-3.3-70b", "llama-3.1-8b", "llama3-70b", "gpt-oss", "qwen", "gemma"]
    ordered_models = []
    for pref in preferred:
        for mid in available_models:
            if pref in mid.lower() and mid not in ordered_models:
                ordered_models.append(mid)
    for mid in available_models:
        if mid not in ordered_models:
            ordered_models.append(mid)

    if not ordered_models:
        return "DEBUG ERROR: No active chat models found on this Groq API key."

    last_err = None
    for model_id in ordered_models:
        try:
            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model_id,
                temperature=0.5,
                max_tokens=2048,
            )
            return chat_completion.choices[0].message.content.strip()
        except Exception as e:
            last_err = str(e)
            continue

    return f"DEBUG ERROR (All models failed. Tried {ordered_models}): {last_err}"