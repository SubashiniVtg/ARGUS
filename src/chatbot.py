# src/chatbot.py
import sqlite3, os, uuid, datetime, json
from textblob import TextBlob
from .audio_emotion import map_audio_features_to_emotion
from pathlib import Path

# Optional OpenAI usage (for human-like followups & summaries)
openai = None
OPENAI_API_KEY = os.environ.get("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")  # make sure to set your env var

if OPENAI_API_KEY:
    try:
        import openai as _openai
        _openai.api_key = OPENAI_API_KEY
        openai = _openai
    except Exception:
        openai = None

DB = "outputs/chat_sessions.db"
os.makedirs("outputs", exist_ok=True)

ADVICE = {
    "happy": ["Keep enjoying your day!", "Share your happiness with someone you trust."],
    "sad": ["Talk to a friend or family member.", "Consider a short walk or breathing exercises."],
    "angry": ["Take deep breaths.", "Step away for a few minutes."],
    "fear": ["Grounding techniques can help.", "Talk to someone you trust if possible."],
    "neutral": ["Take some rest.", "Consider mindfulness or a short break."],
    "ended": ["Chat ended."]
}

# --- DB helper ---
def _conn():
    conn = sqlite3.connect(DB, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS answers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, answer_text TEXT, audio_path TEXT,
        text_emotion TEXT, audio_emotion TEXT, combined_emotion TEXT, ts TEXT
    )""")
    conn.commit()
    return conn

# --- Text emotion detection ---
def detect_text_emotion(text):
    if not text or text.strip() == "":
        return "neutral"
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity >= 0.4: return "happy"
    if polarity <= -0.35: return "angry"
    t = text.lower()
    if any(k in t for k in ["sad","depress","upset","down","unhappy"]): return "sad"
    if any(k in t for k in ["scared","afraid","fearful","anxious","worried"]): return "fear"
    return "neutral" if abs(polarity) < 0.2 else ("happy" if polarity > 0 else "sad")

def fuse_emotions(text_em, audio_em):
    if audio_em and audio_em == text_em: return text_em
    if audio_em and text_em == "neutral": return audio_em
    if audio_em and text_em != "neutral" and audio_em != "neutral":
        if audio_em in ["angry","fear"] or text_em in ["angry","fear"]:
            return audio_em if audio_em in ["angry","fear"] else text_em
    return text_em

# --- Generate follow-up ---
def generate_followup(combined_emotion, recent_text=None):
    if openai:
        prompt = f"You are a supportive assistant. The user's emotion is: {combined_emotion}. Recent message: {recent_text}\nGive one empathetic follow-up question to better understand the user's situation (short)."
        try:
            resp = openai.Completion.create(model="gpt-3.5-turbo", prompt=prompt, max_tokens=60)
            return resp.choices[0].text.strip()
        except Exception:
            pass
    if combined_emotion == "sad":
        return "I’m sorry to hear that — would you like to tell me what happened?"
    if combined_emotion == "angry":
        return "That sounds frustrating. What specifically made you feel angry?"
    if combined_emotion == "fear":
        return "I understand. What is worrying you the most right now?"
    if combined_emotion == "happy":
        return "That’s great — what made you feel good today?"
    return "Would you like to share more about how you're feeling?"

# --- Main chat receiver ---
def chat_receive_dynamic(session_id, answer_text=None, audio_path=None, audio_emotion=None):
    # Check for end-chat keywords
    END_CHAT_KEYWORDS = ["thanks", "thank you", "bye", "goodbye", "exit", "stop"]
    if answer_text and any(word in answer_text.lower() for word in END_CHAT_KEYWORDS):
        ts = datetime.datetime.utcnow().isoformat()
        conn = _conn()
        conn.execute("""INSERT INTO answers (session_id, answer_text, audio_path, text_emotion, audio_emotion, combined_emotion, ts)
                        VALUES (?,?,?,?,?,?,?)""", (session_id, answer_text, audio_path, None, None, "ended", ts))
        conn.commit(); conn.close()
        return {
            "session_id": session_id,
            "combined_emotion": "ended",
            "next_question": "Thank you for chatting! Take care 🙂",
            "advice": []
        }

    # Normal processing
    text_em = detect_text_emotion(answer_text) if answer_text is not None else None
    audio_em = None
    if audio_path:
        if audio_emotion and isinstance(audio_emotion, dict):
            audio_em = audio_emotion.get("emotion")
        else:
            af = map_audio_features_to_emotion(audio_path)
            audio_em = af.get("emotion")
    combined = fuse_emotions(text_em, audio_em) if text_em or audio_em else "neutral"

    # Store to DB
    ts = datetime.datetime.utcnow().isoformat()
    conn = _conn()
    conn.execute("""INSERT INTO answers (session_id, answer_text, audio_path, text_emotion, audio_emotion, combined_emotion, ts)
                    VALUES (?,?,?,?,?,?,?)""", (session_id, answer_text, audio_path, text_em, audio_em, combined, ts))
    conn.commit(); conn.close()

    next_q = generate_followup(combined, recent_text=(answer_text or ""))
    return {
        "session_id": session_id,
        "combined_emotion": combined,
        "next_question": next_q,
        "advice": ADVICE.get(combined, []),
    }

# --- Chat history fetcher ---
def get_chat_history(session_id):
    conn = _conn()
    cur = conn.cursor()
    cur.execute("""SELECT answer_text, audio_path, text_emotion, audio_emotion, combined_emotion, ts
                   FROM answers WHERE session_id=? ORDER BY id ASC""", (session_id,))
    rows = cur.fetchall(); conn.close()
    out = []
    for r in rows:
        out.append({
            "answer_text": r[0],
            "audio_path": r[1],
            "text_emotion": r[2],
            "audio_emotion": r[3],
            "combined_emotion": r[4],
            "ts": r[5]
        })
    return out





# import sqlite3, os, uuid, datetime
# from textblob import TextBlob
# from .audio_emotion import map_audio_features_to_emotion

# DB = "outputs/chat_sessions.db"
# os.makedirs("outputs", exist_ok=True)

# ADVICE = {
#     "happy": ["Keep enjoying your day!", "Share your happiness with someone!"],
#     "sad": ["Consider talking to a close friend.", "Go for a short walk to refresh."],
#     "angry": ["Take deep breaths.", "Step away for a few minutes."],
#     "fear": ["Try grounding techniques.", "Speak with someone you trust."],
#     "neutral": ["Keep observing your feelings.", "Maybe relax for a while."]
# }

# def _conn():
#     conn = sqlite3.connect(DB, check_same_thread=False)
#     conn.execute("""CREATE TABLE IF NOT EXISTS answers (
#         id INTEGER PRIMARY KEY AUTOINCREMENT,
#         session_id TEXT, answer_text TEXT, audio_path TEXT,
#         text_emotion TEXT, audio_emotion TEXT, combined_emotion TEXT, ts TEXT
#     )""")
#     conn.commit()
#     return conn

# def detect_text_emotion(text):
#     if not text or text.strip()=="": return "neutral"
#     blob = TextBlob(text)
#     polarity = blob.sentiment.polarity
#     if polarity >= 0.4: return "happy"
#     if polarity <= -0.35: return "angry"
#     t = text.lower()
#     if any(k in t for k in ["sad","depress","upset","down","unhappy"]): return "sad"
#     if any(k in t for k in ["scared","afraid","fearful","anxious","worried"]): return "fear"
#     return "neutral" if abs(polarity)<0.2 else ("happy" if polarity>0 else "sad")

# def fuse_emotions(text_em, audio_em):
#     if audio_em and audio_em == text_em: return text_em
#     if audio_em and text_em=="neutral": return audio_em
#     if audio_em and text_em!="neutral" and audio_em!="neutral":
#         if audio_em in ["angry","fear"] or text_em in ["angry","fear"]:
#             return audio_em if audio_em in ["angry","fear"] else text_em
#     return text_em

# def chat_receive_dynamic(session_id, answer_text=None, audio_path=None):
#     text_em = detect_text_emotion(answer_text)
#     audio_em = None
#     if audio_path:
#         audio_features = map_audio_features_to_emotion(audio_path)
#         audio_em = audio_features.get("emotion")
#     combined_em = fuse_emotions(text_em, audio_em)

#     # Store answer
#     ts = datetime.datetime.utcnow().isoformat()
#     conn = _conn()
#     conn.execute("""INSERT INTO answers
#         (session_id, answer_text, audio_path, text_emotion, audio_emotion, combined_emotion, ts)
#         VALUES (?,?,?,?,?,?,?)""",
#         (session_id, answer_text, audio_path, text_em, audio_em, combined_em, ts))
#     conn.commit(); conn.close()

#     # AI-like dynamic questions
#     next_question = {
#         "sad": "I see you're feeling sad. Can you tell me why?",
#         "angry": "It seems you're upset. What made you feel angry?",
#         "fear": "I sense some anxiety. What is worrying you?",
#         "happy": "You're feeling good! What made your day nice?",
#         "neutral": "Would you like to share more about how you're feeling?"
#     }.get(combined_em, "Can you tell me more about it?")

#     return {
#         "combined_emotion": combined_em,
#         "next_question": next_question,
#         "advice": ADVICE.get(combined_em)
#     }

# def get_chat_history(session_id):
#     conn = _conn()
#     cur = conn.cursor()
#     cur.execute("""SELECT answer_text, audio_path, text_emotion, audio_emotion, combined_emotion, ts
#                    FROM answers WHERE session_id=? ORDER BY id ASC""", (session_id,))
#     rows = cur.fetchall(); conn.close()
#     return [{"text": r[0], "audio": r[1], "text_emotion": r[2], "audio_emotion": r[3], "combined": r[4], "ts": r[5]} for r in rows]

