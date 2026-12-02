"""
MindEase — Mental Health Chatbot for Students (Flask backend).

Setup:
    pip install -r requirements.txt
    cp .env.example .env     # add your GEMINI_API_KEY
    python app.py
Open http://127.0.0.1:5000

Without a Gemini key the app still works using the local NLP engine.
"""

import os
import uuid

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from flask import Flask, render_template, request, jsonify, session

from chatbot import ChatbotEngine

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")

engine = ChatbotEngine()

# In-memory per-session history: {session_id: [{role, text}, ...]}
CONVERSATIONS = {}
MAX_HISTORY_TURNS = 20
MAX_MESSAGE_CHARS = 500


@app.route("/")
def index():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    CONVERSATIONS.setdefault(session["session_id"], [])
    return render_template("index.html", mode=engine.mode)


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()[:MAX_MESSAGE_CHARS]
    if not message:
        return jsonify({"error": "Empty message"}), 400

    session_id = session.setdefault("session_id", str(uuid.uuid4()))
    history = CONVERSATIONS.setdefault(session_id, [])

    result = engine.respond(message, history=history)

    history.append({"role": "user", "text": message})
    history.append({"role": "bot", "text": result["reply"]})
    CONVERSATIONS[session_id] = history[-MAX_HISTORY_TURNS * 2:]
    return jsonify(result)


@app.route("/api/reset", methods=["POST"])
def reset():
    CONVERSATIONS[session.get("session_id")] = []
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
