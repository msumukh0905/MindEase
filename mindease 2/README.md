# MindEase — Mental Health Chatbot for Students

A Flask chatbot that offers supportive conversation for students dealing with stress,
anxiety, loneliness and academic pressure. Replies come from **Google Gemini**, with a
fully local NLP engine (TF-IDF intent matching + sentiment lexicon) for coping tips and
as an offline fallback.

## How it works
1. **Crisis check (local, always first).** Messages containing crisis phrases skip Gemini and
   get a fixed response with helpline numbers.
2. **Local intent + sentiment** pick a coping tip.
3. **Gemini** writes the conversational reply using the last few turns of history.
   If no key is set or the request fails, the app falls back to the local template reply.

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env        # then add your GEMINI_API_KEY
python app.py
```
Open http://127.0.0.1:5000. Get a key at https://aistudio.google.com/apikey.

## Configuration (.env)
| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Enables Gemini replies |
| `GEMINI_MODEL` | Model name (default `gemini-2.5-flash`) |
| `SECRET_KEY` | Flask session secret; set a real value in production |
| `FLASK_DEBUG` | Set to `1` for debug mode |

## Layout
```
app.py                  Flask routes
chatbot/                nlp_engine.py, gemini_client.py, data.py
templates/index.html    UI
static/css, static/js   Styles and client script
```

## Notes
- Verify the helpline numbers in `chatbot/data.py` before deploying.
- Conversation history is stored in memory and is lost on restart.
- MindEase is not a medical service and does not diagnose.
