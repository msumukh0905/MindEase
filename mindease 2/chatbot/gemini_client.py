"""Gemini-powered reply generation for MindEase.

If no API key is set, the SDK is missing, or a request fails, `reply()`
returns None and the caller falls back to the local NLP engine.
"""

import logging
import os

try:
    from google import genai
    from google.genai import types
except ImportError:  # SDK not installed -> local-only mode
    genai = None
    types = None

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are MindEase, a warm, supportive chat companion for college students.
- Listen first. Reflect what the student said, validate feelings, then offer at most one small, practical idea.
- Keep replies short: 2-4 sentences, plain language, no headings, no bullet lists.
- Ask at most one gentle follow-up question.
- You are not a therapist. Never diagnose, never recommend medication, never claim to replace professional help.
- If the student seems to be in danger or mentions self-harm, encourage them to contact a helpline or someone they trust right now.
- Stay on topic: wellbeing, stress, studies, relationships, motivation. Politely steer back if asked for anything else."""


class GeminiResponder:
    def __init__(self):
        self.model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=key) if (genai and key) else None

    @property
    def available(self) -> bool:
        return self.client is not None

    def reply(self, message: str, history=None):
        if not self.available:
            return None

        contents = []
        for turn in (history or [])[-12:]:
            role = "user" if turn["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=turn["text"])]))
        contents.append(types.Content(role="user", parts=[types.Part(text=message)]))

        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.7,
                    max_output_tokens=400,
                ),
            )
            text = (resp.text or "").strip()
            return text or None
        except Exception:
            log.exception("Gemini request failed; using local fallback")
            return None
