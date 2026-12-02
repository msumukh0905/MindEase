"""
NLP engine for MindEase.

Pipeline per message:
  1. Local crisis check (always runs first; Gemini is never used for crisis replies).
  2. Local intent + sentiment (TF-IDF / lexicon) -> used for coping tips and as fallback.
  3. Gemini generates the conversational reply (if configured); otherwise the
     local template reply is used.
"""

import random
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import (
    INTENTS,
    CRISIS_KEYWORDS,
    NEGATIVE_WORDS,
    POSITIVE_WORDS,
    CRISIS_RESOURCES,
    RESOURCE_KEYWORDS,
)
from .gemini_client import GeminiResponder

# Filler words that shouldn't drive intent matching (kept small on purpose;
# words like "not", "no", "feel" stay because they carry meaning here).
_STOP = {"i", "im", "i'm", "am", "is", "are", "to", "the", "a", "an", "of", "so",
         "my", "me", "it", "that", "this", "and", "or", "just", "we", "can", "have",
         "about", "with", "in", "on", "be"}

TOKEN_RE = re.compile(r"[a-zA-Z']+")


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


class IntentClassifier:
    """TF-IDF + cosine-similarity intent matcher, trained locally at start-up."""

    def __init__(self, intents: dict, confidence_threshold: float = 0.30):
        self.confidence_threshold = confidence_threshold
        self._patterns, self._labels = [], []
        for label, spec in intents.items():
            # Crisis is handled only by the keyword detector, never by fuzzy
            # matching: loose matches like "i just want to talk" must not trigger it.
            if label == "crisis":
                continue
            for pattern in spec["patterns"]:
                self._patterns.append(pattern)
                self._labels.append(label)
        self.vectorizer = TfidfVectorizer(stop_words=list(_STOP), sublinear_tf=True)
        self._matrix = self.vectorizer.fit_transform(self._patterns)

    def predict(self, message: str):
        if not self._patterns:
            return "fallback", 0.0
        sims = cosine_similarity(self.vectorizer.transform([message]), self._matrix)[0]
        best = sims.argmax()
        score = float(sims[best])
        if score < self.confidence_threshold:
            return "fallback", score
        return self._labels[best], score


class SentimentAnalyzer:
    """Lexicon-based sentiment scorer with simple negation handling."""

    NEGATORS = {"not", "no", "never", "don't", "dont", "isn't", "wasn't", "aren't"}

    def analyze(self, message: str):
        tokens = tokenize(message)
        if not tokens:
            return {"label": "neutral", "score": 0.0}
        pos = neg = 0
        for i, t in enumerate(tokens):
            negated = i > 0 and tokens[i - 1] in self.NEGATORS
            if t in NEGATIVE_WORDS:
                pos, neg = (pos + 1, neg) if negated else (pos, neg + 1)
            elif t in POSITIVE_WORDS:
                pos, neg = (pos, neg + 1) if negated else (pos + 1, neg)
        score = (pos - neg) / len(tokens)
        label = "negative" if score < -0.05 else "positive" if score > 0.05 else "neutral"
        return {"label": label, "score": round(score, 3)}


class CrisisDetector:
    """Rule-based safety net that overrides normal routing."""

    def __init__(self, keywords):
        self.keywords = keywords

    def check(self, message: str) -> bool:
        text = message.lower().replace("’", "'")
        return any(kw in text for kw in self.keywords)


class ResponseGenerator:
    def __init__(self, intents: dict):
        self.intents = intents

    def generate(self, intent: str, sentiment: dict):
        spec = self.intents.get(intent, self.intents["fallback"])
        reply = random.choice(spec["responses"])
        tip = random.choice(spec["tips"]) if spec["tips"] else None
        if sentiment["label"] == "negative" and intent in ("fallback", "greeting"):
            reply += " It sounds like things might be tough right now — I'm here to listen."
        return reply, tip


class ChatbotEngine:
    def __init__(self):
        self.classifier = IntentClassifier(INTENTS)
        self.sentiment = SentimentAnalyzer()
        self.crisis = CrisisDetector(CRISIS_KEYWORDS)
        self.responder = ResponseGenerator(INTENTS)
        self.gemini = GeminiResponder()

    @property
    def mode(self) -> str:
        return "gemini" if self.gemini.available else "local"

    def respond(self, message: str, history=None):
        history = history or []

        if self.crisis.check(message):
            return {
                "intent": "crisis",
                "sentiment": {"label": "negative", "score": -1.0},
                "reply": random.choice(INTENTS["crisis"]["responses"]),
                "tip": CRISIS_RESOURCES,
                "is_crisis": True,
                "source": "local",
            }

        lowered = message.lower()
        if any(kw in lowered for kw in RESOURCE_KEYWORDS):
            return {
                "intent": "resources",
                "sentiment": self.sentiment.analyze(message),
                "reply": "Here are free, confidential places you can reach out to. Talking to a real person can help.",
                "tip": CRISIS_RESOURCES,
                "is_crisis": False,
                "is_resources": True,
                "source": "local",
            }

        intent, confidence = self.classifier.predict(message)
        sentiment = self.sentiment.analyze(message)
        local_reply, tip = self.responder.generate(intent, sentiment)

        ai_reply = self.gemini.reply(message, history)
        return {
            "intent": intent,
            "confidence": round(confidence, 3),
            "sentiment": sentiment,
            "reply": ai_reply or local_reply,
            "tip": tip,
            "is_crisis": False,
            "source": "gemini" if ai_reply else "local",
            "gemini_expected": self.gemini.available,
        }
