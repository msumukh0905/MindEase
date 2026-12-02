"""
Training data for the local NLP engine.

No external downloads or API calls are used anywhere in this project.
Intent matching is done with a TF-IDF vector space model (scikit-learn)
trained on the patterns below, entirely at process start-up, in memory.
"""

# Each intent has:
#   - patterns: example phrases used to TRAIN the local TF-IDF model
#   - responses: empathetic reply templates (one is chosen at random)
#   - tips: optional coping-strategy suggestions appended to the reply
INTENTS = {
    "greeting": {
        "patterns": [
            "hi", "hello", "hey", "hey there", "good morning", "good evening",
            "is anyone there", "hello chatbot", "hi there", "yo",
            "i just want to talk", "can we talk", "i need someone to talk to",
            "i want to talk",
        ],
        "responses": [
            "Hi, I'm glad you're here. How are you feeling today?",
            "Hello! This is a safe space to talk. What's on your mind?",
            "Hey there. I'm listening — how has your day been so far?",
        ],
        "tips": [],
    },
    "stress": {
        "patterns": [
            "i am so stressed", "i'm stressed out", "too much pressure",
            "i can't handle the stress", "everything is overwhelming",
            "i have so much work and no time", "i'm burned out",
            "deadlines are stressing me out", "i feel overloaded",
            "i'm under a lot of pressure", "i'm stressed about exams",
            "i feel stressed", "so much to do",
        ],
        "responses": [
            "That sounds like a lot to carry. Stress like this is your mind telling you it needs a pause.",
            "I hear you — feeling overwhelmed is exhausting. Let's take it one step at a time.",
            "It makes sense you'd feel stressed with that much on your plate.",
        ],
        "tips": [
            "Try breaking your work into small 25-minute focused blocks with short breaks (the Pomodoro technique).",
            "A few slow, deep breaths (4 seconds in, 6 seconds out) can lower stress hormones within minutes.",
            "Write down just the top 3 things that truly need doing today — the rest can wait.",
        ],
    },
    "anxiety": {
        "patterns": [
            "i feel anxious", "i'm so nervous", "my heart is racing",
            "i can't stop worrying", "i have anxiety about exams",
            "i feel panicky", "i'm scared about my future",
            "i keep overthinking everything", "anxiety is taking over",
        ],
        "responses": [
            "Anxiety can feel really consuming. You're not alone in this, and it's okay to feel this way.",
            "That racing, worried feeling is hard to sit with. Thank you for sharing it with me.",
            "It sounds like your mind is running ahead of you right now. Let's slow things down together.",
        ],
        "tips": [
            "Try the 5-4-3-2-1 grounding exercise: name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste.",
            "Box breathing (inhale 4s, hold 4s, exhale 4s, hold 4s) can help calm your nervous system.",
            "Naming the worry out loud or writing it down often makes it feel smaller and more manageable.",
        ],
    },
    "academic_pressure": {
        "patterns": [
            "i'm failing my exams", "i can't keep up with my studies",
            "my grades are dropping", "i'm scared of disappointing my parents",
            "academic pressure is too much", "i failed a test",
            "i'm behind on my assignments", "i feel dumb compared to others",
            "my exams are coming and i'm scared i'll fail", "i'm worried about my exams",
        ],
        "responses": [
            "Academic pressure can feel like it defines your whole worth, but it doesn't. You are more than your grades.",
            "That's a heavy weight to carry, especially with expectations from others. I'm sorry you're going through this.",
            "It's tough when studies feel like they're piling up. Let's think about one small, doable next step.",
        ],
        "tips": [
            "Consider talking to a professor or academic advisor about extensions or extra support — most are more understanding than we expect.",
            "Compare yourself only to your own progress, not to classmates — everyone's pace is different.",
            "A short walk or 10-minute break before restarting study can actually improve focus and recall.",
        ],
    },
    "loneliness": {
        "patterns": [
            "i feel so lonely", "i have no friends", "nobody understands me",
            "i feel isolated", "i'm always alone", "i don't fit in",
            "i feel disconnected from everyone",
        ],
        "responses": [
            "Loneliness is a painful feeling, and I'm really glad you told me instead of holding it in.",
            "Feeling disconnected from others can hurt deeply. You reaching out here matters.",
            "I'm sorry you're feeling this way. You deserve connection and support.",
        ],
        "tips": [
            "Joining a club, study group, or campus event — even for 20 minutes — can open small, low-pressure connections.",
            "Reaching out to just one person with a simple 'hey, how are you?' can be a small first step.",
            "Consider your campus counseling center — talking to a counselor is a great way to feel less alone.",
        ],
    },
    "sadness": {
        "patterns": [
            "i feel so sad", "i feel down", "i'm not happy anymore",
            "i feel empty", "i feel hopeless sometimes", "i've been crying a lot",
            "i don't enjoy things anymore", "i feel low",
        ],
        "responses": [
            "I'm sorry you're feeling this way. Your feelings are valid, and it's okay to not be okay sometimes.",
            "That sounds really heavy to carry. Thank you for trusting me with it.",
            "Feeling this low is hard. You don't have to go through it alone.",
        ],
        "tips": [
            "Try to keep up small routines — a short walk, sunlight, or a meal at a regular time can help stabilize mood.",
            "If this feeling persists for more than two weeks, please consider speaking with a counselor — that's a sign it's time for extra support.",
        ],
    },
    "crisis": {
        # Keyword-based override — handled separately in nlp_engine.CrisisDetector,
        # patterns here are only used for the classifier's own matching pass.
        "patterns": [
            "i want to end my life", "i want to die", "i don't want to live anymore",
            "i'm thinking about suicide", "i want to hurt myself",
            "life isn't worth living", "i want to kill myself",
        ],
        "responses": [
            "I'm really concerned about you, and I'm glad you told me. You don't have to face this alone.",
        ],
        "tips": [],
    },
    "gratitude": {
        "patterns": [
            "thank you", "thanks a lot", "that helped", "i appreciate it",
            "thanks for listening", "this helped me feel better",
        ],
        "responses": [
            "I'm really glad that helped. I'm here whenever you need to talk.",
            "You're very welcome — checking in on yourself like this takes courage.",
            "Anytime. Taking care of your mental health matters, and I'm proud of you for reaching out.",
        ],
        "tips": [],
    },
    "goodbye": {
        "patterns": [
            "bye", "goodbye", "see you later", "i have to go", "talk later",
            "i'm leaving now",
        ],
        "responses": [
            "Take care of yourself. I'm here anytime you need to talk again.",
            "Goodbye for now — remember, reaching out is always okay.",
            "See you soon. Be gentle with yourself today.",
        ],
        "tips": [],
    },
    "fallback": {
        "patterns": [],
        "responses": [
            "I hear you. Can you tell me a bit more about how you're feeling?",
            "Thank you for sharing that. What's been on your mind lately?",
            "I want to understand better — could you tell me more?",
        ],
        "tips": [],
    },
}

# Words that immediately flag a message as a potential crisis, regardless of
# the intent classifier's confidence. Kept intentionally short and specific
# to minimize false negatives on urgent messages.
CRISIS_KEYWORDS = [
    "kill myself", "end my life", "suicide", "suicidal", "want to die",
    "don't want to live", "hurt myself", "self harm", "self-harm",
    "no reason to live", "better off dead", "ending it all",
    "end it all", "take my own life", "don't want to be here anymore",
    "wish i wasn't alive", "wish i was dead", "can't go on",
    "kill me", "not worth living", "life isn't worth living",
]

# Small hand-built sentiment lexicon (kept local and dependency-free).
NEGATIVE_WORDS = {
    "sad", "stressed", "anxious", "worried", "scared", "afraid", "tired",
    "exhausted", "hopeless", "lonely", "alone", "overwhelmed", "panic",
    "panicky", "depressed", "empty", "hurt", "cry", "crying", "fail",
    "failing", "failed", "pressure", "worthless", "hate", "angry", "numb",
    "can't", "cant", "isolated", "disconnected", "burned", "low",
}
POSITIVE_WORDS = {
    "good", "great", "happy", "better", "fine", "okay", "ok", "calm",
    "relieved", "thanks", "thank", "grateful", "appreciate", "hopeful",
    "excited", "proud", "confident", "relaxed", "well", "improving",
}

CRISIS_RESOURCES = (
    "You matter, and support is available right now:\n"
    "- Tele-MANAS (India, free, 24/7): 14416 or 1800-89-14416\n"
    "- KIRAN (India, free, 24/7): 1800-599-0019\n"
    "- AASRA (24/7): 9820466726\n"
    "- iCall (Mon-Sat, 10am-8pm): 9152987821\n"
    "- In immediate danger, call 112 or go to the nearest hospital.\n"
    "Please also reach out to a trusted friend, family member, or your campus "
    "counselor so you don't have to go through this alone."
)

# Messages asking for help lines / support get the resource list directly.
RESOURCE_KEYWORDS = [
    "helpline", "help line", "hotline", "support resources", "resources",
    "who can i call", "who can i talk to", "counselor", "counsellor",
    "therapist", "professional help", "support number", "emergency number",
]
