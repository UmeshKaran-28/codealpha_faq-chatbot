"""
Task 2: Chatbot for FAQs
========================
Answers questions from a FAQ list (faqs.csv) using NLP preprocessing
(NLTK) + TF-IDF + cosine similarity -- exactly as the task sheet asks.

Pipeline (matches the task bullets):
  1. Collect FAQs            -> faqs.csv (question, answer), 37 Q&As
                                about college life
  2. Preprocess with NLP     -> NLTK: lowercase, word_tokenize,
                                remove punctuation + English stop
                                words, lemmatize (WordNet)
  3. Match user question     -> TfidfVectorizer + cosine similarity
                                against every FAQ question
  4. Display best answer     -> highest score wins; below the
                                threshold (0.35) the bot says it
                                does not know instead of guessing
  5. Simple chat UI          -> run app.py (Flask) or chat here in
                                the terminal

Run the terminal chat:
    python chatbot.py
Run the built-in test (16 paraphrased questions + fallback checks):
    python chatbot.py --test
"""

import csv
import re
import string
import sys

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SIMILARITY_THRESHOLD = 0.35

FALLBACK = (
    "I don't have an answer for that. Please try rephrasing your "
    "question, or contact the admin office for help."
)

# --- NLTK data: download once, quietly, only if missing ----------
for _pkg, _path in [
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("punkt", "tokenizers/punkt"),
    ("stopwords", "corpora/stopwords"),
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
]:
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    # NLTK data could not be downloaded (e.g. no internet on first
    # run). Use scikit-learn's built-in English stop-word list so
    # the bot still runs; on a normal network the NLTK list above
    # is used.
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    STOP_WORDS = set(ENGLISH_STOP_WORDS)
LEMMATIZER = WordNetLemmatizer()


def preprocess(text):
    """NLP preprocessing with NLTK, as the task sheet asks.

    1. Lowercase          "Hostel Fees?" -> "hostel fees?"
    2. Tokenize           -> ["hostel", "fees", "?"]
    3. Clean              drop punctuation and stop words
                          (what, is, the, how, ...)
    4. Lemmatize          fees -> fee, timings -> timing,
                          charges -> charge

    Returns the cleaned tokens joined as one string, because
    TfidfVectorizer expects text in / text out. If NLTK data is
    unavailable for any reason, fall back to a plain regex clean
    so the bot still runs instead of crashing.
    """
    try:
        tokens = word_tokenize(text.lower())
        cleaned = [
            LEMMATIZER.lemmatize(tok)
            for tok in tokens
            if tok not in string.punctuation and tok not in STOP_WORDS
        ]
        return " ".join(cleaned)
    except Exception:
        text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        return " ".join(t for t in text.split() if t not in STOP_WORDS)


class FAQChatbot:
    def __init__(self, csv_path="faqs.csv"):
        self.questions = []
        self.answers = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.questions.append(row["question"])
                self.answers.append(row["answer"])
        if not self.questions:
            raise ValueError("faqs.csv is empty -- add question,answer rows first")

        # TF-IDF over the FAQ questions. preprocessor=preprocess runs
        # the NLTK cleaning on every FAQ question and on the user's
        # question, so both sides are compared in the same form.
        # ngram_range=(1, 2) also matches two-word phrases like
        # "hostel fee" / "library timing".
        self.vectorizer = TfidfVectorizer(
            preprocessor=preprocess, ngram_range=(1, 2),
            stop_words="english",  # safety net if NLTK data is missing
        )
        self.faq_vectors = self.vectorizer.fit_transform(self.questions)

    def get_answer(self, user_question):
        """Return (answer, similarity_score, matched_faq_question)."""
        if not user_question or not user_question.strip():
            return "Please type a question first.", 0.0, ""
        query_vector = self.vectorizer.transform([user_question])
        scores = cosine_similarity(query_vector, self.faq_vectors)[0]
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])
        if best_score < SIMILARITY_THRESHOLD:
            return FALLBACK, best_score, ""
        return self.answers[best_idx], best_score, self.questions[best_idx]


TEST_CASES = [
    ("What are the hostel charges?", "hostel"),
    ("How much do I pay for hostel and food?", "hostel"),
    ("What time does the hostel gate close?", "hostel"),
    ("When does the library close?", "library"),
    ("Can I borrow books and for how long?", "library"),
    ("What marks do I need to join this college?", "admission"),
    ("How to apply for a scholarship?", "scholarship"),
    ("What is the minimum attendance percentage?", "attendance"),
    ("Where do I get a bonafide certificate?", "bonafide"),
    ("What time does college begin?", "college"),
    ("How can I pay the tuition fees?", "fees"),
    ("Is there a bus facility?", "transport"),
    ("What is the mess food like?", "mess"),
    ("When are the semester examinations?", "exam"),
    ("How do I join a club?", "club"),
    ("Where is the placement office?", "placement"),
]

FALLBACK_CASES = [
    "What is the weather today?",
    "How do I cook pasta?",
    "Who won the cricket match yesterday?",
    "Tell me a joke",
]


def run_tests(bot):
    print(f"Loaded {len(bot.questions)} FAQ entries.\n")
    print("NLTK preprocessing demo:")
    demo = "What are the Hostel Fees and Library Timings?"
    print(f"  {demo!r} -> {preprocess(demo)!r}\n")
    correct = 0
    for query, keyword in TEST_CASES:
        answer, score, matched = bot.get_answer(query)
        ok = keyword.lower() in answer.lower() or keyword.lower() in matched.lower()
        correct += ok
        print(f"{'PASS' if ok else 'FAIL'}  [{score:.2f}] {query!r}")
        print(f"        -> matched: {matched!r}")
        if not ok:
            print(f"        -> answered: {answer[:100]}")
    fallback_ok = 0
    print()
    for query in FALLBACK_CASES:
        answer, score, _ = bot.get_answer(query)
        ok = answer == FALLBACK
        fallback_ok += ok
        print(f"{'PASS' if ok else 'FAIL'}  [{score:.2f}] fallback check {query!r}")
    print()
    print(f"Paraphrase matching: {correct}/{len(TEST_CASES)} correct")
    print(f"Fallback on unknown questions: {fallback_ok}/{len(FALLBACK_CASES)} correct")
    return correct == len(TEST_CASES) and fallback_ok == len(FALLBACK_CASES)


def chat_loop(bot):
    print("FAQ Chatbot -- type 'quit' to exit.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Bye!")
            break
        if user_input.lower() in ("quit", "exit", "bye"):
            print("Bot: Bye!")
            break
        answer, score, matched = bot.get_answer(user_input)
        print(f"Bot: {answer}")
        if matched:
            print(f"     (matched '{matched}' -- similarity {score:.2f})")


if __name__ == "__main__":
    bot = FAQChatbot("faqs.csv")
    if "--test" in sys.argv:
        ok = run_tests(bot)
        sys.exit(0 if ok else 1)
    chat_loop(bot)
