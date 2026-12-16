# Task 2: Chatbot for FAQs

A college FAQ chatbot that answers only from a FAQ list, using NLP
preprocessing (NLTK) + TF-IDF + cosine similarity — exactly as the
task sheet asks.

## How the task bullets map to the code

- **Collect FAQs** → `faqs.csv` — 37 question/answer pairs about
  college life (admissions, hostel, mess, library, exams, fees,
  scholarships, transport, clubs, placements). 2–3 phrasings of the
  same question are included on purpose: they make matching stronger.
- **Preprocess the text using NLP (NLTK)** → `preprocess()` in
  `chatbot.py`: lowercase → `word_tokenize` → remove punctuation and
  English stop words → lemmatize with `WordNetLemmatizer`
  (fees → fee, timings → timing).
- **Match with cosine similarity** → `TfidfVectorizer` (words +
  two-word phrases) turns every FAQ question into a vector; the
  user's question is vectorised the same way, and
  `cosine_similarity` scores it against every FAQ. Best score wins.
- **Display the best matching answer** → returned as the chatbot
  reply, with the matched FAQ and similarity score shown.
  Below the 0.35 threshold, the bot says it does not know instead
  of guessing a wrong answer.
- **Simple chat UI (optional)** → Flask web chat in `app.py` +
  `templates/index.html`, with suggested-question buttons.
  A terminal chat is also included in `chatbot.py`.

## Tech stack

Python, Flask (backend + chat UI), NLTK (NLP preprocessing),
scikit-learn (TF-IDF + cosine similarity), HTML/CSS/JavaScript
(frontend), Gunicorn + Render (public deployment, optional).

## Run it (Windows, VS Code terminal)

```
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python chatbot.py --test
python app.py
```

Then open http://127.0.0.1:5000 and ask a question.
Terminal-only chat: `python chatbot.py` (type `quit` to exit).

First run downloads small NLTK data files (punkt, stopwords,
wordnet) automatically — internet is needed that one time.

## Test it

- "What are the hostel fees?" → hostel fee answer
- "When does the library close?" → library timings answer
- "How much attendance do I need?" → 75% attendance answer
- "What is the weather today?" → fallback ("I don't have an answer…")

`python chatbot.py --test` runs 16 paraphrased questions the bot has
never seen, plus 4 off-topic fallback checks.

## Note on the example answers

The fees, timings and amounts in `faqs.csv` are placeholders for a
typical college — replace them with your college's real figures
before your demo and report.

## Deploy (optional, same as Task 1)

Push to GitHub, then Render → New Web Service → select the repo →
Free plan, Singapore region, build `pip install -r requirements.txt`,
start `gunicorn app:app`. No API key is needed for this project.
