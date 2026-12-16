"""Task 2: Chatbot for FAQs -- Flask chat UI.

Run:  python app.py
Then open http://127.0.0.1:5000

Routes:
  GET  /       chat page
  POST /chat   {"question": "..."} -> {"answer", "score", "matched"}
  GET  /health {"status": "ok"} for Render
"""
import os

from flask import Flask, jsonify, render_template, request

from chatbot import FAQChatbot, SIMILARITY_THRESHOLD

app = Flask(__name__)
bot = FAQChatbot(os.path.join(os.path.dirname(__file__), "faqs.csv"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "faqs": len(bot.questions)})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question:
        return jsonify({"success": False, "error": "Please type a question first."}), 400
    answer, score, matched = bot.get_answer(question)
    return jsonify({
        "success": True,
        "answer": answer,
        "score": round(score, 2),
        "matched": matched,
        "threshold": SIMILARITY_THRESHOLD,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
