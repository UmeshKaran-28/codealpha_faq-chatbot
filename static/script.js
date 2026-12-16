const chatBox = document.getElementById("chatBox");
const input = document.getElementById("question");
const sendBtn = document.getElementById("sendBtn");
const status = document.getElementById("status");

function addMessage(text, who, meta) {
  const div = document.createElement("div");
  div.className = "msg " + who;
  div.textContent = text;
  if (meta) {
    const span = document.createElement("span");
    span.className = "meta";
    span.textContent = meta;
    div.appendChild(span);
  }
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
  return div;
}

async function ask(question) {
  const q = (question || "").trim();
  if (!q) { status.textContent = "Please type a question first."; return; }
  addMessage(q, "user");
  input.value = "";
  sendBtn.disabled = true;
  status.textContent = "Thinking...";
  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q })
    });
    const data = await response.json();
    if (!response.ok || !data.success) throw new Error(data.error || "Something went wrong.");
    const meta = data.matched
      ? "Matched: \u201C" + data.matched + "\u201D \u00B7 similarity " + data.score.toFixed(2)
      : "No FAQ matched well enough (best similarity " + data.score.toFixed(2) + ")";
    addMessage(data.answer, "bot", meta);
    status.textContent = "";
  } catch (error) {
    addMessage("Sorry, something went wrong. Please try again.", "bot");
    status.textContent = error.message;
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

sendBtn.addEventListener("click", () => ask(input.value));
input.addEventListener("keydown", (e) => { if (e.key === "Enter") ask(input.value); });
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => ask(chip.textContent));
});
