const chatWindow = document.getElementById("chatWindow");
const chatForm = document.getElementById("chatForm");
const input = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const resetBtn = document.getElementById("resetBtn");

const GREETING = "Hi, I'm MindEase. How are you arriving today?";

function scrollToBottom() {
  chatWindow.scrollTo({ top: chatWindow.scrollHeight, behavior: "smooth" });
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function addUser(text) {
  const msg = el("div", "msg user");
  msg.appendChild(el("p", "", text));
  chatWindow.appendChild(msg);
  scrollToBottom();
}

function addBot(text, tip, isCrisis, isResources, offlineNote) {
  const msg = el("div", "msg bot" + (isCrisis ? " crisis" : ""));
  msg.appendChild(el("p", "", text));
  if (tip) {
    const t = el("div", "tip");
    t.appendChild(el("b", "", isCrisis ? "Get support now" : isResources ? "Helplines" : "Try this"));
    t.appendChild(el("span", "", tip));
    msg.appendChild(t);
  }
  if (offlineNote) msg.appendChild(el("small", "note", "Gemini didn't respond, so this is a built-in reply. Check the server terminal for the reason."));
  chatWindow.appendChild(msg);
  scrollToBottom();
}

function showTyping() {
  const msg = el("div", "msg bot");
  msg.id = "typing";
  const dots = el("span", "dots");
  dots.setAttribute("aria-label", "MindEase is replying");
  dots.append(el("i"), el("i"), el("i"));
  msg.appendChild(dots);
  chatWindow.appendChild(msg);
  scrollToBottom();
}

function hideTyping() {
  const t = document.getElementById("typing");
  if (t) t.remove();
}

function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 140) + "px";
}

async function sendMessage(text) {
  addUser(text);
  input.value = "";
  autosize();
  sendBtn.disabled = true;
  showTyping();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    const data = await res.json();
    hideTyping();
    if (!res.ok || data.error) {
      addBot("That message didn't go through. Please try sending it again.");
      return;
    }
    addBot(data.reply, data.tip, data.is_crisis, data.is_resources, data.gemini_expected && data.source === "local" && !data.is_crisis && !data.is_resources);
  } catch (err) {
    hideTyping();
    addBot("Can't reach the server. Check your connection, then send your message again.");
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (text && !sendBtn.disabled) sendMessage(text);
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});
input.addEventListener("input", autosize);

document.querySelectorAll(".starters button").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (!sendBtn.disabled) sendMessage(btn.dataset.prompt);
  });
});

resetBtn.addEventListener("click", async () => {
  try {
    await fetch("/api/reset", { method: "POST" });
  } catch (err) {
    /* start fresh in the UI even if the server is unreachable */
  }
  chatWindow.innerHTML = "";
  addBot(GREETING);
  input.focus();
});

input.focus();
