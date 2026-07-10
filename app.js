const state = {
  conversations: [],
  activeId: null,
};

const el = {
  conversations: document.getElementById("conversations"),
  messages: document.getElementById("messages"),
  emptyState: document.getElementById("emptyState"),
  composer: document.getElementById("composer"),
  input: document.getElementById("input"),
  sendBtn: document.getElementById("sendBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  chatTitle: document.getElementById("chatTitle"),
  statVocab: document.getElementById("statVocab"),
  statMsgs: document.getElementById("statMsgs"),
  engineStatus: document.getElementById("engineStatus"),
};

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || `Error ${res.status}`);
  }
  return res.json();
}

function fmtTime(iso) {
  try {
    return new Date(iso).toLocaleTimeString("es-ES", { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

// ---------------- Sidebar / conversations ----------------

async function loadConversations() {
  state.conversations = await api("/api/conversations");
  renderConversations();
}

function renderConversations() {
  el.conversations.innerHTML = "";
  for (const conv of state.conversations) {
    const item = document.createElement("div");
    item.className = "conv-item" + (conv.id === state.activeId ? " active" : "");
    item.innerHTML = `<span class="title">${escapeHtml(conv.title || "Conversación")}</span>
      <button class="del-btn" title="Eliminar">✕</button>`;
    item.querySelector(".title").addEventListener("click", () => openConversation(conv.id));
    item.querySelector(".del-btn").addEventListener("click", async (e) => {
      e.stopPropagation();
      await api(`/api/conversations/${conv.id}`, { method: "DELETE" });
      if (state.activeId === conv.id) {
        state.activeId = null;
        showEmptyState();
      }
      await loadConversations();
    });
    el.conversations.appendChild(item);
  }
}

async function openConversation(id) {
  state.activeId = id;
  renderConversations();
  const messages = await api(`/api/conversations/${id}/messages`);
  el.messages.innerHTML = "";
  el.emptyState.style.display = "none";
  for (const m of messages) {
    appendMessage(m.role, m.content, {
      messageId: m.id,
      confidence: m.confidence,
      intentName: m.intent_name,
      source: m.response_source,
    });
  }
  scrollToBottom();
  const conv = state.conversations.find((c) => c.id === id);
  el.chatTitle.textContent = conv ? conv.title : "LUCIA";
}

function showEmptyState() {
  el.messages.innerHTML = "";
  el.messages.appendChild(el.emptyState);
  el.emptyState.style.display = "block";
  el.chatTitle.textContent = "LUCIA";
}

el.newChatBtn.addEventListener("click", () => {
  state.activeId = null;
  showEmptyState();
  renderConversations();
  el.input.focus();
});

// ---------------- Messages ----------------

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

function appendMessage(role, text, meta = {}) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  row.appendChild(bubble);

  el.messages.appendChild(row);

  if (role === "assistant") {
    const metaRow = document.createElement("div");
    metaRow.className = "msg-meta";
    metaRow.style.padding = "0 24px";

    let tagHtml = "";
    if (meta.source === "llm") {
      tagHtml += `<span class="intent-tag source-llm">✦ texto libre</span>`;
    } else if (meta.source === "template") {
      tagHtml += `<span class="intent-tag source-template">▤ plantilla</span>`;
    }
    if (meta.intentName) {
      tagHtml += `<span class="intent-tag">${escapeHtml(meta.intentName)} · ${(meta.confidence ?? 0).toFixed(2)}</span>`;
    }

    metaRow.innerHTML = `${tagHtml}
      <div class="feedback-btns">
        <button data-rating="1" title="Buena respuesta">👍</button>
        <button data-rating="-1" title="Mala respuesta">👎</button>
      </div>`;

    const upBtn = metaRow.querySelector('[data-rating="1"]');
    const downBtn = metaRow.querySelector('[data-rating="-1"]');
    if (meta.messageId) {
      upBtn.addEventListener("click", () => sendFeedback(meta.messageId, 1, upBtn, downBtn));
      downBtn.addEventListener("click", () => sendFeedback(meta.messageId, -1, upBtn, downBtn));
    }
    el.messages.appendChild(metaRow);
  }

  return row;
}

async function sendFeedback(messageId, rating, upBtn, downBtn) {
  upBtn.classList.remove("active-up");
  downBtn.classList.remove("active-down");
  if (rating === 1) upBtn.classList.add("active-up");
  else downBtn.classList.add("active-down");
  try {
    await api("/api/feedback", {
      method: "POST",
      body: JSON.stringify({ message_id: messageId, rating }),
    });
  } catch (e) {
    console.error(e);
  }
}

function appendTyping() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.id = "typingRow";
  row.innerHTML = `<div class="bubble"><div class="typing"><span></span><span></span><span></span></div></div>`;
  el.messages.appendChild(row);
  scrollToBottom();
}

function removeTyping() {
  const row = document.getElementById("typingRow");
  if (row) row.remove();
}

function scrollToBottom() {
  el.messages.scrollTop = el.messages.scrollHeight;
}

// ---------------- Composer ----------------

el.input.addEventListener("input", () => {
  el.input.style.height = "auto";
  el.input.style.height = Math.min(el.input.scrollHeight, 160) + "px";
});

el.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    el.composer.requestSubmit();
  }
});

el.composer.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = el.input.value.trim();
  if (!text) return;

  el.emptyState.style.display = "none";
  el.input.value = "";
  el.input.style.height = "auto";
  el.sendBtn.disabled = true;

  appendMessage("user", text);
  scrollToBottom();
  appendTyping();

  try {
    const res = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({ conversation_id: state.activeId, message: text }),
    });
    removeTyping();
    appendMessage("assistant", res.reply, {
      messageId: res.message_id,
      intentName: res.intent_name,
      confidence: res.confidence,
      source: res.source,
    });
    scrollToBottom();

    if (state.activeId !== res.conversation_id) {
      state.activeId = res.conversation_id;
      await loadConversations();
    } else {
      await loadConversations();
    }
    loadStats();
  } catch (err) {
    removeTyping();
    appendMessage("assistant", "Hubo un error local procesando el mensaje: " + err.message, {});
  } finally {
    el.sendBtn.disabled = false;
    el.input.focus();
  }
});

// ---------------- Stats ----------------

async function loadStats() {
  try {
    const s = await api("/api/stats");
    const vocabTotal = Object.values(s.vocabulary).reduce((a, b) => a + b, 0);
    el.statVocab.textContent = `Vocabulario: ${vocabTotal.toLocaleString("es-ES")} (es+en+fr)`;
    el.statMsgs.textContent = `Mensajes: ${s.messages} · Feedback: ${s.feedback}`;
  } catch (e) {
    console.error(e);
  }
}

// ---------------- Engine status ----------------

async function loadEngineStatus() {
  try {
    const s = await api("/api/engine-status");
    if (s.llm_available) {
      el.engineStatus.textContent = `Motor: texto libre (${s.model})`;
      el.engineStatus.style.color = "var(--accent)";
    } else {
      el.engineStatus.textContent = "Motor: plantillas (sin Ollama)";
      el.engineStatus.style.color = "var(--text-muted)";
    }
  } catch (e) {
    el.engineStatus.textContent = "Motor: plantillas";
  }
}

// ---------------- Init ----------------

(async function init() {
  await loadConversations();
  await loadStats();
  await loadEngineStatus();
  showEmptyState();
})();
