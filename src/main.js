import "./style.css";
import DOMPurify from "dompurify";
import mammoth from "mammoth";
import { renderMarkdown, revealAnswerWords } from "./markdown.js";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "");
const MAX_FILE_BYTES = 25 * 1024 * 1024;
const ACCEPTED_TYPES = new Set(["pdf", "docx", "png", "jpg", "jpeg"]);
const suggestions = [
  { icon: "◷", label: "When is the exam?", question: "When is the test?" },
  { icon: "▦", label: "How is grading calculated?", question: "How is the course graded?" },
  { icon: "◇", label: "What should I know first?", question: "What subject should I study before this one?" },
  { icon: "✧", label: "Is the workload manageable?", question: "Is the assignment workload too heavy?" },
];

const icons = {
  brand: '<path d="M12 3.2 14 9l5.8 2-5.8 2-2 5.8L10 13l-5.8-2L10 9l2-5.8Z"/><path d="m19 14 1.1 3 2.9 1-2.9 1-1.1 3-1-3-3-1 3-1 1-3Z"/>',
  upload: '<path d="M12 16V4m0 0L7 9m5-5 5 5"/><path d="M20 16.5v2A1.5 1.5 0 0 1 18.5 20h-13A1.5 1.5 0 0 1 4 18.5v-2"/>',
  file: '<path d="M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10z"/><path d="M13 3v7h7M8 14h8M8 17h5"/>',
  send: '<path d="m22 2-7 20-4-9-9-4Z"/><path d="M22 2 11 13"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/>',
  moon: '<path d="M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13Z"/>',
  close: '<path d="m18 6-12 12M6 6l12 12"/>',
  plus: '<path d="M12 5v14m-7-7h14"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  alert: '<path d="M12 9v4m0 4h.01"/><path d="M10.3 3.9 1.8 18.5A1.7 1.7 0 0 0 3.3 21h17.4a1.7 1.7 0 0 0 1.5-2.5L13.7 3.9a2 2 0 0 0-3.4 0Z"/>',
  sparkle: '<path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z"/>',
  arrow: '<path d="M7 17 17 7M7 7h10v10"/>',
};

const icon = (name, size = 18) =>
  `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name] || ""}</svg>`;

const escapeHtml = (value) =>
  String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);

const state = {
  file: null,
  documentId: null,
  ready: false,
  loading: false,
  sending: false,
  messages: [],
  error: "",
  loadToken: 0,
  darkTheme: localStorage.getItem("coursewise-theme") === "dark",
  messageId: 0,
};
let followLatestMessage = true;
let scrollFrame = 0;
let filePreviewUrl = "";
let filePreviewId = 0;

function render() {
  const previousThread = document.querySelector("#chat-thread");
  const previousScrollTop = previousThread?.scrollTop ?? 0;
  document.body.classList.toggle("dark-theme", state.darkTheme);
  document.querySelector("#app").innerHTML = `
    <div class="app-shell">
      <header class="topbar">
        <a class="brand" href="#" aria-label="Coursewise home" data-action="home">
          <span class="brand-mark">${icon("brand", 20)}</span>
          <span>coursewise</span><span class="brand-divider"></span><span class="brand-caption">Syllabus assistant</span>
        </a>
        <div class="topbar-actions">
          ${state.file ? `<button class="header-button" data-action="new-chat">New chat</button><button class="header-button change-document" data-action="attach">${icon("plus", 15)} Change syllabus</button>` : ""}
          <button class="theme-button" data-action="theme" aria-label="Switch to ${state.darkTheme ? "light" : "dark"} theme">${icon(state.darkTheme ? "sun" : "moon", 17)}</button>
        </div>
      </header>
      <main class="chat-layout">
        <div class="conversation" id="chat-thread">
          ${state.messages.length ? state.messages.map(renderMessage).join("") : renderWelcome()}
        </div>
        ${state.error ? `<div class="inline-error" role="alert">${icon("alert", 16)}<span>${escapeHtml(state.error)}</span>${state.file ? `<button data-action="retry">Retry</button>` : ""}</div>` : ""}
        <form class="composer ${state.sending || state.loading ? "is-busy" : ""}" id="chat-form">
          ${state.file ? renderAttachment() : ""}
          <div class="composer-row">
            <button type="button" class="attach-button" data-action="attach" aria-label="Attach syllabus" title="Attach a syllabus">${icon("plus", 20)}</button>
            <textarea id="question-input" rows="1" placeholder="${state.file ? (state.ready ? "Ask anything about your syllabus…" : "Preparing your syllabus…") : "Ask a question, or attach a syllabus to get started"}" ${!state.ready || state.sending ? "disabled" : ""}></textarea>
            <button type="submit" class="send-button" aria-label="Send message" ${!state.ready || state.sending ? "disabled" : ""}>${icon("send", 17)}</button>
          </div>
          <div class="composer-footer"><span>${state.file ? (state.ready ? "Grounded in your uploaded syllabus" : "Your document stays attached while it is processed") : "PDF, DOCX, PNG, JPG · Up to 25 MB"}</span><span>Coursewise can make mistakes. Check important details.</span></div>
        </form>
        <p class="mobile-footnote">Coursewise can make mistakes. Check important details.</p>
      </main>
      <input id="file-input" class="visually-hidden" type="file" accept=".pdf,.docx,.png,.jpg,.jpeg,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,image/png,image/jpeg" />
      <div class="drop-overlay" id="drop-overlay" aria-hidden="true">${icon("upload", 24)}<span>Drop your syllabus to attach it</span></div>
    </div>
  `;
  bindEvents();
  const thread = document.querySelector("#chat-thread");
  if (thread && !followLatestMessage) {
    thread.scrollTop = previousScrollTop;
  } else {
    scrollToLatest();
  }
}

function renderWelcome() {
  return `
    <section class="welcome">
      <div class="orb-wrap" aria-hidden="true"><div class="orb"><span></span></div><i class="orb-spark orb-spark-a"></i><i class="orb-spark orb-spark-b"></i></div>
      <p class="eyebrow">YOUR COURSE, MADE CLEAR</p>
      <h1>What would you like to <span>understand?</span></h1>
      <p class="welcome-copy">Bring your syllabus. Ask about exams, grading, prerequisites, workload, or anything else on your mind.</p>
      ${state.file ? `<div class="welcome-status ${state.ready ? "is-ready" : ""}"><span class="status-pulse"></span><span>${state.loading ? "Reading your syllabus…" : state.ready ? "Your syllabus is ready. Ask away." : "Preparing your syllabus…"}</span></div>` : ""}
      ${state.error ? `<p class="welcome-error">${escapeHtml(state.error)}</p>` : ""}
      ${state.ready ? `<div class="suggestion-grid">${suggestions.map((item) => `<button class="suggestion" data-action="suggestion" data-question="${escapeHtml(item.question)}"><span class="suggestion-icon">${item.icon}</span><span>${item.label}</span>${icon("arrow", 14)}</button>`).join("")}</div>` : ""}
    </section>
  `;
}

function renderAttachment() {
  const extension = state.file.name.split(".").pop().toUpperCase();
  const statusText = state.loading ? "Reading and indexing…" : state.ready ? "Ready to chat" : "Waiting";
  return `
    <div class="attachment-chip">
      <button type="button" class="attachment-preview" data-action="open-file-preview" aria-label="Preview ${escapeHtml(state.file.name)}" title="Preview file">
        <span class="attachment-icon">${icon("file", 18)}</span>
        <span class="attachment-details"><strong title="${escapeHtml(state.file.name)}">${escapeHtml(state.file.name)}</strong><small>${extension} <i></i> ${statusText}</small></span>
        ${state.loading ? '<span class="spinner" aria-label="Processing"></span>' : state.ready ? `<span class="attachment-check">${icon("check", 15)}</span>` : ""}
      </button>
      <button type="button" class="remove-attachment" data-action="remove-document" aria-label="Remove syllabus" title="Remove syllabus">${icon("close", 16)}</button>
    </div>
  `;
}

function renderMessage(message) {
  if (message.role === "user") {
    return `<article class="user-message"><div class="user-bubble">${escapeHtml(message.content)}</div></article>`;
  }
  if (message.role === "pending") {
    return `<article class="assistant-message pending-message"><div class="assistant-mark">${icon("brand", 17)}</div><div class="assistant-body"><div class="assistant-label">Coursewise</div><div class="thinking"><i></i><i></i><i></i></div></div></article>`;
  }
  const sources = Array.isArray(message.sources) ? message.sources : [];
  return `
    <article class="assistant-message">
      <div class="assistant-mark">${icon("brand", 17)}</div>
      <div class="assistant-body">
        <div class="assistant-label">Coursewise <span>·</span> Answer</div>
        <div class="answer-text" id="answer-${message.id}">${renderMarkdown(message.content)}</div>
        ${sources.length ? `<section class="sources"><h2>FROM YOUR SYLLABUS <span>${sources.length} ${sources.length === 1 ? "source" : "sources"}</span></h2><div class="source-list">${sources.slice(0, 8).map(renderSource).join("")}</div></section>` : ""}
      </div>
    </article>
  `;
}

function renderSource(source, index) {
  const excerpt = String(source.text || "").trim();
  const sourceNumber = index + 1;
  return `
    <button type="button" class="source-card" data-action="open-source" data-source-index="${index}" aria-label="View full source ${sourceNumber}: ${escapeHtml(source.source || "Syllabus")}">
      <span class="source-marker" aria-label="Source ${sourceNumber}">[${sourceNumber}]</span>
      <div class="source-content">
        <div class="source-heading"><strong title="${escapeHtml(source.source || "Syllabus")}">${escapeHtml(source.source || "Syllabus")}</strong><span>${Number(source.page) ? `Page ${Number(source.page)}` : "Syllabus passage"}</span></div>
        <p>${escapeHtml(excerpt)}</p>
      </div>
      <span class="source-score" title="Retrieval similarity">${(Number(source.score) || 0).toFixed(2)}</span>
    </button>
  `;
}

function bindEvents() {
  const thread = document.querySelector("#chat-thread");
  thread?.addEventListener("scroll", () => {
    const distanceFromBottom =
      thread.scrollHeight - thread.scrollTop - thread.clientHeight;
    followLatestMessage = distanceFromBottom < 120;
    thread.classList.toggle("auto-follow", followLatestMessage);
  }, { passive: true });

  document.querySelectorAll('[data-action="attach"]').forEach((button) => {
    button.addEventListener("click", openFilePicker);
  });
  document.querySelectorAll('[data-action="theme"]').forEach((button) => {
    button.addEventListener("click", toggleTheme);
  });
  document.querySelectorAll('[data-action="new-chat"]').forEach((button) => {
    button.addEventListener("click", () => {
      state.messages = [];
      state.error = "";
      followLatestMessage = true;
      render();
    });
  });
  document.querySelectorAll('[data-action="remove-document"]').forEach((button) => {
    button.addEventListener("click", removeDocument);
  });
  document.querySelectorAll('[data-action="open-file-preview"]').forEach((button) => {
    button.addEventListener("click", openFilePreview);
  });
  document.querySelectorAll('[data-action="suggestion"]').forEach((button) => {
    button.addEventListener("click", () => sendQuestion(button.dataset.question));
  });
  document.querySelectorAll('[data-action="retry"]').forEach((button) => {
    button.addEventListener("click", () => state.file && startIndexing(state.file));
  });
  document.querySelectorAll('[data-action="open-source"]').forEach((button) => {
    button.addEventListener("click", () => {
      const sourcesSection = button.closest(".sources");
      const messageId = Number(sourcesSection?.closest(".assistant-message")?.querySelector(".answer-text")?.id?.replace("answer-", ""));
      const message = state.messages.find((item) => item.id === messageId);
      const source = message?.sources?.[Number(button.dataset.sourceIndex)];
      if (source) openSourceModal(source);
    });
  });
  document.querySelectorAll('[data-action="home"]').forEach((button) => {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      if (state.file) removeDocument();
      else {
        state.messages = [];
        followLatestMessage = true;
        render();
      }
    });
  });

  const input = document.querySelector("#file-input");
  input.addEventListener("change", () => {
    if (input.files[0]) selectFile(input.files[0]);
    input.value = "";
  });

  const form = document.querySelector("#chat-form");
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const textarea = document.querySelector("#question-input");
    const question = textarea.value;
    textarea.value = "";
    textarea.style.height = "auto";
    sendQuestion(question);
  });

  const textarea = document.querySelector("#question-input");
  textarea.addEventListener("input", () => {
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 140)}px`;
  });
  textarea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  const shell = document.querySelector(".app-shell");
  const overlay = document.querySelector("#drop-overlay");
  shell.addEventListener("dragenter", (event) => {
    if (!Array.from(event.dataTransfer?.types || []).includes("Files")) return;
    event.preventDefault();
    overlay.classList.add("is-visible");
  });
  shell.addEventListener("dragover", (event) => event.preventDefault());
  shell.addEventListener("dragleave", (event) => {
    if (!shell.contains(event.relatedTarget)) overlay.classList.remove("is-visible");
  });
  shell.addEventListener("drop", (event) => {
    event.preventDefault();
    overlay.classList.remove("is-visible");
    if (event.dataTransfer.files[0]) selectFile(event.dataTransfer.files[0]);
  });
}

function toggleTheme() {
  state.darkTheme = !state.darkTheme;
  localStorage.setItem("coursewise-theme", state.darkTheme ? "dark" : "light");
  render();
}

function openFilePicker() {
  document.querySelector("#file-input").click();
}

function selectFile(file) {
  const extension = file.name.split(".").pop().toLowerCase();
  if (!ACCEPTED_TYPES.has(extension)) {
    showToast("Choose a PDF, DOCX, PNG, JPG, or JPEG file.");
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    showToast("This file is larger than 25 MB.");
    return;
  }
  closeFilePreview();
  state.loadToken += 1;
  state.file = file;
  state.documentId = null;
  state.ready = false;
  state.loading = true;
  state.sending = false;
  state.messages = [];
  state.error = "";
  followLatestMessage = true;
  render();
  startIndexing(file);
}

async function startIndexing(file) {
  if (!file) return;
  const loadToken = state.loadToken;
  state.loading = true;
  state.ready = false;
  state.error = "";
  render();
  try {
    const formData = new FormData();
    formData.append("file", file);
    const result = await request("/documents", { method: "POST", body: formData });
    if (loadToken !== state.loadToken) return;
    const documentId = result.documentId || result.document_id || result.id;
    if (!documentId) throw new Error("The server did not return a document ID.");
    state.documentId = String(documentId);
    if (result.status === "ready") {
      setReady(loadToken);
      return;
    }
    await pollStatus(documentId, loadToken);
  } catch (error) {
    if (loadToken !== state.loadToken) return;
    state.loading = false;
    state.ready = false;
    state.error = error.message || "Could not prepare your document.";
    render();
  }
}

async function pollStatus(documentId, loadToken) {
  for (;;) {
    await new Promise((resolve) => window.setTimeout(resolve, 1500));
    if (loadToken !== state.loadToken || state.documentId !== documentId || !state.file) return;
    const result = await request(`/documents/${encodeURIComponent(documentId)}/status`);
    if (result.status === "ready") {
      setReady(loadToken);
      return;
    }
    if (result.status === "error" || result.status === "failed") {
      throw new Error(result.message || "The document could not be prepared.");
    }
    if (result.status && !["queued", "loading", "processing", "indexing"].includes(result.status)) {
      throw new Error(`Unexpected document status: ${result.status}`);
    }
  }
}

function setReady(loadToken) {
  if (loadToken !== state.loadToken) return;
  state.loading = false;
  state.ready = true;
  state.error = "";
  render();
}

async function sendQuestion(question) {
  const cleanQuestion = question.trim();
  if (!cleanQuestion || !state.ready || state.sending) return;
  const loadToken = state.loadToken;
  const conversationHistory = state.messages
    .filter((message) => message.role === "user" || message.role === "assistant")
    .slice(-6)
    .map(({ role, content }) => ({ role, content: content.slice(-1000) }));
  state.sending = true;
  state.error = "";
  state.messages.push({ role: "user", content: cleanQuestion });
  state.messages.push({ role: "pending" });
  render();
  scrollToLatest(true);
  try {
    const result = await request("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        documentId: state.documentId,
        question: cleanQuestion,
        conversationHistory,
      }),
    });
    if (loadToken !== state.loadToken) return;
    if (typeof result.answer !== "string" || !result.answer.trim()) {
      throw new Error("The server returned an empty answer.");
    }
    state.messages.pop();
    const message = {
      role: "assistant",
      content: "",
      sources: [],
      id: ++state.messageId,
    };
    state.messages.push(message);
    render();
    await typeAnswer(message, result.answer, result.sources || [], loadToken);
  } catch (error) {
    if (loadToken !== state.loadToken) return;
    state.messages.pop();
    state.messages.push({
      role: "assistant",
      content: `I couldn’t get an answer just now. ${error.message}`,
      sources: [],
      id: ++state.messageId,
    });
    render();
  } finally {
    if (loadToken === state.loadToken) {
      state.sending = false;
      render();
      scrollToLatest();
    }
  }
}

async function typeAnswer(message, answer, sources, loadToken) {
  const bubble = document.querySelector(`#answer-${message.id}`);
  message.content = answer;
  if (bubble) bubble.innerHTML = renderMarkdown(answer);
  const words = bubble ? revealAnswerWords(bubble) : [];
  for (const word of words) {
    if (loadToken !== state.loadToken) return;
    word.classList.add("is-visible");
    scrollToLatest();
    await new Promise((resolve) => window.setTimeout(resolve, 14));
  }
  if (loadToken !== state.loadToken) return;
  message.sources = sources;
  render();
  scrollToLatest();
}

function removeDocument() {
  closeFilePreview();
  state.loadToken += 1;
  state.file = null;
  state.documentId = null;
  state.ready = false;
  state.loading = false;
  state.sending = false;
  state.messages = [];
  state.error = "";
  followLatestMessage = true;
  render();
}

async function request(path, options = {}) {
  let response;
  const method = (options.method || "GET").toUpperCase();
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch {
    throw new Error(`Could not reach the syllabus service at ${API_BASE}. Check that the backend is running.`);
  }
  const payload = await response.json().catch(() => ({}));
  if (response.status === 404) {
    throw new Error(`No API route found for ${method} ${path}. Confirm the Python API is running.`);
  }
  if (!response.ok) {
    const message = payload.message || payload.detail;
    if (message) throw new Error(message);
    throw new Error(`The service returned an error (${response.status}).`);
  }
  return payload;
}

function scrollToLatest(force = false) {
  if (force) followLatestMessage = true;
  if (!followLatestMessage || scrollFrame) return;

  scrollFrame = window.requestAnimationFrame(() => {
    scrollFrame = 0;
    const thread = document.querySelector("#chat-thread");
    if (!thread || !followLatestMessage) return;
    thread.classList.add("auto-follow");
    thread.scrollTop = thread.scrollHeight;
  });
}

let toastTimer;
function showToast(message) {
  let toast = document.querySelector("#toast");
  if (!toast) {
    toast = document.createElement("div");
    toast.id = "toast";
    toast.className = "toast";
    toast.setAttribute("role", "status");
    document.body.append(toast);
  }
  toast.textContent = message;
  toast.classList.add("is-visible");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toast.classList.remove("is-visible"), 3200);
}

function openSourceModal(source) {
  const text = String(source.text || "").trim();
  const title = source.source || "Syllabus";
  const location = Number(source.page) ? `Page ${Number(source.page)}` : "Syllabus passage";
  let dialog = document.querySelector("#source-dialog");
  if (!dialog) {
    dialog = document.createElement("dialog");
    dialog.id = "source-dialog";
    dialog.className = "source-dialog";
    document.body.append(dialog);
  }
  dialog.innerHTML = `
    <div class="source-dialog-header">
      <div>
        <span>FROM YOUR SYLLABUS</span>
        <h2>${escapeHtml(title)}</h2>
      </div>
      <button type="button" class="source-dialog-close" data-action="close-source" aria-label="Close source">${icon("close", 18)}</button>
    </div>
    <div class="source-dialog-meta">${escapeHtml(location)} · Similarity ${(Number(source.score) || 0).toFixed(2)}</div>
    <div class="source-dialog-text">${escapeHtml(text)}</div>
  `;
  dialog.querySelector('[data-action="close-source"]').addEventListener("click", () => dialog.close());
  dialog.onclick = (event) => {
    if (event.target === dialog) dialog.close();
  };
  if (!dialog.open) dialog.showModal();
}

function getFilePreviewDialog() {
  let dialog = document.querySelector("#file-preview-dialog");
  if (!dialog) {
    dialog = document.createElement("dialog");
    dialog.id = "file-preview-dialog";
    dialog.className = "file-preview-dialog";
    dialog.addEventListener("close", () => {
      if (!dialog.open) releaseFilePreviewUrl();
    });
    document.body.append(dialog);
  }
  return dialog;
}

function openFilePreview() {
  const file = state.file;
  if (!file) return;

  const extension = file.name.split(".").pop().toLowerCase();
  const dialog = getFilePreviewDialog();
  if (dialog.open) dialog.close();
  releaseFilePreviewUrl();

  const previewId = String(++filePreviewId);
  dialog.dataset.previewId = previewId;
  const isDocx = extension === "docx";
  dialog.innerHTML = `
    <header class="file-preview-header">
      <div>
        <span>${isDocx ? "READ-ONLY PREVIEW" : `${escapeHtml(extension.toUpperCase())} PREVIEW`}</span>
        <h2 title="${escapeHtml(file.name)}">${escapeHtml(file.name)}</h2>
      </div>
      <button type="button" class="source-dialog-close" data-action="close-file-preview" aria-label="Close preview">${icon("close", 18)}</button>
    </header>
    <div class="file-preview-content" id="file-preview-content"></div>
  `;
  const content = dialog.querySelector("#file-preview-content");
  dialog.querySelector('[data-action="close-file-preview"]').addEventListener("click", () => dialog.close());
  dialog.onclick = (event) => {
    if (event.target === dialog) dialog.close();
  };

  if (extension === "pdf") {
    filePreviewUrl = URL.createObjectURL(file.slice(0, file.size, "application/pdf"));
    content.innerHTML = `<iframe class="file-preview-pdf" src="${escapeHtml(filePreviewUrl)}" title="PDF preview: ${escapeHtml(file.name)}"></iframe>`;
  } else if (extension === "png" || extension === "jpg" || extension === "jpeg") {
    const mimeType = extension === "png" ? "image/png" : "image/jpeg";
    filePreviewUrl = URL.createObjectURL(file.slice(0, file.size, mimeType));
    content.innerHTML = `<div class="file-preview-image-wrap"><img class="file-preview-image" src="${escapeHtml(filePreviewUrl)}" alt="${escapeHtml(file.name)}" /></div>`;
  } else if (isDocx) {
    content.innerHTML = '<p class="file-preview-loading" role="status">Preparing document preview…</p>';
    renderDocxPreview(file, dialog, previewId, content);
  } else {
    content.innerHTML = '<p class="file-preview-loading" role="alert">Preview is not available for this file type.</p>';
  }

  dialog.showModal();
}

async function renderDocxPreview(file, dialog, previewId, content) {
  try {
    const { value } = await mammoth.convertToHtml({ arrayBuffer: await file.arrayBuffer() });
    if (!dialog.open || dialog.dataset.previewId !== previewId) return;
    content.innerHTML = `<article class="file-preview-docx">${DOMPurify.sanitize(value)}</article>`;
  } catch (error) {
    if (!dialog.open || dialog.dataset.previewId !== previewId) return;
    content.innerHTML = `<p class="file-preview-loading" role="alert">Could not preview this DOCX file: ${escapeHtml(error.message || "The document could not be read.")}</p>`;
  }
}

function releaseFilePreviewUrl() {
  if (!filePreviewUrl) return;
  URL.revokeObjectURL(filePreviewUrl);
  filePreviewUrl = "";
}

function closeFilePreview() {
  const dialog = document.querySelector("#file-preview-dialog");
  if (dialog?.open) dialog.close();
  releaseFilePreviewUrl();
}

render();
