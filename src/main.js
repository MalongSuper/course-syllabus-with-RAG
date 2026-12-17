import DOMPurify from "dompurify";
import mammoth from "mammoth/mammoth.browser";
import * as pdfjsLib from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import "./style.css";

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "");
const suggestions = [
  { icon: "◎", label: "Course overview", question: "What is this course about?" },
  { icon: "▦", label: "Grading", question: "How is the course graded?" },
  { icon: "◷", label: "Schedule", question: "What topics are covered in the course schedule?" },
  { icon: "◇", label: "Materials", question: "What textbooks or materials do I need?" },
];

const icon = (name, size = 18) => {
  const paths = {
    upload: '<path d="M12 16V4m0 0L7 9m5-5 5 5"/><path d="M20 16.5v2A1.5 1.5 0 0 1 18.5 20h-13A1.5 1.5 0 0 1 4 18.5v-2"/>',
    file: '<path d="M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10z"/><path d="M13 3v7h7M8 14h8M8 17h8"/>',
    send: '<path d="m22 2-7 20-4-9-9-4Z"/><path d="M22 2 11 13"/>',
    arrow: '<path d="M7 17 17 7M7 7h10v10"/>',
    arrowLeft: '<path d="M15 18 9 12 15 6"/>',
    chevronRight: '<path d="M9 18 15 12 9 6"/>',
    back: '<path d="m15 18-6-6 6-6"/>',
    close: '<path d="m18 6-12 12M6 6l12 12"/>',
    check: '<path d="m5 12 4 4L19 6"/>',
    alert: '<path d="M12 9v4m0 4h.01"/><path d="M10.3 3.9 1.8 18.5A1.7 1.7 0 0 0 3.3 21h17.4a1.7 1.7 0 0 0 1.5-2.5L13.7 3.9a2 2 0 0 0-3.4 0Z"/>',
    download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5M12 15V3"/>',
    sparkle: '<path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z"/><path d="m19 14 1.2 2.8L23 18l-2.8 1.2L19 22l-1.2-2.8L15 18l2.8-1.2L19 14Z"/>',
  };
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || ""}</svg>`;
};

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
  fileUrl: null,
  documentId: null,
  ready: false,
  loading: false,
  sending: false,
  view: "upload",
  messages: [],
  docxHtml: "",
  loadToken: 0,
};

const HIGHLIGHT_FILL = "rgba(99, 150, 255, 0.40)";
const HIGHLIGHT_OUTLINE = "rgba(79, 139, 247, 0.95)";

const pdfViewer = {
  container: null,
  stage: null,
  canvas: null,
  hcanvas: null,
  ctx: null,
  hctx: null,
  pdfDoc: null,
  currentPage: 1,
  scale: 1,
  numPages: 0,
  pageHeight: 0,
  viewport: null,
  url: null,
  ready: false,
  loadId: 0,
  pendingRects: [],

  bind(viewportEl) {
    this.container = viewportEl;
    this.stage = viewportEl.querySelector("#pdf-stage");
    this.canvas = viewportEl.querySelector("#pdf-canvas");
    this.hcanvas = viewportEl.querySelector("#pdf-highlight");
    this.ctx = this.canvas ? this.canvas.getContext("2d") : null;
    this.hctx = this.hcanvas ? this.hcanvas.getContext("2d") : null;
  },

  async load(url) {
    if (this.url === url && this.pdfDoc) {
      this.ready = true;
      return;
    }
    this.url = url;
    this.pdfDoc = null;
    this.ready = false;
    const loadId = ++this.loadId;
    const loadingTask = pdfjsLib.getDocument({ url });
    const pdfDoc = await loadingTask.promise;
    if (loadId !== this.loadId) return;
    this.pdfDoc = pdfDoc;
    this.ready = true;
  },

  async show(pageNum, rects = []) {
    if (!this.ready || !this.pdfDoc || !this.ctx || !this.stage) return;
    this.currentPage = Math.max(1, Math.min(pageNum || 1, this.pdfDoc.numPages || this.pdfDoc._pdfInfo.numPages));
    this.pendingRects = rects || [];
    const page = await this.pdfDoc.getPage(this.currentPage);
    const baseViewport = page.getViewport({ scale: 1 });
    this.pageHeight = baseViewport.height;

    const pad = 24;
    const cw = Math.max(this.container.clientWidth - pad, 300);
    const ch = Math.max(this.container.clientHeight - pad, 300);
    this.scale = Math.min(cw / baseViewport.width, ch / baseViewport.height, 2.0);
    this.scale = Math.max(this.scale, 0.5);
    this.viewport = page.getViewport({ scale: this.scale });

    const dpr = Math.max(window.devicePixelRatio || 1, 1);
    this.canvas.width = Math.round(this.viewport.width * dpr);
    this.canvas.height = Math.round(this.viewport.height * dpr);
    this.hcanvas.width = Math.round(this.viewport.width * dpr);
    this.hcanvas.height = Math.round(this.viewport.height * dpr);
    this.canvas.style.width = `${this.viewport.width}px`;
    this.canvas.style.height = `${this.viewport.height}px`;
    this.hcanvas.style.width = `${this.viewport.width}px`;
    this.hcanvas.style.height = `${this.viewport.height}px`;
    this.stage.style.width = `${this.viewport.width}px`;
    this.stage.style.height = `${this.viewport.height}px`;

    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.hctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const ctx = this.ctx;
    const task = page.render({ canvasContext: ctx, viewport: this.viewport });
    await task.promise;
    this.drawHighlights(this.pendingRects);
    this.updateControls();
  },

  updateControls() {
    if (!this.container) return;
    const total = this.pdfDoc ? this.pdfDoc.numPages : 1;
    const indicator = this.container.querySelector(".pdf-page-indicator");
    if (indicator) {
      const current = indicator.querySelector(".pdf-page-current");
      const totalEl = indicator.querySelector(".pdf-page-total");
      if (current) current.textContent = this.currentPage;
      if (totalEl) totalEl.textContent = total;
    }
    const prev = this.container.querySelector('[data-action="prev-page"]');
    const next = this.container.querySelector('[data-action="next-page"]');
    if (prev) prev.disabled = this.currentPage <= 1;
    if (next) next.disabled = this.currentPage >= total;
  },

  previousPage() {
    if (!this.ready) return;
    this.show(this.currentPage - 1, []);
  },

  nextPage() {
    if (!this.ready) return;
    this.show(this.currentPage + 1, []);
  },

  drawHighlights(rects) {
    if (!this.hctx || !this.viewport) return;
    this.hctx.clearRect(0, 0, this.hcanvas.width, this.hcanvas.height);
    if (!rects || !rects.length) return;
    const t = this.viewport.transform; // [a, b, c, d, e, f]
    const toViewport = (x, y) => ({
      x: t[0] * x + t[2] * y + t[4],
      y: t[1] * x + t[3] * y + t[5],
    });
    this.hctx.fillStyle = HIGHLIGHT_FILL;
    this.hctx.strokeStyle = HIGHLIGHT_OUTLINE;
    this.hctx.lineWidth = 2;
    for (const [x0, y0, x1, y1] of rects) {
      // Rects arrive in PyMuPDF top-down PDF points; flip Y to PDF.js bottom-up origin.
      const p1 = toViewport(x0, this.pageHeight - y0);
      const p2 = toViewport(x1, this.pageHeight - y1);
      const x = Math.min(p1.x, p2.x);
      const y = Math.min(p1.y, p2.y);
      const w = Math.abs(p2.x - p1.x);
      const h = Math.abs(p2.y - p1.y);
      if (w < 1 || h < 1) continue;
      this.hctx.fillRect(x, y, w, h);
      this.hctx.strokeRect(x, y, w, h);
    }
  },
};

let pdfResizeTimer;
function onPdfResize() {
  window.clearTimeout(pdfResizeTimer);
  pdfResizeTimer = window.setTimeout(() => {
    if (pdfViewer.ready && pdfViewer.pdfDoc) {
      pdfViewer.show(pdfViewer.currentPage, pdfViewer.pendingRects);
    }
  }, 150);
}

function showPdf(pageNum, rects = []) {
  if (!pdfViewer.ready || !pdfViewer.pdfDoc) return;
  pdfViewer.show(pageNum, rects);
  window.clearTimeout(pdfResizeTimer);
  pdfResizeTimer = window.setTimeout(() => {
    pdfViewer.show(pdfViewer.currentPage, pdfViewer.pendingRects);
  }, 100);
}

function isPDF(file) {
  return file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
}

function render() {
  document.querySelector("#app").innerHTML = `
    <header class="topbar">
      ${renderTopbar()}
    </header>
    <main>
      ${state.view === "workspace" ? renderWorkspace() : renderUpload()}
    </main>
    <input id="file-input" class="visually-hidden" type="file" accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document" />
    <div id="toast" class="toast" role="status" aria-live="polite"></div>
  `;
  bindEvents();

  if (state.view === "workspace" && state.file && isPDF(state.file)) {
    const dv = document.querySelector("#document-viewer");
    if (dv) {
      pdfViewer.bind(dv);
      if (pdfViewer.url !== state.fileUrl || !pdfViewer.ready) {
        pdfViewer
          .load(state.fileUrl)
          .then(() => {
            requestAnimationFrame(() => showPdf(1, []));
          })
          .catch(() => {});
      } else {
        requestAnimationFrame(() =>
          showPdf(pdfViewer.currentPage, pdfViewer.pendingRects),
        );
      }
    }
  }
}

function renderTopbar() {
  return `
    <a class="brand" href="#" aria-label="Course Syllabus Q&A Bot home" data-action="home">
      <span class="brand-mark">${icon("sparkle", 20)}</span>
      <span>Course Syllabus Q&A Bot</span>
    </a>
    <div class="topbar-right">
      ${state.file ? `<button class="text-button" data-action="new-syllabus">${icon("arrowLeft", 16)} New syllabus</button>` : ""}
      <div class="avatar" aria-label="Your profile">S</div>
    </div>
  `;
}

function renderUpload() {
  return `
    <section class="upload">
      <div class="upload-head">
        <h1>Course Syllabus Q&A Bot</h1>
        <p class="upload-subtitle">Upload Your Course Syllabus</p>
      </div>
      <div class="dropzone" id="dropzone" tabindex="0" role="button" aria-label="Choose syllabus file">
        <div class="dropzone-icon">${icon("upload", 24)}</div>
        <strong>Choose a file to upload</strong>
        <span>PDF or DOCX, or drag and drop it here</span>
      </div>
      <button class="primary-button upload-button" data-action="browse">Browse files ${icon("arrow", 16)}</button>
      <div class="file-types"><span>PDF</span><span>DOCX</span><i>Up to 25 MB</i></div>
      ${state.file ? renderFileInfo() : ""}
    </section>
  `;
}

function renderFileInfo() {
  return `
    <div class="file-info">
      <span class="file-name">${escapeHtml(state.file.name)}</span>
      <span class="file-status">${state.loading ? "Processing…" : state.ready ? "Ready" : ""}</span>
    </div>
    ${state.ready ? `<button class="primary-button proceed-button" data-action="proceed">Open chatbot ${icon("arrow", 16)}</button>` : ""}
  `;
}

function renderWorkspace() {
  return `
    <button class="back-button" data-action="home" aria-label="Back to main menu">
      ${icon("arrowLeft", 16)} Back to main menu
    </button>
    <div class="workspace-grid">
      <section class="document-panel panel">
        <div class="panel-heading">
          <div class="panel-title">${icon("file", 17)} <span>Course syllabus</span></div>
          <div class="file-label">${state.file.name.toLowerCase().endsWith(".pdf") ? "PDF DOCUMENT" : "WORD DOCUMENT"}</div>
        </div>
        <div class="document-viewer" id="document-viewer">${renderDocument()}</div>
        <div class="document-footer"><span class="file-status">${icon(state.loading ? "sparkle" : "check", 14)} ${state.loading ? "Preparing your syllabus…" : state.ready ? "Syllabus ready" : "Preview available"}</span><button class="icon-button" data-action="download" aria-label="Download document">${icon("download", 17)}</button></div>
      </section>
      <section class="chat-panel panel">
        <div class="chat-heading">
          <div class="assistant-avatar">${icon("sparkle", 19)}</div>
          <div><h2>Your course assistant</h2><p><span class="online-dot ${state.loading ? "is-loading" : state.ready ? "" : "is-offline"}"></span>${state.loading ? "Getting things ready" : state.ready ? "Ready when you are" : "Waiting for a connection"}</p></div>
        </div>
        ${state.loading ? renderLoading() : ""}
        <div class="chat-thread ${state.loading ? "is-loading" : ""}" id="chat-thread">
          ${state.messages.length ? state.messages.map(renderMessage).join("") : renderWelcomeMessage()}
        </div>
        ${state.ready ? renderSuggestions() : ""}
        <form class="composer ${!state.ready ? "composer-disabled" : ""}" id="chat-form">
          <textarea id="question-input" rows="1" placeholder="${state.ready ? "Ask anything about your course…" : "Chat will be ready when your syllabus is prepared"}" ${!state.ready || state.sending ? "disabled" : ""}></textarea>
          <div class="composer-bottom"><span>Answers are based on your syllabus</span><button class="send-button" type="submit" aria-label="Send message" ${!state.ready || state.sending ? "disabled" : ""}>${icon("send", 17)}</button></div>
        </form>
        ${state.error ? `<div class="inline-error">${icon("alert", 15)}<span>${escapeHtml(state.error)}</span><button data-action="retry">Try again</button></div>` : ""}
      </section>
    </div>
  `;
}

function renderDocument() {
  if (state.file.type === "application/pdf" || state.file.name.toLowerCase().endsWith(".pdf")) {
    return `
      <div class="pdf-controls">
        <button class="icon-button" data-action="prev-page" aria-label="Previous page">${icon("arrowLeft", 16)}</button>
        <span class="pdf-page-indicator">Page <span class="pdf-page-current">1</span> of <span class="pdf-page-total">1</span></span>
        <button class="icon-button" data-action="next-page" aria-label="Next page">${icon("chevronRight", 16)}</button>
      </div>
      <div class="pdf-stage" id="pdf-stage">
        <canvas id="pdf-canvas" class="pdf-canvas"></canvas>
        <canvas id="pdf-highlight" class="pdf-highlight"></canvas>
      </div>
    `;
  }
  if (state.docxHtml) return `<article class="docx-preview">${state.docxHtml}</article>`;
  return `<div class="docx-loading"><span class="spinner"></span><p>Preparing document preview…</p></div>`;
}

function renderWelcomeMessage() {
  return `
    <div class="assistant-message">
      <div class="message-avatar">${icon("sparkle", 15)}</div>
      <div class="message-body">
        <div class="message-meta">Course Syllabus Q&A Bot <span>·</span> just now</div>
        <div class="message-bubble">Hi there! I’ve got your syllabus open. Ask me about anything—from course goals to grading, deadlines, or what you’ll need for class.</div>
      </div>
    </div>
  `;
}

function renderMessage(message) {
  if (message.role === "user") {
    return `<div class="user-message"><div class="user-bubble">${escapeHtml(message.content)}</div></div>`;
  }
  if (message.role === "pending") {
    return `<div class="assistant-message"><div class="message-avatar">${icon("sparkle", 15)}</div><div class="message-body"><div class="message-meta">Course Syllabus Q&A Bot <span>·</span> thinking</div><div class="message-bubble typing"><i></i><i></i><i></i></div></div></div>`;
  }
  const sources = Array.isArray(message.sources) ? message.sources : [];
  return `<div class="assistant-message"><div class="message-avatar">${icon("sparkle", 15)}</div><div class="message-body"><div class="message-meta">Course Syllabus Q&A Bot <span>·</span> just now</div><div class="message-bubble">${escapeHtml(message.content).replace(/\n/g, "<br>")}</div>${sources.length ? `<div class="sources-label">FROM YOUR SYLLABUS</div><div class="source-list">${sources.map((source, index) => `<button class="source-card" data-action="source" data-page="${Number(source.page) || 1}" data-text="${escapeHtml(source.text || "")}" data-rects="${escapeHtml(JSON.stringify(source.rects || []))}" data-score="${source.score ?? 0}"><span class="source-number">${index + 1}</span><span><b>${escapeHtml(source.source || "Syllabus")}</b>${Number(source.page) ? `<span class="source-page"> · Page ${Number(source.page)}</span>` : '<span class="source-page"> · Syllabus passage</span>'}</span><small>${escapeHtml(source.text || "View cited passage")}</small><span class="source-score">Score: ${(Number(source.score) || 0).toFixed(3)}</span>${icon("arrow", 14)}</button>`).join("")}</div>` : ""}</div></div>`;
}

function renderLoading() {
  return `<div class="loading-banner"><span class="loading-emblem">${icon("sparkle", 17)}</span><div><strong>Getting your study space ready</strong><span>Reading your document and warming up the course assistant</span></div><span class="spinner"></span></div>`;
}

function renderSuggestions() {
  return `<div class="suggestions"><div class="suggestions-title">NOT SURE WHERE TO START?</div><div class="suggestion-grid">${suggestions.map((item) => `<button class="suggestion" data-action="suggestion" data-question="${escapeHtml(item.question)}"><span class="suggestion-icon">${item.icon}</span><span>${item.label}</span>${icon("arrow", 13)}</button>`).join("")}</div></div>`;
}

function bindEvents() {
  document.querySelectorAll('[data-action="browse"]').forEach((button) => button.addEventListener("click", openFilePicker));
  document.querySelectorAll('[data-action="new-syllabus"]').forEach((button) => button.addEventListener("click", reset));
  document.querySelectorAll('[data-action="home"]').forEach((button) => button.addEventListener("click", (event) => { event.preventDefault(); reset(); }));
  document.querySelectorAll('[data-action="proceed"]').forEach((button) => button.addEventListener("click", () => { state.view = "workspace"; render(); }));
  document.querySelectorAll('[data-action="download"]').forEach((button) => button.addEventListener("click", downloadFile));
  document.querySelectorAll('[data-action="retry"]').forEach((button) => button.addEventListener("click", () => startIndexing(state.file)));
  document.querySelectorAll('[data-action="suggestion"]').forEach((button) => button.addEventListener("click", () => sendQuestion(button.dataset.question)));
  document.querySelectorAll('[data-action="source"]').forEach((button) => button.addEventListener("click", () => jumpToSource(button.dataset.page, button.dataset.text, JSON.parse(button.dataset.rects || "[]"))));
  document.querySelectorAll('[data-action="prev-page"]').forEach((button) => button.addEventListener("click", () => pdfViewer.previousPage()));
  document.querySelectorAll('[data-action="next-page"]').forEach((button) => button.addEventListener("click", () => pdfViewer.nextPage()));
  const dropzone = document.querySelector("#dropzone");
  if (dropzone) {
    dropzone.addEventListener("click", openFilePicker);
    dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); openFilePicker(); }
    });
    dropzone.addEventListener("dragover", (event) => { event.preventDefault(); dropzone.classList.add("drag-over"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      dropzone.classList.remove("drag-over");
      if (event.dataTransfer.files[0]) selectFile(event.dataTransfer.files[0]);
    });
  }
  const input = document.querySelector("#file-input");
  input.addEventListener("change", () => {
    if (input.files[0]) selectFile(input.files[0]);
    input.value = "";
  });
  const form = document.querySelector("#chat-form");
  if (form) form.addEventListener("submit", (event) => {
    event.preventDefault();
    const textarea = document.querySelector("#question-input");
    sendQuestion(textarea.value);
  });
  const textarea = document.querySelector("#question-input");
  if (textarea) {
    textarea.addEventListener("input", () => {
      textarea.style.height = "auto";
      textarea.style.height = `${Math.min(textarea.scrollHeight, 100)}px`;
    });
    textarea.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        document.querySelector("#chat-form").requestSubmit();
      }
    });
  }
}

function openFilePicker() {
  document.querySelector("#file-input").click();
}

function selectFile(file) {
  const extension = file.name.split(".").pop().toLowerCase();
  if (!["pdf", "docx"].includes(extension)) {
    showToast("Choose a PDF or DOCX document.");
    return;
  }
  if (file.size > 25 * 1024 * 1024) {
    showToast("This file is larger than 25 MB.");
    return;
  }
  clearFileUrl();
  state.file = file;
  state.view = "workspace";
  state.loadToken += 1;
  state.fileUrl = URL.createObjectURL(file);
  state.documentId = null;
  state.ready = false;
  state.loading = true;
  state.sending = false;
  state.messages = [];
  state.error = "";
  state.docxHtml = "";
  render();
  if (extension === "docx") loadDocxPreview(file);
  startIndexing(file);
}

async function loadDocxPreview(file) {
  try {
    const result = await mammoth.convertToHtml({ arrayBuffer: await file.arrayBuffer() });
    state.docxHtml = DOMPurify.sanitize(result.value, { USE_PROFILES: { html: true } });
  } catch {
    state.docxHtml = `<p class="preview-error">This document could not be previewed in the browser. You can still ask questions if the server supports this file.</p>`;
  }
  if (state.file === file) render();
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
      setReady();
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
    await new Promise((resolve) => window.setTimeout(resolve, 1800));
    if (loadToken !== state.loadToken || state.documentId !== documentId || !state.file) return;
    const result = await request(`/documents/${encodeURIComponent(documentId)}/status`);
    if (result.status === "ready") {
      setReady();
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

function setReady() {
  state.loading = false;
  state.ready = true;
  state.error = "";
  render();
}

async function sendQuestion(question) {
  const cleanQuestion = question.trim();
  if (!cleanQuestion || !state.ready || state.sending) return;
  state.sending = true;
  state.messages.push({ role: "user", content: cleanQuestion });
  state.messages.push({ role: "pending", content: "" });
  render();
  scrollChatToBottom();
  try {
    const result = await request("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ documentId: state.documentId, question: cleanQuestion }),
    });
    if (typeof result.answer !== "string" || !result.answer.trim()) {
      throw new Error("The server returned an empty answer.");
    }
    state.messages.pop();
    state.messages.push({ role: "assistant", content: result.answer, sources: result.sources || [] });
  } catch (error) {
    state.messages.pop();
    state.messages.push({ role: "assistant", content: `I couldn’t get an answer just now. ${error.message}` });
  } finally {
    state.sending = false;
    render();
    scrollChatToBottom();
  }
}

function jumpToSource(page, text, rects = []) {
  const pageNum = Math.max(1, Number(page) || 1);
  if (state.file.name.toLowerCase().endsWith(".pdf")) {
    if (pdfViewer.ready && pdfViewer.pdfDoc) {
      pdfViewer.show(pageNum, rects || []);
    }
    return;
  }
  const article = document.querySelector(".docx-preview");
  if (!article) return;
  const needle = String(text || "").toLowerCase().slice(0, 100);
  const match = needle && [...article.querySelectorAll("p, li, h1, h2, h3")].find((node) => node.textContent.toLowerCase().includes(needle));
  (match || article).scrollIntoView({ behavior: "smooth", block: match ? "center" : "start" });
  if (match) {
    match.classList.add("source-highlight");
    window.setTimeout(() => match.classList.remove("source-highlight"), 2000);
  }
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
    throw new Error(
      `No API route found for ${method} ${path}. Confirm the Python API is running and that VITE_API_BASE_URL points to it.`,
    );
  }
  if (!response.ok) {
    const message = payload.message || payload.detail;
    if (message) throw new Error(message);
    if (response.status >= 500) {
      throw new Error(`The syllabus API returned ${response.status}. Check its logs and confirm that python3 RAG/api.py is running.`);
    }
    throw new Error(`The service returned an error (${response.status}).`);
  }
  return payload;
}

function downloadFile() {
  if (!state.fileUrl) return;
  const link = document.createElement("a");
  link.href = state.fileUrl;
  link.download = state.file.name;
  link.click();
}

function reset() {
  state.loadToken += 1;
  state.view = "upload";
  clearFileUrl();
  state.file = null;
  state.documentId = null;
  state.ready = false;
  state.loading = false;
  state.sending = false;
  state.messages = [];
  state.docxHtml = "";
  state.error = "";
  render();
}

function clearFileUrl() {
  if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
  state.fileUrl = null;
}

function scrollChatToBottom() {
  const thread = document.querySelector("#chat-thread");
  if (thread) thread.scrollTop = thread.scrollHeight;
}

let toastTimer;
function showToast(message) {
  const toast = document.querySelector("#toast");
  toast.textContent = message;
  toast.classList.add("is-visible");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toast.classList.remove("is-visible"), 3200);
}

window.addEventListener("resize", onPdfResize);

render();
