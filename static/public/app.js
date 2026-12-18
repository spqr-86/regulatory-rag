(() => {
  "use strict";

  const INVITE_STORAGE_KEY = "regrag_public_invite_code";

  const state = {
    config: { invite_required: false, min_question_len: 3, max_question_len: 600, snapshot_id: "" },
    corpus: [],
    corpusCategory: "ALL",
    examples: [],
    currentQueryId: null,
    currentAnswerMarkdown: "",
    selectedReason: "",
    loadingTimer: null,
    inFlight: false,
  };

  const el = {
    healthBadge: document.getElementById("healthBadge"),
    healthText: document.getElementById("healthText"),
    openCorpusBtn: document.getElementById("openCorpusBtn"),
    inviteSection: document.getElementById("inviteSection"),
    inviteInput: document.getElementById("inviteInput"),
    questionInput: document.getElementById("questionInput"),
    charCounter: document.getElementById("charCounter"),
    submitBtn: document.getElementById("submitBtn"),
    examplesList: document.getElementById("examplesList"),
    errorBanner: document.getElementById("errorBanner"),
    loadingCard: document.getElementById("loadingCard"),
    elapsedTimer: document.getElementById("elapsedTimer"),
    resultCard: document.getElementById("resultCard"),
    resultStatusBadge: document.getElementById("resultStatusBadge"),
    resultMetaInfo: document.getElementById("resultMetaInfo"),
    copyAnswerBtn: document.getElementById("copyAnswerBtn"),
    piiNotice: document.getElementById("piiNotice"),
    resultQuestion: document.getElementById("resultQuestion"),
    answerBody: document.getElementById("answerBody"),
    sourcesSection: document.getElementById("sourcesSection"),
    sourcesDetails: document.getElementById("sourcesDetails"),
    sourcesSummary: document.getElementById("sourcesSummary"),
    sourcesList: document.getElementById("sourcesList"),
    feedbackSection: document.getElementById("feedbackSection"),
    thumbUpBtn: document.getElementById("thumbUpBtn"),
    thumbDownBtn: document.getElementById("thumbDownBtn"),
    dislikeForm: document.getElementById("dislikeForm"),
    feedbackComment: document.getElementById("feedbackComment"),
    sendDislikeBtn: document.getElementById("sendDislikeBtn"),
    cancelDislikeBtn: document.getElementById("cancelDislikeBtn"),
    feedbackThanks: document.getElementById("feedbackThanks"),
    footerSnapshot: document.getElementById("footerSnapshot"),
    corpusModal: document.getElementById("corpusModal"),
    corpusModalSub: document.getElementById("corpusModalSub"),
    closeCorpusBtn: document.getElementById("closeCorpusBtn"),
    corpusList: document.getElementById("corpusList"),
  };

  const STATUS_META = {
    answered: { label: "Ответ по базе НПА", cls: "badge badge-answered" },
    clarify: { label: "Нужно уточнение", cls: "badge badge-clarify" },
    abstain: { label: "Недостаточно данных в базе", cls: "badge badge-abstain" },
    oos: { label: "Вне тематики ОТ и ПБ", cls: "badge badge-oos" },
  };

  function showError(msg) {
    el.errorBanner.textContent = msg;
    el.errorBanner.classList.remove("hidden");
  }

  function clearError() {
    el.errorBanner.textContent = "";
    el.errorBanner.classList.add("hidden");
  }

  function readStorage(key) {
    try {
      return localStorage.getItem(key) || "";
    } catch {
      return "";
    }
  }

  function writeStorage(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch {
      // ignore in private mode / restricted storage
    }
  }

  function formatApiError(payload, status) {
    if (payload && payload.detail) {
      if (typeof payload.detail === "string") {
        return payload.detail;
      }
      if (Array.isArray(payload.detail)) {
        const parts = payload.detail
          .map((item) => (item && typeof item.msg === "string" ? item.msg : ""))
          .filter(Boolean);
        if (parts.length > 0) {
          return parts.join("; ");
        }
      }
    }
    return `Ошибка сервера (HTTP ${status}).`;
  }

  function getInviteCode() {
    return (el.inviteInput.value || "").trim();
  }

  function buildHeaders() {
    const headers = { "Content-Type": "application/json" };
    const code = getInviteCode();
    if (code) {
      headers["X-Invite-Code"] = code;
    }
    return headers;
  }

  function updateCounter() {
    const len = el.questionInput.value.length;
    const maxLen = state.config.max_question_len || 600;
    el.charCounter.textContent = `${len} / ${maxLen}`;
    el.charCounter.classList.toggle("over", len > maxLen);
  }

  function setHealthState(kind, text) {
    el.healthBadge.classList.remove("status-warming", "status-ready", "status-error");
    el.healthBadge.classList.add(`status-${kind}`);
    el.healthText.textContent = text;
  }

  // Silent background warmup as soon as page opens
  async function warmupBackend(attempt = 1) {
    try {
      const resp = await fetch("/health/ready", { cache: "no-store" });
      if (resp.ok) {
        const data = await resp.json();
        const count = state.config.corpus_count || 26;
        setHealthState("ready", `База готова · ${count} НПА`);
        if (data.snapshot_id) {
          el.footerSnapshot.textContent = `Снимок: ${data.snapshot_id}`;
        }
        return;
      }
      if (resp.status === 503 && attempt < 15) {
        setHealthState("warming", "Прогреваем базу…");
        setTimeout(() => warmupBackend(attempt + 1), 2500);
        return;
      }
      setHealthState("error", "Сервис временно недоступен");
    } catch {
      if (attempt < 6) {
        setTimeout(() => warmupBackend(attempt + 1), 3000);
      } else {
        setHealthState("error", "Нет связи с сервером");
      }
    }
  }

  async function loadConfig() {
    try {
      const resp = await fetch("/api/config", { cache: "no-store" });
      if (!resp.ok) return;
      const cfg = await resp.json();
      state.config = { ...state.config, ...cfg };
      el.questionInput.maxLength = state.config.max_question_len || 600;
      if (state.config.snapshot_id) {
        el.footerSnapshot.textContent = `Снимок: ${state.config.snapshot_id}`;
      }
      if (state.config.invite_required) {
        el.inviteSection.classList.remove("hidden");
        const saved = readStorage(INVITE_STORAGE_KEY);
        if (saved) el.inviteInput.value = saved;
      }
      updateCounter();
    } catch {
      // ignore — warmup indicator already signals connectivity
    }
  }

  async function loadExamples() {
    try {
      const resp = await fetch("/static/public/examples.json");
      if (!resp.ok) return;
      state.examples = await resp.json();
      el.examplesList.innerHTML = "";
      state.examples.forEach((ex) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "example-chip";

        const badge = document.createElement("span");
        badge.className = "example-badge";
        badge.textContent = ex.badge || "Пример";

        const text = document.createElement("span");
        text.className = "example-text";
        text.textContent = ex.short_title || ex.question;

        btn.appendChild(badge);
        btn.appendChild(text);
        btn.addEventListener("click", () => {
          clearError();
          el.questionInput.value = ex.question;
          updateCounter();
          renderResult({
            query_id: null,
            question: ex.question,
            status: ex.status || "answered",
            answer: ex.answer,
            passages: ex.passages || [],
            elapsed_sec: 0,
            snapshot_id: ex.snapshot_id || state.config.snapshot_id,
            pii_masked: false,
            cached_example: true,
          });
          el.resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
        });
        el.examplesList.appendChild(btn);
      });
    } catch {
      // examples are optional
    }
  }

  const SAFE_MARKDOWN_TAGS = [
    "p", "br", "strong", "b", "em", "i", "u", "s", "del",
    "code", "pre", "blockquote", "ul", "ol", "li",
    "h1", "h2", "h3", "h4", "hr",
    "table", "thead", "tbody", "tr", "th", "td", "a",
  ];
  const SAFE_MARKDOWN_ATTR = ["href", "title"];

  if (window.DOMPurify && typeof window.DOMPurify.addHook === "function") {
    window.DOMPurify.addHook("afterSanitizeAttributes", (node) => {
      if (node.tagName === "A") {
        const href = (node.getAttribute("href") || "").trim();
        if (!/^https?:\/\//i.test(href)) {
          node.removeAttribute("href");
        } else {
          node.setAttribute("target", "_blank");
          node.setAttribute("rel", "noopener noreferrer");
        }
      }
    });
  }

  function renderSafeMarkdown(mdText) {
    if (window.marked && window.DOMPurify) {
      const rawHtml = window.marked.parse(mdText || "", {
        gfm: true,
        breaks: true,
      });
      const cleanHtml = window.DOMPurify.sanitize(rawHtml, {
        ALLOWED_TAGS: SAFE_MARKDOWN_TAGS,
        ALLOWED_ATTR: SAFE_MARKDOWN_ATTR,
        ALLOW_DATA_ATTR: false,
      });
      el.answerBody.innerHTML = cleanHtml;
      // Wrap tables for horizontal scrolling on narrow mobile screens
      el.answerBody.querySelectorAll("table").forEach((tbl) => {
        const wrap = document.createElement("div");
        wrap.className = "table-wrap";
        tbl.parentNode.insertBefore(wrap, tbl);
        wrap.appendChild(tbl);
      });
      return;
    }
    el.answerBody.textContent = mdText || "";
  }

  function resetFeedbackUI(show) {
    state.selectedReason = "";
    el.feedbackComment.value = "";
    el.dislikeForm.classList.add("hidden");
    el.feedbackThanks.classList.add("hidden");
    el.feedbackThanks.textContent = "";
    el.thumbUpBtn.disabled = false;
    el.thumbDownBtn.disabled = false;
    document.querySelectorAll(".reason-chip").forEach((c) => c.classList.remove("selected"));
    el.feedbackSection.classList.toggle("hidden", !show);
  }

  function renderResult(data) {
    state.currentQueryId = data.query_id || null;
    state.currentAnswerMarkdown = data.answer || "";

    const meta = STATUS_META[data.status] || STATUS_META.answered;
    el.resultStatusBadge.className = meta.cls;
    el.resultStatusBadge.textContent = meta.label;

    const metaParts = [];
    if (data.cached_example) {
      metaParts.push("готовый пример · 0 с");
    } else if (typeof data.elapsed_sec === "number") {
      metaParts.push(`${data.elapsed_sec.toFixed(1)} с`);
    }
    if (data.snapshot_id) {
      metaParts.push(data.snapshot_id);
    }
    el.resultMetaInfo.textContent = metaParts.join(" · ");

    el.piiNotice.classList.toggle("hidden", !data.pii_masked);
    el.resultQuestion.textContent = data.question || "";
    renderSafeMarkdown(data.answer);

    const passages = Array.isArray(data.passages) ? data.passages : [];
    el.sourcesList.innerHTML = "";
    if (passages.length > 0) {
      el.sourcesSummary.textContent = `Первоисточники (${passages.length})`;
      el.sourcesDetails.open = false;
      passages.forEach((p) => {
        const card = document.createElement("div");
        card.className = "source-item";

        const doc = document.createElement("div");
        doc.className = "source-doc";
        doc.textContent = p.doc_title || "Нормативный документ";

        const sec = document.createElement("div");
        sec.className = "source-sec";
        sec.textContent = p.section || "Фрагмент документа";

        const txt = document.createElement("div");
        txt.className = "source-text";
        txt.textContent = p.text || "";

        card.appendChild(doc);
        card.appendChild(sec);
        card.appendChild(txt);
        el.sourcesList.appendChild(card);
      });
      el.sourcesSection.classList.remove("hidden");
    } else {
      el.sourcesSection.classList.add("hidden");
    }

    resetFeedbackUI(Boolean(data.query_id));
    el.resultCard.classList.remove("hidden");
  }

  function startLoading() {
    state.inFlight = true;
    el.submitBtn.disabled = true;
    el.resultCard.classList.add("hidden");
    el.loadingCard.classList.remove("hidden");
    const started = Date.now();
    el.elapsedTimer.textContent = "0";
    clearInterval(state.loadingTimer);
    state.loadingTimer = setInterval(() => {
      el.elapsedTimer.textContent = String(Math.floor((Date.now() - started) / 1000));
    }, 500);
  }

  function stopLoading() {
    state.inFlight = false;
    el.submitBtn.disabled = false;
    clearInterval(state.loadingTimer);
    el.loadingCard.classList.add("hidden");
  }

  async function submitQuestion() {
    if (state.inFlight) return;
    clearError();

    const question = el.questionInput.value.trim();
    const minLen = state.config.min_question_len || 3;
    const maxLen = state.config.max_question_len || 600;

    if (question.length < minLen) {
      showError(`Сформулируйте вопрос чуть подробнее (минимум ${minLen} символа).`);
      el.questionInput.focus();
      return;
    }
    if (question.length > maxLen) {
      showError(`Вопрос длиннее ${maxLen} символов — сократите формулировку.`);
      el.questionInput.focus();
      return;
    }
    if (state.config.invite_required && !getInviteCode()) {
      showError("Введите инвайт-код доступа к бета-версии.");
      el.inviteInput.focus();
      return;
    }

    startLoading();
    try {
      const resp = await fetch("/api/query", {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify({ question }),
      });

      let payload = null;
      try {
        payload = await resp.json();
      } catch {
        payload = null;
      }

      if (!resp.ok) {
        const detail = formatApiError(payload, resp.status);
        showError(detail);
        if (resp.status === 401) {
          el.inviteSection.classList.remove("hidden");
          el.inviteInput.focus();
        }
        return;
      }

      renderResult({ ...payload, question });
      setHealthState("ready", `База готова · ${state.config.corpus_count || 26} НПА`);
    } catch {
      showError("Не удалось связаться с сервером. Проверьте подключение и повторите попытку.");
    } finally {
      stopLoading();
    }
  }

  async function sendFeedback(verdict, reasonTag = "", comment = "") {
    if (!state.currentQueryId) return;
    el.thumbUpBtn.disabled = true;
    el.thumbDownBtn.disabled = true;
    el.sendDislikeBtn.disabled = true;
    try {
      const resp = await fetch("/api/feedback", {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify({
          query_id: state.currentQueryId,
          verdict,
          reason_tag: reasonTag,
          comment,
        }),
      });
      if (!resp.ok) {
        showError("Не удалось сохранить оценку. Попробуйте ещё раз.");
        el.thumbUpBtn.disabled = false;
        el.thumbDownBtn.disabled = false;
        el.sendDislikeBtn.disabled = false;
        return;
      }
      el.dislikeForm.classList.add("hidden");
      el.feedbackThanks.textContent =
        verdict === 1
          ? "Спасибо за оценку!"
          : "Спасибо, замечание отправлено — разберём на следующем обновлении.";
      el.feedbackThanks.classList.remove("hidden");
    } catch {
      showError("Ошибка сети при отправке оценки.");
      el.thumbUpBtn.disabled = false;
      el.thumbDownBtn.disabled = false;
      el.sendDislikeBtn.disabled = false;
    }
  }

  function renderCorpusList() {
    el.corpusList.innerHTML = "";
    const filtered =
      state.corpusCategory === "ALL"
        ? state.corpus
        : state.corpus.filter((d) => d.category === state.corpusCategory);

    filtered.forEach((doc) => {
      const row = document.createElement("div");
      row.className = "corpus-row";

      const title = document.createElement("div");
      title.className = "corpus-title";
      title.textContent = doc.title;

      const meta = document.createElement("div");
      meta.className = "corpus-meta";

      const cat = document.createElement("span");
      cat.className = "cat-tag";
      cat.textContent = doc.category;

      const ed = document.createElement("span");
      ed.className = "edition-tag";
      ed.textContent = doc.edition;

      meta.appendChild(cat);
      meta.appendChild(ed);
      row.appendChild(title);
      row.appendChild(meta);
      el.corpusList.appendChild(row);
    });
  }

  async function openCorpusModal() {
    el.corpusModal.classList.remove("hidden");
    if (state.corpus.length === 0) {
      el.corpusModalSub.textContent = "Загружаем список документов…";
      try {
        const resp = await fetch("/api/corpus");
        if (resp.ok) {
          const data = await resp.json();
          state.corpus = data.documents || [];
          el.corpusModalSub.textContent = `Всего ${data.count} документов · снимок ${data.snapshot_id}`;
        } else {
          el.corpusModalSub.textContent = "Не удалось загрузить список документов.";
        }
      } catch {
        el.corpusModalSub.textContent = "Ошибка сети при загрузке списка.";
      }
    }
    renderCorpusList();
  }

  function closeCorpusModal() {
    el.corpusModal.classList.add("hidden");
  }

  // Event bindings
  el.inviteInput.addEventListener("input", () => {
    writeStorage(INVITE_STORAGE_KEY, getInviteCode());
  });

  el.questionInput.addEventListener("input", updateCounter);
  el.questionInput.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      submitQuestion();
    }
  });

  el.submitBtn.addEventListener("click", submitQuestion);

  el.copyAnswerBtn.addEventListener("click", async () => {
    if (!state.currentAnswerMarkdown) return;
    try {
      await navigator.clipboard.writeText(state.currentAnswerMarkdown);
      const prev = el.copyAnswerBtn.textContent;
      el.copyAnswerBtn.textContent = "Скопировано ✓";
      setTimeout(() => {
        el.copyAnswerBtn.textContent = prev;
      }, 1800);
    } catch {
      showError("Браузер не разрешил копирование в буфер обмена.");
    }
  });

  el.thumbUpBtn.addEventListener("click", () => sendFeedback(1));
  el.thumbDownBtn.addEventListener("click", () => {
    el.dislikeForm.classList.remove("hidden");
    el.sendDislikeBtn.disabled = false;
  });
  el.cancelDislikeBtn.addEventListener("click", () => {
    el.dislikeForm.classList.add("hidden");
  });

  document.querySelectorAll(".reason-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".reason-chip").forEach((c) => c.classList.remove("selected"));
      chip.classList.add("selected");
      state.selectedReason = chip.dataset.reason || "";
    });
  });

  el.sendDislikeBtn.addEventListener("click", () => {
    sendFeedback(-1, state.selectedReason, el.feedbackComment.value.trim());
  });

  el.openCorpusBtn.addEventListener("click", openCorpusModal);
  el.closeCorpusBtn.addEventListener("click", closeCorpusModal);
  el.corpusModal.addEventListener("click", (ev) => {
    if (ev.target === el.corpusModal) closeCorpusModal();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !el.corpusModal.classList.contains("hidden")) {
      closeCorpusModal();
    }
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.corpusCategory = btn.dataset.cat || "ALL";
      renderCorpusList();
    });
  });

  // Boot sequence
  updateCounter();
  loadConfig().then(() => warmupBackend());
  loadExamples();
})();
