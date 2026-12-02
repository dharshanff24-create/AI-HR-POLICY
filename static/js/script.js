/* ==========================================================================
   AI HR Policy Assistant - Frontend Application Logic (Task ID: AI-RH-010)
   ========================================================================== */

(() => {
  "use strict";

  const I18N = {
    en: {
      nav_chat: "HR Chatbot",
      nav_policies: "Policy Hub & Upload",
      nav_admin: "Admin Analytics",
      chat_history: "Chat History",
      sample_badge: "Sample internship policy data only. Not verified real-world company policies.",
      header_title: "AI HR Policy Assistant",
      header_subtitle: "NLP-powered policy retrieval using NLTK, TF-IDF & Cosine Similarity",
      clear_chat: "Clear Chat",
      disclaimer_text: "Sample Internship Policy Data (Data Alcott Systems — AI-RH-010). Uploaded documents are marked unverified.",
      send_btn: "Send",
      placeholder: "Ask about leave, working hours, benefits, code of conduct...",
      welcome:
        "Hello! I am your AI HR Policy Assistant (Sample Internship Policy Data). Ask me anything about Leave Policy, Working Hours, Code of Conduct, Benefits & Compensation, Grievance Redressal, or Performance Reviews.",
      suggestions: [
        "How many leaves do I get?",
        "What is my sick leave allowance?",
        "What is the WFH policy?",
        "Tell me about health insurance and PF",
        "How do I file a formal grievance?",
        "When are performance reviews conducted?"
      ]
    },
    ta: {
      nav_chat: "HR உரையாடல்",
      nav_policies: "கொள்கை & பதிவேற்றம்",
      nav_admin: "நிர்வாக பகுப்பாய்வு",
      chat_history: "உரையாடல் வரலாறு",
      sample_badge: "மாதிரி பயிற்சி கொள்கை தரவு மட்டுமே. உண்மையான நிறுவன கொள்கை அல்ல.",
      header_title: "AI HR கொள்கை உதவியாளர்",
      header_subtitle: "NLTK, TF-IDF மற்றும் Cosine Similarity மூலம் இயக்கப்படும் NLP உதவியாளர்",
      clear_chat: "அரட்டையை அழி",
      disclaimer_text: "மாதிரி பயிற்சி கொள்கை தரவு (Data Alcott Systems — AI-RH-010). பதிவேற்றப்பட்ட ஆவணங்கள் சரிபார்க்கப்படாதவை.",
      send_btn: "அனுப்பு",
      placeholder: "விடுப்பு, பணி நேரம், நன்மைகள், நடத்தை விதிகள் பற்றி கேளுங்கள்...",
      welcome:
        "வணக்கம்! நான் உங்கள் AI HR கொள்கை உதவியாளர் (மாதிரி பயிற்சி கொள்கை தரவு). விடுப்புக் கொள்கை, பணி நேரம், நடத்தை விதிகள், நன்மைகள், குறை தீர்ப்பு அல்லது செயல்திறன் மதிப்பாய்வு பற்றி கேளுங்கள்.",
      suggestions: [
        "How many leaves do I get?",
        "What is my sick leave allowance?",
        "What is the WFH policy?",
        "Tell me about health insurance and PF",
        "How do I file a formal grievance?",
        "When are performance reviews conducted?"
      ]
    }
  };

  // Shared Mobile Sidebar Toggle
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const mobileMenuBtn = document.getElementById("mobileMenuBtn");

  if (mobileMenuBtn && sidebar && backdrop) {
    mobileMenuBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("open");
    });
    backdrop.addEventListener("click", () => {
      sidebar.classList.remove("open");
      backdrop.classList.remove("open");
    });
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str ?? "";
    return div.innerHTML;
  }

  function formatTime(isoString) {
    try {
      const date = isoString ? new Date(isoString) : new Date();
      return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    } catch {
      return "";
    }
  }

  const page = document.body.dataset.page;

  // ========================================================================
  // PAGE 1: CHATBOT INTERFACE
  // ========================================================================
  if (page === "chat") {
    let currentLang = "en";
    let currentConversationId = null;

    const chatMessages = document.getElementById("chatMessages");
    const chatForm = document.getElementById("chatForm");
    const chatInput = document.getElementById("chatInput");
    const sendBtn = document.getElementById("sendBtn");
    const clearChatBtn = document.getElementById("clearChatBtn");
    const newChatBtn = document.getElementById("newChatBtn");
    const historyList = document.getElementById("historyList");
    const suggestionsBar = document.getElementById("suggestionsBar");
    const langButtons = document.querySelectorAll(".lang-btn");

    const BOT_SVG = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="8" width="18" height="12" rx="3"/><path d="M12 2v6"/><circle cx="9" cy="14" r="1.5" fill="currentColor"/><circle cx="15" cy="14" r="1.5" fill="currentColor"/></svg>`;
    const USER_SVG = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>`;

    function applyLanguage(lang) {
      currentLang = lang;
      const dict = I18N[lang] || I18N.en;
      document.querySelectorAll("[data-i18n]").forEach((el) => {
        const key = el.getAttribute("data-i18n");
        if (dict[key]) el.textContent = dict[key];
      });
      chatInput.placeholder = dict.placeholder;
      langButtons.forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.lang === lang);
      });
      renderSuggestions();
    }

    function renderSuggestions() {
      const suggestions = (I18N[currentLang] || I18N.en).suggestions;
      suggestionsBar.innerHTML = "";
      suggestions.forEach((q) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "suggestion-chip";
        btn.textContent = q;
        btn.addEventListener("click", () => {
          chatInput.value = q;
          sendMessage(q);
        });
        suggestionsBar.appendChild(btn);
      });
    }

    function appendMessage({
      sender,
      text,
      timestamp,
      interactionId = null,
      intent = null,
      similarity = null,
      category = null,
      isFallback = false,
      nlpTrace = null
    }) {
      const row = document.createElement("div");
      row.className = `message-row ${sender}`;

      const avatar = document.createElement("div");
      avatar.className = `avatar ${sender}`;
      avatar.innerHTML = sender === "bot" ? BOT_SVG : USER_SVG;

      const wrap = document.createElement("div");
      wrap.className = "message-bubble-wrap";

      const bubble = document.createElement("div");
      bubble.className = "message-bubble";
      bubble.textContent = text;
      wrap.appendChild(bubble);

      const meta = document.createElement("div");
      meta.className = "message-meta";

      const timeSpan = document.createElement("span");
      timeSpan.textContent = formatTime(timestamp);
      meta.appendChild(timeSpan);

      if (sender === "bot" && intent) {
        const pill = document.createElement("span");
        pill.className = `nlp-pill ${isFallback ? "fallback" : ""}`;
        const simPct = similarity !== null ? ` • ${Math.round(similarity * 100)}% match` : "";
        pill.textContent = `${category || intent}${simPct}`;
        meta.appendChild(pill);
      }

      if (sender === "bot" && interactionId) {
        const fbWrap = document.createElement("span");
        fbWrap.className = "feedback-actions";

        const upBtn = document.createElement("button");
        upBtn.type = "button";
        upBtn.className = "fb-btn";
        upBtn.textContent = "👍 Helpful";
        upBtn.addEventListener("click", () => submitFeedback(interactionId, "helpful", upBtn, downBtn));

        const downBtn = document.createElement("button");
        downBtn.type = "button";
        downBtn.className = "fb-btn";
        downBtn.textContent = "👎 Not Helpful";
        downBtn.addEventListener("click", () => submitFeedback(interactionId, "not_helpful", upBtn, downBtn));

        fbWrap.appendChild(upBtn);
        fbWrap.appendChild(downBtn);
        meta.appendChild(fbWrap);
      }

      if (sender === "bot" && nlpTrace) {
        const traceToggle = document.createElement("button");
        traceToggle.type = "button";
        traceToggle.className = "nlp-trace-toggle";
        traceToggle.textContent = "NLP Pipeline ▾";

        const traceBox = document.createElement("div");
        traceBox.className = "nlp-trace-box";
        traceBox.innerHTML = `
          <div><strong>Lowercase:</strong> ${escapeHtml(nlpTrace.lowercase)}</div>
          <div><strong>Tokens:</strong> [${(nlpTrace.tokens || []).map(escapeHtml).join(", ")}]</div>
          <div><strong>Lemmatized:</strong> [${(nlpTrace.lemmatized_tokens || []).map(escapeHtml).join(", ")}]</div>
        `;
        traceToggle.addEventListener("click", () => {
          traceBox.classList.toggle("open");
        });
        meta.appendChild(traceToggle);
        wrap.appendChild(meta);
        wrap.appendChild(traceBox);
      } else {
        wrap.appendChild(meta);
      }

      row.appendChild(avatar);
      row.appendChild(wrap);
      chatMessages.appendChild(row);
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function showTypingIndicator() {
      const row = document.createElement("div");
      row.className = "message-row bot";
      row.id = "typingRow";

      const avatar = document.createElement("div");
      avatar.className = "avatar bot";
      avatar.innerHTML = BOT_SVG;

      const indicator = document.createElement("div");
      indicator.className = "typing-indicator";
      indicator.innerHTML = `<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>`;

      row.appendChild(avatar);
      row.appendChild(indicator);
      chatMessages.appendChild(row);
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function hideTypingIndicator() {
      const row = document.getElementById("typingRow");
      if (row) row.remove();
    }

    async function submitFeedback(interactionId, rating, upBtn, downBtn) {
      try {
        const res = await fetch("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ interaction_id: interactionId, rating })
        });
        if (res.ok) {
          upBtn.classList.toggle("active-helpful", rating === "helpful");
          downBtn.classList.toggle("active-not-helpful", rating === "not_helpful");
        }
      } catch (err) {
        console.error("Feedback error:", err);
      }
    }

    async function sendMessage(text) {
      const trimmed = (text || "").trim();
      if (!trimmed) return;

      appendMessage({ sender: "user", text: trimmed, timestamp: new Date().toISOString() });
      chatInput.value = "";
      sendBtn.disabled = true;
      showTypingIndicator();

      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: trimmed,
            conversation_id: currentConversationId,
            language: currentLang
          })
        });
        const data = await res.json();
        hideTypingIndicator();

        if (!res.ok) {
          appendMessage({
            sender: "bot",
            text: data.reply || data.error || "Unable to process your request.",
            timestamp: new Date().toISOString(),
            isFallback: true
          });
        } else {
          currentConversationId = data.conversation_id;
          appendMessage({
            sender: "bot",
            text: data.reply,
            timestamp: data.timestamp,
            interactionId: data.interaction_id,
            intent: data.intent,
            similarity: data.similarity_score,
            category: data.category,
            isFallback: data.is_fallback,
            nlpTrace: data.nlp_trace
          });
          loadHistory();
        }
      } catch (err) {
        hideTypingIndicator();
        appendMessage({
          sender: "bot",
          text: "Network error communicating with the HR Assistant server.",
          timestamp: new Date().toISOString(),
          isFallback: true
        });
      } finally {
        sendBtn.disabled = false;
        chatInput.focus();
      }
    }

    async function loadHistory() {
      try {
        const res = await fetch("/api/history");
        const data = await res.json();
        const convs = data.conversations || [];
        historyList.innerHTML = "";

        if (convs.length === 0) {
          historyList.innerHTML = `<div style="padding: 8px 10px; font-size: 0.78rem; color: var(--slate-400);">No previous chats yet.</div>`;
          return;
        }

        convs.forEach((conv) => {
          const item = document.createElement("div");
          item.className = `history-item ${conv.id === currentConversationId ? "active" : ""}`;

          const titleSpan = document.createElement("span");
          titleSpan.className = "history-title";
          titleSpan.textContent = conv.title || "Conversation";
          titleSpan.addEventListener("click", () => loadConversation(conv.id));

          const delBtn = document.createElement("button");
          delBtn.type = "button";
          delBtn.className = "history-delete";
          delBtn.title = "Delete conversation";
          delBtn.textContent = "✕";
          delBtn.addEventListener("click", async (e) => {
            e.stopPropagation();
            await fetch(`/api/history/${conv.id}`, { method: "DELETE" });
            if (currentConversationId === conv.id) {
              startNewChat();
            } else {
              loadHistory();
            }
          });

          item.appendChild(titleSpan);
          item.appendChild(delBtn);
          historyList.appendChild(item);
        });
      } catch (err) {
        console.error("Failed to load history:", err);
      }
    }

    async function loadConversation(convId) {
      try {
        const res = await fetch(`/api/history/${convId}`);
        if (!res.ok) return;
        const data = await res.json();
        const conv = data.conversation;
        currentConversationId = conv.id;
        chatMessages.innerHTML = "";
        (conv.messages || []).forEach((msg) => {
          appendMessage({
            sender: msg.sender,
            text: msg.text,
            timestamp: msg.timestamp,
            interactionId: msg.interaction_id,
            intent: msg.intent,
            similarity: msg.similarity_score,
            category: msg.category,
            isFallback: msg.is_fallback
          });
        });
        loadHistory();
      } catch (err) {
        console.error("Error loading conversation:", err);
      }
    }

    function startNewChat() {
      currentConversationId = null;
      chatMessages.innerHTML = "";
      appendMessage({
        sender: "bot",
        text: (I18N[currentLang] || I18N.en).welcome,
        timestamp: new Date().toISOString()
      });
      loadHistory();
    }

    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage(chatInput.value);
    });

    clearChatBtn.addEventListener("click", startNewChat);
    newChatBtn.addEventListener("click", startNewChat);

    langButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        applyLanguage(btn.dataset.lang);
      });
    });

    applyLanguage("en");
    startNewChat();
  }

  // ========================================================================
  // PAGE 2: POLICY HUB & DOCUMENT UPLOAD
  // ========================================================================
  if (page === "dashboard") {
    let allPolicies = [];
    const policyGrid = document.getElementById("policyGrid");
    const policyCount = document.getElementById("policyCount");
    const filterCategory = document.getElementById("filterCategory");
    const addPolicyForm = document.getElementById("addPolicyForm");
    const policyFormStatus = document.getElementById("policyFormStatus");
    const uploadForm = document.getElementById("uploadForm");
    const uploadStatus = document.getElementById("uploadStatus");
    const uploadedDocsList = document.getElementById("uploadedDocsList");

    function renderPolicies() {
      const selected = filterCategory.value;
      const filtered =
        selected === "ALL"
          ? allPolicies
          : allPolicies.filter((p) => p.category === selected);

      policyCount.textContent = filtered.length;
      policyGrid.innerHTML = "";

      filtered.forEach((p) => {
        const card = document.createElement("div");
        card.className = "policy-card";
        card.innerHTML = `
          <span class="policy-cat-badge">${escapeHtml(p.category)}</span>
          <h4>${escapeHtml(p.title)}</h4>
          <p>${escapeHtml(p.answer)}</p>
          <div class="policy-card-actions">
            <button type="button" class="btn-danger-sm" data-id="${escapeHtml(p.id)}">Delete</button>
          </div>
        `;
        card.querySelector("button").addEventListener("click", async () => {
          const res = await fetch(`/api/policies/${p.id}`, { method: "DELETE" });
          if (res.ok) loadPolicies();
        });
        policyGrid.appendChild(card);
      });
    }

    async function loadPolicies() {
      const res = await fetch("/api/policies");
      const data = await res.json();
      allPolicies = data.policies || [];
      renderPolicies();
    }

    async function loadUploadedDocs() {
      const res = await fetch("/api/documents");
      const data = await res.json();
      const docs = data.documents || [];
      uploadedDocsList.innerHTML = "";
      if (docs.length === 0) {
        uploadedDocsList.innerHTML = `<span style="font-size: 0.8rem; color: var(--slate-500);">No documents uploaded yet.</span>`;
        return;
      }
      docs.forEach((doc) => {
        const row = document.createElement("div");
        row.style.cssText = "display:flex; justify-content:space-between; align-items:center; padding:8px 10px; background:var(--slate-50); border:1px solid var(--slate-200); border-radius:8px; font-size:0.8rem;";
        row.innerHTML = `
          <div>
            <strong>${escapeHtml(doc.filename)}</strong>
            <span style="color:var(--slate-500);"> (${doc.chunk_count} sections • Unverified)</span>
          </div>
          <button type="button" class="btn-danger-sm">Remove</button>
        `;
        row.querySelector("button").addEventListener("click", async () => {
          await fetch(`/api/documents/${doc.id}`, { method: "DELETE" });
          loadUploadedDocs();
        });
        uploadedDocsList.appendChild(row);
      });
    }

    filterCategory.addEventListener("change", renderPolicies);

    addPolicyForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      policyFormStatus.textContent = "Saving...";
      const res = await fetch("/api/policies", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: document.getElementById("policyTitle").value,
          category: document.getElementById("policyCategory").value,
          sample_questions: document.getElementById("policyQuestions").value,
          answer: document.getElementById("policyAnswer").value
        })
      });
      const data = await res.json();
      if (res.ok) {
        policyFormStatus.style.color = "var(--success)";
        policyFormStatus.textContent = "Policy added and NLP model retrained!";
        addPolicyForm.reset();
        loadPolicies();
      } else {
        policyFormStatus.style.color = "var(--danger)";
        policyFormStatus.textContent = data.error || "Failed to save policy.";
      }
    });

    uploadForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fileInput = document.getElementById("docFile");
      if (!fileInput.files.length) return;
      uploadStatus.style.color = "var(--slate-600)";
      uploadStatus.textContent = "Uploading and indexing...";

      const formData = new FormData();
      formData.append("file", fileInput.files[0]);

      const res = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData
      });
      const data = await res.json();
      if (res.ok) {
        uploadStatus.style.color = "var(--success)";
        uploadStatus.textContent = `Indexed '${data.document.filename}' (${data.document.chunk_count} sections).`;
        uploadForm.reset();
        loadUploadedDocs();
      } else {
        uploadStatus.style.color = "var(--danger)";
        uploadStatus.textContent = data.error || "Upload failed.";
      }
    });

    loadPolicies();
    loadUploadedDocs();
  }

  // ========================================================================
  // PAGE 3: ADMIN ANALYTICS DASHBOARD
  // ========================================================================
  if (page === "admin") {
    const refreshBtn = document.getElementById("refreshAnalyticsBtn");

    async function loadAnalytics() {
      try {
        const res = await fetch("/api/analytics");
        const data = await res.json();

        document.getElementById("kpiTotalQueries").textContent = data.total_queries ?? 0;
        document.getElementById("kpiTotalConversations").textContent = data.total_conversations ?? 0;
        document.getElementById("kpiAvgSimilarity").textContent = (data.average_similarity ?? 0).toFixed(2);

        const fb = data.feedback_stats || {};
        document.getElementById("kpiSatisfaction").textContent = `${fb.satisfaction_rate ?? 0}%`;
        document.getElementById("kpiFeedbackCounts").textContent =
          `${fb.helpful ?? 0} helpful / ${fb.not_helpful ?? 0} not helpful`;

        // Top Policies
        const topList = document.getElementById("topPoliciesList");
        const topPolicies = data.top_policies || [];
        if (topPolicies.length === 0) {
          topList.innerHTML = `<p style="font-size:0.85rem; color:var(--slate-500);">No policy matches recorded yet.</p>`;
        } else {
          const maxCount = Math.max(...topPolicies.map((p) => p.count), 1);
          topList.innerHTML = topPolicies
            .map(
              (p) => `
              <div class="stat-row">
                <div class="stat-row-top">
                  <span>${escapeHtml(p.title)}</span>
                  <span>${p.count}</span>
                </div>
                <div class="progress-track">
                  <div class="progress-fill" style="width:${Math.round((p.count / maxCount) * 100)}%"></div>
                </div>
              </div>
            `
            )
            .join("");
        }

        // Intent Stats
        const intentList = document.getElementById("intentStatsList");
        const intents = data.intent_stats || [];
        if (intents.length === 0) {
          intentList.innerHTML = `<p style="font-size:0.85rem; color:var(--slate-500);">No intent data recorded yet.</p>`;
        } else {
          intentList.innerHTML = intents
            .map(
              (item) => `
              <div class="stat-row">
                <div class="stat-row-top">
                  <span>${escapeHtml(item.intent)}</span>
                  <span>${item.count} (${item.percentage}%)</span>
                </div>
                <div class="progress-track">
                  <div class="progress-fill" style="width:${item.percentage}%"></div>
                </div>
              </div>
            `
            )
            .join("");
        }

        // Recent Interactions
        const tbody = document.getElementById("recentInteractionsBody");
        const recent = data.recent_interactions || [];
        if (recent.length === 0) {
          tbody.innerHTML = `<tr><td colspan="6" style="color:var(--slate-500);">No interactions recorded yet.</td></tr>`;
        } else {
          tbody.innerHTML = recent
            .map((r) => {
              const fbText =
                r.feedback === "helpful"
                  ? "👍 Helpful"
                  : r.feedback === "not_helpful"
                  ? "👎 Not Helpful"
                  : "—";
              return `
                <tr>
                  <td>${formatTime(r.timestamp)}</td>
                  <td>${escapeHtml(r.user_message)}</td>
                  <td><span class="nlp-pill">${escapeHtml(r.intent)}</span></td>
                  <td>${escapeHtml(r.matched_policy_title || "Fallback")}</td>
                  <td>${Math.round((r.similarity_score || 0) * 100)}%</td>
                  <td>${fbText}</td>
                </tr>
              `;
            })
            .join("");
        }
      } catch (err) {
        console.error("Analytics load error:", err);
      }
    }

    if (refreshBtn) refreshBtn.addEventListener("click", loadAnalytics);
    loadAnalytics();
  }
})();
