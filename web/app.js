/* LedgerLM Scan — mobile web app.
 * Flow: camera photo -> on-device OCR (Tesseract.js) -> editable text -> POST /extract -> summary + history.
 * API base: same origin when served by the LedgerLM server (/app), otherwise the Hugging Face Space.
 * Override with ?api=https://your-host
 */
(() => {
  "use strict";

  const SPACE_URL = "https://troublemutuva-ledgerlm.hf.space";
  const qs = new URLSearchParams(location.search);
  const API = (qs.get("api") ?? (location.pathname.startsWith("/app") ? "" : SPACE_URL)).replace(/\/$/, "");
  const TESSERACT_SRC = "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js";
  const HISTORY_KEY = "ledgerlm.history.v1";

  const $ = (s) => document.querySelector(s);
  const views = ["home", "review", "result", "history"];

  const CATEGORY = {
    groceries: ["🛒", "Groceries"], restaurant: ["🍽️", "Restaurant"], fuel: ["⛽", "Fuel"],
    utilities: ["💡", "Utilities"], telecom: ["📶", "Telecom"], hardware: ["🔧", "Hardware"],
    pharmacy: ["💊", "Pharmacy"], electronics: ["💻", "Electronics"], travel: ["✈️", "Travel"],
    professional_services: ["💼", "Professional services"],
  };
  const DOC = { invoice: "Invoice", receipt: "Receipt", utility_bill: "Utility bill" };

  // ---------- helpers ----------
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const money = (n, cur = "MUR") => {
    const num = Number(n || 0);
    const sym = { MUR: "Rs ", USD: "$", EUR: "€" }[cur] ?? `${cur} `;
    return sym + num.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  };
  const niceDate = (iso) => {
    const d = new Date(`${iso}T00:00:00`);
    return isNaN(d) ? iso || "Unknown date" : d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
  };
  const cat = (c) => CATEGORY[c] ?? ["🧾", c || "Other"];
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const store = {
    get() { try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; } },
    set(list) { try { localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 200))); } catch { /* storage unavailable */ } },
  };

  function show(name) {
    views.forEach((v) => { $(`#view-${v}`).hidden = v !== name; });
    window.scrollTo({ top: 0 });
    if (name === "home") renderMonth();
    if (name === "history") renderHistory();
  }

  function busy(on, title = "Extracting…", sub = "The model runs on a free CPU, so this takes 15–40 s.") {
    $("#busy").hidden = !on;
    $("#busy-title").textContent = title;
    $("#busy-sub").textContent = sub;
  }

  function setStatus(kind, text) {
    const el = $("#status");
    el.className = `pill pill-${kind}`;
    el.textContent = `● ${text}`;
  }

  async function fetchJSON(url, opts = {}, timeoutMs = 20000) {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const r = await fetch(url, { ...opts, signal: ctrl.signal });
      const body = await r.json().catch(() => ({}));
      return { ok: r.ok, status: r.status, body };
    } finally { clearTimeout(t); }
  }

  // ---------- model status / wake-up ----------
  async function checkHealth() {
    try {
      const { ok, body } = await fetchJSON(`${API}/health`, {}, 15000);
      if (ok && body.model_loaded) { setStatus("ok", "Model ready"); return "ready"; }
      if (ok && body.load_error) { setStatus("bad", "Model error"); return "error"; }
      if (ok) { setStatus("warn", "Loading model"); return "loading"; }
    } catch { /* fallthrough */ }
    setStatus("warn", "Waking up");
    return "asleep";
  }

  async function ensureReady() {
    const start = Date.now();
    for (;;) {
      const s = await checkHealth();
      if (s === "ready") return;
      if (s === "error") throw new Error("The model failed to load on the server. Check the Space logs.");
      const secs = Math.round((Date.now() - start) / 1000);
      if (secs > 300) throw new Error("The server is taking too long to wake up. Try again in a minute.");
      busy(true, "Waking up the model…", `Free servers sleep when idle. ${secs}s elapsed (usually under 2 min).`);
      await sleep(5000);
    }
  }

  // ---------- image preprocessing + OCR ----------
  async function loadImage(file) {
    if ("createImageBitmap" in window) {
      try { return await createImageBitmap(file, { imageOrientation: "from-image" }); } catch { /* fallback */ }
    }
    return new Promise((res, rej) => {
      const img = new Image();
      img.onload = () => res(img);
      img.onerror = rej;
      img.src = URL.createObjectURL(file);
    });
  }

  // Downscale, greyscale and stretch contrast: helps OCR a lot on phone photos.
  async function preprocess(file) {
    const img = await loadImage(file);
    const max = 1800;
    const scale = Math.min(1, max / Math.max(img.width, img.height));
    const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    const data = ctx.getImageData(0, 0, w, h);
    const px = data.data;
    let lo = 255, hi = 0;
    for (let i = 0; i < px.length; i += 4) {
      const g = (px[i] * 0.299 + px[i + 1] * 0.587 + px[i + 2] * 0.114) | 0;
      px[i] = g;
      if (g < lo) lo = g;
      if (g > hi) hi = g;
    }
    const span = Math.max(1, hi - lo);
    for (let i = 0; i < px.length; i += 4) {
      const v = ((px[i] - lo) * 255 / span) | 0;
      px[i] = px[i + 1] = px[i + 2] = v;
    }
    ctx.putImageData(data, 0, 0);
    return c;
  }

  let tesseractLoading;
  function loadTesseract() {
    if (window.Tesseract) return Promise.resolve();
    tesseractLoading ??= new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = TESSERACT_SRC;
      s.onload = res;
      s.onerror = () => rej(new Error("Could not load the OCR engine. Check your internet connection."));
      document.head.appendChild(s);
    });
    return tesseractLoading;
  }

  async function runOCR(file) {
    const prog = $("#ocr-progress");
    prog.hidden = false;
    const label = $("#ocr-label"), pct = $("#ocr-pct"), bar = $("#ocr-bar");
    const step = (text, p) => { label.textContent = text; pct.textContent = `${Math.round(p * 100)}%`; bar.style.width = `${p * 100}%`; };
    step("Loading OCR engine…", 0.02);
    await loadTesseract();
    step("Enhancing photo…", 0.05);
    const canvas = await preprocess(file);
    const { data } = await window.Tesseract.recognize(canvas, "eng", {
      logger: (m) => {
        if (m.status === "recognizing text") step("Reading text…", 0.1 + m.progress * 0.9);
        else if (m.status) step(m.status.replace(/^\w/, (c) => c.toUpperCase()) + "…", 0.08);
      },
    });
    step("Done", 1);
    return (data.text || "").replace(/\n{3,}/g, "\n\n").trim();
  }

  // ---------- flows ----------
  async function onPhoto(file) {
    if (!file) return;
    show("review");
    $("#review-msg").textContent = "";
    $("#text").value = "";
    $("#btn-extract").disabled = true;
    const prev = $("#preview");
    prev.src = URL.createObjectURL(file);
    prev.hidden = false;
    try {
      const text = await runOCR(file);
      $("#text").value = text;
      if (text.length < 20) $("#review-msg").textContent = "Couldn't read much text. Retake the photo closer and in better light, or type it in.";
    } catch (e) {
      $("#review-msg").textContent = e.message || "OCR failed.";
    }
    $("#btn-extract").disabled = $("#text").value.trim().length < 20;
  }

  function onPaste() {
    show("review");
    $("#preview").hidden = true;
    $("#ocr-progress").hidden = true;
    $("#review-msg").textContent = "";
    $("#text").value = "";
    $("#btn-extract").disabled = true;
    $("#text").focus();
  }

  async function onExtract() {
    const text = $("#text").value.trim();
    if (text.length < 20) return;
    $("#review-msg").textContent = "";
    try {
      await ensureReady();
      busy(true);
      const { ok, status, body } = await fetchJSON(`${API}/extract`, {
        method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text }),
      }, 180000);
      if (!ok) {
        const detail = typeof body.detail === "string" ? body.detail : `Request failed (${status}).`;
        throw new Error(status === 422 ? `The model couldn't produce a valid result: ${detail}` : detail);
      }
      const entry = { id: Date.now(), at: new Date().toISOString(), data: body.data, latency_ms: body.latency_ms,
                      tokens: body.prompt_tokens + body.completion_tokens, text };
      store.set([entry, ...store.get()]);
      renderResult(entry);
      show("result");
    } catch (e) {
      $("#review-msg").textContent = e.name === "AbortError" ? "Timed out. The server is busy, please try again." : (e.message || "Something went wrong.");
    } finally {
      busy(false);
    }
  }

  // ---------- rendering ----------
  function sentence(d) {
    const [, label] = cat(d.category);
    const n = (d.line_items || []).length;
    let s = `You spent ${money(d.total, d.currency)} at ${d.vendor} on ${niceDate(d.date)}: ${label.toLowerCase()}`;
    s += n ? `, ${n} item${n > 1 ? "s" : ""}` : "";
    s += d.vat > 0 ? `, including ${money(d.vat, d.currency)} VAT.` : ", no VAT charged.";
    return s;
  }

  function renderResult(entry) {
    const d = entry.data;
    const [emoji, label] = cat(d.category);
    const items = (d.line_items || []).map((it) => `
      <tr><td>${esc(it.description)}<div class="sub">${esc(it.quantity)} × ${esc(money(it.unit_price, d.currency))}</div></td>
          <td class="num">${esc(money(it.amount, d.currency))}</td></tr>`).join("");
    $("#result").innerHTML = `
      <div class="summary">
        <div class="vendor">${esc(d.vendor)}</div>
        <div class="date">${esc(DOC[d.doc_type] || d.doc_type)} · ${esc(niceDate(d.date))}</div>
        <div class="total">${esc(money(d.total, d.currency))}</div>
        <div class="sentence">${esc(sentence(d))}</div>
        <span class="chip">${emoji} ${esc(label)}</span>
      </div>
      <div class="card">
        <div class="card-head"><h2>Items</h2></div>
        ${items ? `<table class="items">${items}</table>` : `<p class="muted">No line items found.</p>`}
      </div>
      <div class="card">
        <dl class="kv">
          <dt>Subtotal</dt><dd>${esc(money(d.subtotal, d.currency))}</dd>
          <dt>VAT</dt><dd>${esc(money(d.vat, d.currency))}</dd>
          <dt><b>Total</b></dt><dd><b>${esc(money(d.total, d.currency))}</b></dd>
          <dt>Document no.</dt><dd>${esc(d.document_number ?? "—")}</dd>
          <dt>BRN</dt><dd>${esc(d.vendor_brn ?? "—")}</dd>
          <dt>VAT reg.</dt><dd>${esc(d.vat_number ?? "—")}</dd>
          <dt>Currency</dt><dd>${esc(d.currency)}</dd>
        </dl>
      </div>
      <div class="card">
        <details><summary>Raw JSON</summary><pre>${esc(JSON.stringify(d, null, 2))}</pre></details>
      </div>
      <p class="meta">Extracted in ${(entry.latency_ms / 1000).toFixed(1)} s · ${entry.tokens} tokens · validated (subtotal + VAT = total)</p>`;
  }

  function monthTotals(list) {
    const now = new Date();
    const key = `${now.getFullYear()}-${now.getMonth()}`;
    const byCur = {};
    for (const e of list) {
      const t = new Date(e.at);
      if (`${t.getFullYear()}-${t.getMonth()}` !== key) continue;
      const cur = e.data.currency;
      byCur[cur] ??= { total: 0, count: 0, cats: {} };
      byCur[cur].total += Number(e.data.total) || 0;
      byCur[cur].count += 1;
      byCur[cur].cats[e.data.category] = (byCur[cur].cats[e.data.category] || 0) + (Number(e.data.total) || 0);
    }
    return byCur;
  }

  function renderMonth() {
    const byCur = monthTotals(store.get());
    const curs = Object.keys(byCur);
    if (!curs.length) { $("#month-summary").innerHTML = `<span class="muted">No receipts scanned this month yet.</span>`; return; }
    $("#month-summary").innerHTML = curs.map((cur) => {
      const m = byCur[cur];
      const rows = Object.entries(m.cats).sort((a, b) => b[1] - a[1]).map(([c, v]) => {
        const [emoji, label] = cat(c);
        return `<div class="cat-row"><span>${emoji} ${esc(label)}</span><b>${esc(money(v, cur))}</b></div>`;
      }).join("");
      return `<div class="month-total">${esc(money(m.total, cur))}</div>
              <div class="muted" style="font-size:.85rem;margin-bottom:6px">${m.count} receipt${m.count > 1 ? "s" : ""}</div>${rows}`;
    }).join("<hr style='border:0;border-top:1px solid var(--line);margin:12px 0'>");
  }

  function renderHistory() {
    const list = store.get();
    $("#history-list").innerHTML = list.length ? `<div class="card">${list.map((e) => {
      const [emoji] = cat(e.data.category);
      return `<div class="hist-item" data-id="${e.id}">
        <div><div class="v">${emoji} ${esc(e.data.vendor)}</div><div class="d">${esc(niceDate(e.data.date))}</div></div>
        <div class="t">${esc(money(e.data.total, e.data.currency))}</div></div>`;
    }).join("")}</div>` : `<p class="muted">Nothing here yet. Scan your first receipt!</p>`;
    $("#btn-clear").hidden = !list.length;
  }

  // ---------- wire up ----------
  $("#cam").addEventListener("change", (e) => { onPhoto(e.target.files[0]); e.target.value = ""; });
  $("#gallery").addEventListener("change", (e) => { onPhoto(e.target.files[0]); e.target.value = ""; });
  $("#btn-paste").addEventListener("click", onPaste);
  $("#btn-extract").addEventListener("click", onExtract);
  $("#btn-history").addEventListener("click", () => show("history"));
  $("#text").addEventListener("input", () => { $("#btn-extract").disabled = $("#text").value.trim().length < 20; });
  document.querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => show(b.dataset.go)));
  $("#history-list").addEventListener("click", (e) => {
    const row = e.target.closest(".hist-item");
    if (!row) return;
    const entry = store.get().find((x) => String(x.id) === row.dataset.id);
    if (entry) { renderResult(entry); show("result"); }
  });
  $("#btn-clear").addEventListener("click", () => {
    if (confirm("Delete all scanned receipts from this phone?")) { store.set([]); renderHistory(); }
  });
  $("#api-docs").href = `${API || location.origin}/docs`;

  show("home");
  checkHealth();

  if ("serviceWorker" in navigator && location.protocol === "https:") {
    navigator.serviceWorker.register("sw.js").catch(() => {});
  }
})();
