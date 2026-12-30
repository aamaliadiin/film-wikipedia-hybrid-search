const $ = (selector, root = document) => root.querySelector(selector);
const DATA = window.__DATA__;

const METHODS = [
  { key: "semantic", short: "Semantic", color: "#35e0ee", unit: "cosine", how: "Potongan teks yang paling mirip dengan query" },
  { key: "bm25", short: "BM25", color: "#ff9f43", unit: "skor BM25", how: "Kalimat dengan kata kunci terbanyak" },
  { key: "hybrid", short: "Hybrid", color: "#ff5c9e", unit: "skor RRF", how: "Potongan teks yang paling mirip dengan query" },
];
const METHOD = Object.fromEntries(METHODS.map((m) => [m.key, m]));

const PALETTE = {
  drama: ["#27408b", "#f4d35e", "#ee964b"],
  komedi: ["#f9c22e", "#e4412b", "#151210"],
  aksi: ["#e4412b", "#151210", "#f4e9d0"],
  horor: ["#1b1530", "#8e44ad", "#e8e2d0"],
  animasi: ["#2ec4b6", "#ff9f1c", "#fdfcdc"],
  dokumenter: ["#6b705c", "#ddbea9", "#ffe8d6"],
  anime: ["#ff8fab", "#023e8a", "#fff0f3"],
  lain: ["#8d99ae", "#2b2d42", "#edf2f4"],
};

const EVAL_METHODS = [
  { key: "TF-IDF", label: "TF-IDF", color: "#8a94b0" },
  { key: "VSM (Cosine)", label: "VSM", color: "#aab4d0" },
  { key: "BM25", label: "BM25", color: METHOD.bm25.color },
  { key: "Semantic (E5)", label: "Semantic", color: METHOD.semantic.color },
  { key: "Hybrid RRF (BM25 + Semantic)", label: "Hybrid RRF", color: METHOD.hybrid.color },
];
const METRICS = ["P@5", "P@10", "R@5", "R@10", "MRR", "MAP@10"];

const S = {
  docs: DATA.docs || [], info: DATA.info || {}, result: DATA.result || null, evalRows: DATA.evalRows || [],
  gt: DATA.gt ? new Set(DATA.gt) : null, gtQuery: DATA.gtQuery || null, wallEl: [],
  active: "semantic", topn: 5, items: [], cur: 0, stageOpen: !!DATA.result, selected: -1, genre: null, marks: new Map(),
  ev: { group: "all", metric: "P@5" },
};
if (S.result && !S.result.available.semantic) S.active = "bm25";

const esc = (text) => String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = (value, digits = 4) => Number(value).toFixed(digits);

function hash(text) {
  let h = 2166136261;
  for (const c of text) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

function prepareDocs() {
  S.docs.forEach((d) => {
    const first = (d.genres[0] || "").toLowerCase();
    d.g = PALETTE[first] ? first : "lain";
    const h = hash(d.id);
    const [bg, a, b] = PALETTE[d.g];
    d.pal = h & 8 ? [bg, b, a] : [bg, a, b];
    d.shape = h % 5;
    d.color = d.pal[1];
  });
}

function thumb(url, w) {
  let m = url.match(/^https:\/\/thumb\.wikimedia\.org\/(.+\/)\d+px-([^?]+)(\?.*)?$/);
  if (m) return `https://thumb.wikimedia.org/${m[1]}${w}px-${m[2]}${m[3] || ""}`;
  m = url.match(/^https:\/\/upload\.wikimedia\.org\/wikipedia\/(\w+)\/(\w\/\w\w)\/([^?]+\.(?:jpe?g|png|gif))(\?.*)?$/i);
  if (m) return `https://thumb.wikimedia.org/wikipedia/${m[1]}/thumb/${m[2]}/${m[3]}/${w}px-${m[3]}${m[4] || ""}`;
  return url;
}

function img(d, w) {
  if (!d.poster) return "";
  return `<img src="${esc(thumb(d.poster, w || 120))}" data-orig="${esc(d.poster)}" alt="" loading="lazy" decoding="async" referrerpolicy="no-referrer" onload="imgLoaded()" onerror="imgFail(this)">`;
}

let imgOk = 0;
let failed = [];
let refadeTimer = 0;

function imgLoaded() {
  imgOk += 1;
  if (imgOk === 5) dropFailed();
}

function imgFail(el) {
  if (!el.dataset.tried && el.dataset.orig && el.src !== el.dataset.orig) {
    el.dataset.tried = "1";
    el.src = el.dataset.orig;
    return;
  }
  failed.push(el);
  if (imgOk >= 5) dropFailed();
}

function dropFailed() {
  const list = failed;
  failed = [];
  let changed = false;
  list.forEach((el) => {
    const holder = el.parentNode;
    if (holder && holder.classList.contains("poster")) {
      delete S.wallEl[Number(holder.dataset.pos)];
      holder.remove();
      changed = true;
    } else {
      el.remove();
    }
  });
  if (changed) {
    clearTimeout(refadeTimer);
    refadeTimer = setTimeout(() => { if (typeof heroFade === "function") heroFade(); }, 300);
  }
}

function art(d) {
  const [bg, a, b] = d.pal;
  let shapes;
  switch (d.shape) {
    case 0: shapes = `<circle cx="50" cy="62" r="27" fill="${a}"/><rect y="112" width="100" height="38" fill="${b}"/>`; break;
    case 1: shapes = `<circle cx="70" cy="40" r="16" fill="${a}"/>` + [0, 1, 2, 3, 4].map((i) => `<rect y="${78 + i * 14}" width="100" height="8" fill="${i % 2 ? a : b}"/>`).join(""); break;
    case 2: shapes = `<polygon points="0,150 100,40 100,150" fill="${a}"/><circle cx="32" cy="48" r="18" fill="${b}"/>`; break;
    case 3: shapes = `<path d="M18 150V70a32 32 0 0 1 64 0v80z" fill="${a}"/><circle cx="50" cy="66" r="10" fill="${b}"/>`; break;
    default: shapes = `<polygon points="50,18 88,92 12,92" fill="${a}"/><polygon points="0,150 50,100 100,150" fill="${b}"/>`;
  }
  return `<svg viewBox="0 0 100 150" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><rect width="100" height="150" fill="${bg}"/>${shapes}</svg>`;
}

function buildWall() {
  const cols = 30;
  const shown = S.docs.map((d, i) => i).filter((i) => S.docs[i].poster);
  const rows = Math.ceil(shown.length / cols);
  const byY = shown.sort((p, q) => S.docs[p].y - S.docs[q].y);
  const order = [];
  for (let r = 0; r < rows; r++) {
    order.push(...byY.slice(r * cols, (r + 1) * cols).sort((p, q) => S.docs[p].x - S.docs[q].x));
  }
  const frag = document.createDocumentFragment();
  order.forEach((pos) => {
    const el = document.createElement("div");
    el.className = "poster";
    el.dataset.pos = pos;
    el.style.setProperty("--g", PALETTE[S.docs[pos].g][0] === "#1b1530" ? "#6b4fa0" : PALETTE[S.docs[pos].g][0]);
    el.innerHTML = art(S.docs[pos]) + img(S.docs[pos]);
    S.wallEl[pos] = el;
    frag.appendChild(el);
  });
  $("#grid").appendChild(frag);
}

function computeMarks() {
  S.marks = new Map();
  if (!S.result) return;
  METHODS.forEach((m) => {
    S.result.results[m.key].slice(0, S.topn).forEach((item) => {
      if (!S.marks.has(item.pos)) S.marks.set(item.pos, []);
      S.marks.get(item.pos).push({ m: m.key, rank: item.rank });
    });
  });
}

function applyWall() {
  S.docs.forEach((d, i) => {
    const el = S.wallEl[i];
    if (!el) return;
    const list = S.marks.get(i);
    const mine = list && list.find((e) => e.m === S.active);
    const other = list && list.find((e) => e.m !== S.active);
    el.classList.toggle("hit", !!mine);
    el.classList.toggle("hit2", !mine && !!other);
    el.classList.toggle("gt", !!(S.gt && S.gt.has(i)));
    el.classList.toggle("sel", i === S.selected);
    if (mine) { el.dataset.rank = mine.rank; el.style.setProperty("--ring", METHOD[S.active].color); }
    if (other) el.style.setProperty("--ring2", METHOD[other.m].color);
    let o = 1;
    if (S.result && !list) o = 0.1 + S.result.heat[i] * 0.45;
    if (!S.result && DATA.hero && S.heroO) o = S.heroO[i];
    if (S.gt && S.gt.has(i) && !(S.genre && d.g !== S.genre)) o = Math.max(o, 0.8);
    if (S.genre && d.g !== S.genre) o = Math.min(o, 0.1);
    el.style.setProperty("--o", o.toFixed(2));
  });
}

function rankPills(pos) {
  if (!S.result) return "";
  const seen = METHODS.map((m) => {
    const item = S.result.results[m.key].find((e) => e.pos === pos);
    return { m, rank: item ? item.ranks[m.key] : null };
  });
  if (!seen.some((e) => e.rank)) return "";
  return seen.map((e) => `<span class="pill">${e.m.short} ${e.rank ? "#" + e.rank : "-"}</span>`).join("");
}

function showTip(pos, x, y) {
  const tip = $("#tip");
  if (pos < 0) { tip.hidden = true; return; }
  const d = S.docs[pos];
  const bits = [d.year, d.genres.slice(0, 2).join(", ")].filter(Boolean).join(" · ");
  let rank = "";
  if (S.result) {
    const parts = METHODS.map((m) => {
      const item = S.result.results[m.key].find((e) => e.pos === pos);
      const r = item ? item.ranks[m.key] : null;
      return r ? `${m.short} #${r}` : null;
    }).filter(Boolean);
    if (parts.length) rank = `<em>${parts.join(" · ")}</em>`;
  }
  tip.innerHTML = `<b>${esc(d.title)}</b><span>${esc(bits)}</span>${rank}`;
  tip.hidden = false;
  const w = tip.offsetWidth;
  const h = tip.offsetHeight;
  tip.style.left = `${Math.max(4, Math.min(x + 16, window.innerWidth - w - 8))}px`;
  tip.style.top = `${Math.max(4, Math.min(y + 16, window.innerHeight - h - 8))}px`;
}

function select(pos) {
  S.selected = pos;
  const card = $("#card");
  S.wallEl.forEach((el, i) => el.classList.toggle("sel", i === pos));
  if (pos < 0) { card.hidden = true; return; }
  const d = S.docs[pos];
  const meta = [d.year, d.genres.join(", "), d.country].filter(Boolean).join(" · ");
  card.innerHTML = `
    <button class="x" type="button" aria-label="Tutup">x</button>
    <h3>${esc(d.title)}</h3>
    <div class="m">${esc(meta)}${d.director ? "<br>Sutradara: " + esc(d.director) : ""}<br>${esc(d.id)}${d.words ? " · " + d.words + " kata" : ""}</div>
    <p>${esc(d.lead)}</p>
    <div><a class="open" href="${esc(d.url)}" target="_blank" rel="noopener">Buka artikel di Wikipedia</a></div>
    <div class="rr">${rankPills(pos)}</div>`;
  card.hidden = false;
  $(".x", card).onclick = () => select(-1);
}

function highlight(text, terms) {
  let out = esc(text);
  const words = [...new Set(terms.filter((t) => t.length > 3))].sort((a, b) => b.length - a.length);
  words.forEach((term) => {
    const re = new RegExp(`\\w*${term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\w*`, "gi");
    out = out.replace(re, (hit) => `<mark>${hit}</mark>`);
  });
  return out;
}

function sharedCount() {
  const need = METHODS.filter((m) => S.result.available[m.key]).length;
  return [...S.marks.values()].filter((list) => list.length === need).length;
}

let dragged = false;

function renderStage() {
  const stage = $("#stage");
  const open = !!S.result && S.stageOpen;
  stage.hidden = !open;
  $("#reopen").hidden = !(S.result && !S.stageOpen);
  document.body.classList.toggle("has-stage", open);
  applyWall();
  if (!open) return;
  const method = METHOD[S.active];
  S.items = S.result.results[S.active].slice(0, S.topn);
  S.cur = Math.min(S.cur, Math.max(S.items.length - 1, 0));
  $("#qline").textContent = S.result.query;
  const note = S.result.note ? ` ${S.result.note}` : "";
  $("#stat").textContent = `${S.result.ms} ms. ${sharedCount()} film muncul di semua metode yang tersedia pada Top-${S.topn}. Skor antarmetode tidak sebanding karena skalanya berbeda.${S.gt ? ` Query uji ${S.gtQuery}: ${S.gt.size} film relevan menurut penilaian, ditandai garis putus-putus di dinding.` : ""}${note}`;
  $("#mtabs").innerHTML = METHODS.map((m) => `<button type="button" data-m="${m.key}" class="${m.key === S.active ? "on" : ""}" ${S.result.available[m.key] ? "" : "disabled"}><span class="dot" style="background:${m.color}"></span>${m.short}</button>`).join("");
  $("#mtabs").querySelectorAll("button").forEach((b) => { b.onclick = () => { S.active = b.dataset.m; S.cur = 0; renderStage(); }; });
  $("#topn").querySelectorAll("button").forEach((b) => {
    b.classList.toggle("on", Number(b.dataset.n) === S.topn);
    b.onclick = () => { S.topn = Number(b.dataset.n); computeMarks(); renderStage(); };
  });
  const flow = $("#flow");
  flow.style.setProperty("--rc", method.color);
  flow.innerHTML = S.items.map((item, i) => {
    const d = S.docs[item.pos];
    const rel = S.gt ? `<span class="rel ${S.gt.has(item.pos) ? "ok" : "no"}">${S.gt.has(item.pos) ? "relevan" : "tidak relevan"}</span>` : "";
    return `<div class="pcard" data-i="${i}" style="--rc:${method.color}"><div class="pin${d.poster ? " real" : ""}" style="animation-delay:${i * 70}ms">${art(d)}${img(d, 330)}
      <div class="rank">${item.rank}</div>${rel}
      <div class="ptitle"><b>${esc(d.title)}</b><span>${esc([d.year, d.genres[0]].filter(Boolean).join(" · "))}</span></div></div></div>`;
  }).join("") + '<button class="nav-arrow l" type="button" aria-label="Sebelumnya">&#8249;</button><button class="nav-arrow r" type="button" aria-label="Berikutnya">&#8250;</button>';
  flow.querySelectorAll(".pcard").forEach((el) => {
    el.onclick = () => { if (!dragged) { S.cur = Number(el.dataset.i); layoutFlow(); renderDetail(); } };
  });
  $(".nav-arrow.l", flow).onclick = () => step(-1);
  $(".nav-arrow.r", flow).onclick = () => step(1);
  layoutFlow();
  renderDetail();
}

function layoutFlow() {
  document.querySelectorAll("#flow .pcard").forEach((el, i) => {
    const o = i - S.cur;
    const a = Math.abs(o);
    const sign = Math.sign(o);
    const pw = el.offsetWidth || 190;
    const shift = a === 0 ? 0 : sign * (pw * 0.98 + (a - 1) * pw * 0.42);
    el.style.transform = `translate(-50%, -50%) translateX(${shift}px) translateZ(${-a * 80}px) rotateY(${-sign * Math.min(a, 1) * 40}deg) scale(${a === 0 ? 1.06 : 0.92})`;
    el.style.zIndex = String(100 - a);
    el.style.opacity = a > 3 ? 0 : 1;
    el.style.setProperty("--dim", String(Math.max(0.35, 1 - a * 0.22)));
    el.style.pointerEvents = a > 3 ? "none" : "auto";
    el.classList.toggle("center", a === 0);
  });
}

function renderDetail() {
  const item = S.items[S.cur];
  const el = $("#detail");
  if (!item) { el.innerHTML = '<div class="empty"><b>Tidak ada hasil</b></div>'; return; }
  const d = S.docs[item.pos];
  const method = METHOD[S.active];
  const meta = [d.year, d.genres.slice(0, 3).join(", "), d.country].filter(Boolean).join(" · ");
  const evidence = S.active === "bm25" ? highlight(item.evidence, S.result.terms) : esc(item.evidence);
  const pills = METHODS.map((m) => {
    const r = item.ranks[m.key];
    const mine = m.key === S.active;
    return `<span class="pill${mine ? " you" : ""}" ${mine ? `style="background:${m.color}"` : ""}>${m.short} ${r ? "#" + r : "-"}</span>`;
  }).join("");
  const rel = S.gt ? (S.gt.has(item.pos) ? '<span class="pill ok">relevan menurut penilaian</span>' : '<span class="pill no">tidak relevan menurut penilaian</span>') : "";
  el.style.setProperty("--rc", method.color);
  el.innerHTML = `
    <div class="dk">Peringkat ${item.rank} dari ${S.items.length} · ${method.short}</div>
    <h3><a href="${esc(d.url)}" target="_blank" rel="noopener">${esc(d.title)}</a></h3>
    <div class="m">${esc(meta)}</div>
    <div class="sc"><span>${method.unit} ${fmt(item.score)}</span><div class="barwrap"><i style="width:${Math.round(item.bar * 100)}%"></i></div></div>
    <div class="evl">${method.how}</div>
    <div class="ev">${evidence}</div>
    <div class="rr">${pills}${rel}</div>
    <div class="act"><a href="${esc(d.url)}" target="_blank" rel="noopener">Buka di Wikipedia</a></div>`;
}

function step(delta) {
  const next = Math.max(0, Math.min(S.items.length - 1, S.cur + delta));
  if (next === S.cur) return;
  S.cur = next;
  layoutFlow();
  renderDetail();
}

function bindFlow() {
  const flow = $("#flow");
  let startX = 0;
  let down = false;
  flow.addEventListener("pointerdown", (event) => { down = true; dragged = false; startX = event.clientX; });
  window.addEventListener("pointerup", (event) => {
    if (!down) return;
    down = false;
    const dx = event.clientX - startX;
    if (Math.abs(dx) > 40) { dragged = true; step(dx < 0 ? 1 : -1); setTimeout(() => { dragged = false; }, 50); }
  });
  let lock = 0;
  flow.addEventListener("wheel", (event) => {
    event.preventDefault();
    const now = Date.now();
    if (now - lock < 220) return;
    lock = now;
    step((Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY) > 0 ? 1 : -1);
  }, { passive: false });
}

function renderCompare() {
  const el = $("#view-compare");
  el.hidden = false;
  if (!S.result) {
    el.innerHTML = '<h2>Bandingkan metode</h2><div class="empty"><b>Belum ada pencarian</b>Cari sesuatu di tab Beranda terlebih dahulu.</div>';
    return;
  }
  const n = S.topn;
  const cols = [{ key: "bm25", x: 30 }, { key: "hybrid", x: 420 }, { key: "semantic", x: 810 }];
  const nodeW = 260;
  const nodeH = 46;
  const rowH = 58;
  const top = 70;
  const height = top + n * rowH + 6;
  const lists = {};
  cols.forEach((c) => { lists[c.key] = S.result.results[c.key].slice(0, n); });
  const where = (key, pos) => lists[key].findIndex((it) => it.pos === pos);
  const yOf = (i) => top + i * rowH;
  let edges = "";
  [[cols[0], cols[1]], [cols[1], cols[2]]].forEach(([a, b]) => {
    lists[a.key].forEach((item, i) => {
      const j = where(b.key, item.pos);
      if (j < 0) return;
      const x1 = a.x + nodeW;
      const x2 = b.x;
      const y1 = yOf(i) + nodeH / 2;
      const y2 = yOf(j) + nodeH / 2;
      const mid = (x1 + x2) / 2;
      edges += `<path class="edge" data-pos="${item.pos}" d="M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}" stroke="${S.docs[item.pos].color}" stroke-width="3.5" opacity="0.65"/>`;
    });
  });
  let nodes = "";
  cols.forEach((c) => {
    const m = METHOD[c.key];
    const off = !S.result.available[c.key];
    nodes += `<text x="${c.x}" y="26" fill="${m.color}" font-size="19" font-weight="700" letter-spacing="1">${m.short.toUpperCase()}</text>
      <text x="${c.x}" y="46" fill="#a39a88" font-size="12">${off ? "tidak tersedia untuk query ini" : m.unit}</text>`;
    lists[c.key].forEach((item, i) => {
      const d = S.docs[item.pos];
      const y = yOf(i);
      const count = METHODS.filter((mm) => where(mm.key, item.pos) >= 0).length;
      const title = d.title.length > 27 ? d.title.slice(0, 26) + "..." : d.title;
      const rel = S.gt ? (S.gt.has(item.pos) ? "#5be08f" : "#ff8a80") : null;
      nodes += `<g class="node" data-pos="${item.pos}">
        <title>${esc(d.title)}</title>
        <rect x="${c.x}" y="${y}" width="${nodeW}" height="${nodeH}" fill="rgba(246,239,221,0.06)" stroke="${m.color}" stroke-width="${count > 1 ? 2.5 : 1}" stroke-dasharray="${count > 1 ? "0" : "4 3"}"/>
        <rect x="${c.x}" y="${y}" width="40" height="${nodeH}" fill="${m.color}"/>
        <text x="${c.x + 20}" y="${y + nodeH / 2 + 6}" text-anchor="middle" fill="#151210" font-size="20" font-weight="700">${item.rank}</text>
        <text x="${c.x + 50}" y="${y + 20}" fill="#f6efdd" font-size="13.5" font-weight="600">${esc(title)}</text>
        <text x="${c.x + 50}" y="${y + 37}" fill="#a39a88" font-size="11.5">${fmt(item.score)}${d.year ? " · " + d.year : ""}</text>
        ${count > 1 ? `<text x="${c.x + nodeW - 10}" y="${y + 37}" text-anchor="end" fill="${m.color}" font-size="12" font-weight="700">${count} metode</text>` : ""}
        ${rel ? `<circle cx="${c.x + nodeW - 14}" cy="${y + 15}" r="4.5" fill="${rel}"/>` : ""}
      </g>`;
    });
  });
  const relNote = S.gt ? " Titik hijau menandai film yang relevan menurut penilaian, titik merah yang tidak relevan." : "";
  el.innerHTML = `<h2>Bandingkan metode</h2>
    <p class="sub">Query: <b>${esc(S.result.query)}</b>. Arahkan kursor ke satu film untuk melihat posisinya di ketiga daftar.</p>
    <div class="ctrl"><span class="seg"><button type="button" data-n="5" class="${n === 5 ? "on" : ""}">Top-5</button><button type="button" data-n="10" class="${n === 10 ? "on" : ""}">Top-10</button></span></div>
    <svg id="cmp-svg" viewBox="0 0 1100 ${height}" role="img" aria-label="Perbandingan peringkat tiga metode">${edges}${nodes}</svg>
    <p class="note">${sharedCount()} dari ${n} film muncul di semua metode yang tersedia. Kotak bergaris putus hanya muncul di satu daftar, sehingga memperlihatkan perbedaan cara kerja metode. Skor antarmetode tidak sebanding karena skalanya berbeda.${relNote}${S.result.note ? " " + esc(S.result.note) : ""}</p>`;
  const svg = $("#cmp-svg");
  const focus = (pos) => {
    svg.classList.add("focus");
    svg.querySelectorAll(`[data-pos="${pos}"]`).forEach((e) => e.classList.add("hl"));
  };
  const blur = () => {
    svg.classList.remove("focus");
    svg.querySelectorAll(".hl").forEach((e) => e.classList.remove("hl"));
  };
  svg.querySelectorAll(".node").forEach((g) => {
    const pos = Number(g.dataset.pos);
    g.onmouseenter = () => focus(pos);
    g.onmouseleave = blur;
  });
  el.querySelectorAll("[data-n]").forEach((b) => {
    b.onclick = () => { S.topn = Number(b.dataset.n); computeMarks(); renderCompare(); };
  });
}

function renderEval() {
  const el = $("#view-eval");
  el.hidden = false;
  if (!S.evalRows.length) {
    el.innerHTML = '<h2>Evaluasi</h2><div class="empty"><b>Berkas evaluasi tidak ditemukan</b></div>';
    return;
  }
  const rows = S.evalRows.filter((r) => S.ev.group === "all" || r.set === S.ev.group);
  const metric = S.ev.metric;
  const means = {};
  EVAL_METHODS.forEach((m) => {
    const own = rows.filter((r) => r.metode === m.key);
    means[m.key] = Object.fromEntries(METRICS.map((k) => [k, own.length ? own.reduce((s, r) => s + r[k], 0) / own.length : 0]));
  });
  const best = Object.fromEntries(METRICS.map((k) => [k, Math.max(...EVAL_METHODS.map((m) => means[m.key][k]))]));
  const queriesInGroup = new Set(rows.map((r) => r.query_id)).size;
  const top = EVAL_METHODS.reduce((a, b) => (means[b.key][metric] > means[a.key][metric] ? b : a));

  const bars = EVAL_METHODS.map((m) => `
    <div class="row"><div class="lab">${m.label}</div>
      <div class="track"><div class="fill" data-w="${means[m.key][metric] * 100}" style="background:${m.color}"></div></div>
      <div class="val">${fmt(means[m.key][metric], 3)}</div></div>`).join("");
  const head = METRICS.map((k) => `<th>${k}</th>`).join("");
  const body = EVAL_METHODS.map((m) => `<tr><td style="color:${m.color}">${m.label}</td>${METRICS.map((k) => `<td class="${means[m.key][k] === best[k] ? "best" : ""}">${fmt(means[m.key][k], 3)}</td>`).join("")}</tr>`).join("");
  const ids = [...new Set(rows.map((r) => r.query_id))];
  const cell = (id, key) => {
    const r = rows.find((x) => x.query_id === id && x.metode === key);
    const v = r ? r[metric] : 0;
    return `<div class="c" title="${key}: ${fmt(v, 3)}" style="background:rgba(240,180,41,${(0.06 + v * 0.62).toFixed(2)})">${v.toFixed(2)}</div>`;
  };
  const heat = ids.map((id) => {
    const first = rows.find((r) => r.query_id === id);
    return `<div class="hr"><div class="qid">${id}<b>${first.set}</b></div><div class="qt">${esc(first.query)}</div>${EVAL_METHODS.map((m) => cell(id, m.key)).join("")}</div>`;
  }).join("");
  const heatHead = `<div class="hr head"><div></div><div></div>${EVAL_METHODS.map((m) => `<div style="text-align:center;color:${m.color}">${m.label}</div>`).join("")}</div>`;
  const seg = (items, current, attr) => `<span class="seg">${items.map(([value, label]) => `<button type="button" data-${attr}="${value}" class="${current === value ? "on" : ""}">${label}</button>`).join("")}</span>`;
  el.innerHTML = `
    <h2>Evaluasi</h2>
    <p class="sub">Dua puluh query diuji pada kelima metode. Kelompok A memakai ground truth dari metadata dan cenderung menguntungkan kata kunci. Kelompok B dinilai manual dan memuat query berbahasa bebas. Halaman ini membaca hasil perhitungan notebook dan tidak menghitung ulang.</p>
    <div class="ctrl"><div><label>Kelompok</label>${seg([["all", "Semua (20)"], ["A", "A: metadata"], ["B", "B: manual"]], S.ev.group, "group")}</div>
      <div><label>Metrik</label>${seg(METRICS.map((k) => [k, k]), metric, "metric")}</div></div>
    <div class="grid2">
      <div><h3>Rata-rata ${metric} pada ${queriesInGroup} query</h3><div class="bars">${bars}</div>
        <p class="note">Nilai ${metric} tertinggi pada pilihan ini: ${top.label} (${fmt(means[top.key][metric], 3)}). Selisih antarmetode bergantung pada kelompok dan metrik, sehingga satu angka tidak cukup untuk menyimpulkan satu metode selalu lebih baik.</p></div>
      <div><h3>Ringkasan semua metrik</h3><table class="mt"><thead><tr><th>Metode</th>${head}</tr></thead><tbody>${body}</tbody></table></div>
    </div>
    <h3>${metric} per query</h3>
    <div class="heat">${heatHead}${heat}</div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    el.querySelectorAll(".fill").forEach((f) => { f.style.width = f.dataset.w + "%"; });
  }));
  el.querySelectorAll("[data-group]").forEach((b) => { b.onclick = () => { S.ev.group = b.dataset.group; renderEval(); }; });
  el.querySelectorAll("[data-metric]").forEach((b) => { b.onclick = () => { S.ev.metric = b.dataset.metric; renderEval(); }; });
}

function renderHow() {
  const info = S.info;
  const el = $("#view-how");
  el.hidden = false;
  el.innerHTML = `
    <h2>Cara kerja</h2>
    <p class="sub">Tiga cara mencari pada koleksi yang sama. Semuanya menghasilkan daftar peringkat, lalu daftar itu dibandingkan.</p>
    <div class="steps">
      <div class="step" style="--c:${METHOD.bm25.color}"><h4>BM25</h4>
        <p>Mencocokkan kata. Query dan artikel dipecah menjadi kata dasar (stemming Sastrawi), lalu skor dihitung dari seberapa sering dan seberapa langka kata itu muncul.</p>
        <p>Kuat bila query memuat kata yang sama dengan artikel. Lemah bila query memakai kata lain untuk hal yang sama. Parameter <code>k1 = 1,2</code> dan <code>b = 0,75</code>.</p></div>
      <div class="step" style="--c:${METHOD.semantic.color}"><h4>Semantic</h4>
        <p>Mencocokkan isi. Artikel dipotong menjadi bagian 150 kata, tiap bagian dan query diubah menjadi vektor oleh model <code>${esc(info.model || "")}</code>, lalu dibandingkan dengan cosine similarity.</p>
        <p>Skor satu film adalah skor bagian terbaiknya. Kuat untuk query berbahasa bebas. Bisa meleset pada nama atau istilah persis, karena yang dibandingkan adalah kemiripan vektor, bukan kata.</p></div>
      <div class="step" style="--c:${METHOD.hybrid.color}"><h4>Hybrid RRF</h4>
        <p>Menggabungkan dua peringkat di atas. Tiap film mendapat <code>1 / (${info.rrf_k} + peringkat)</code> dari masing-masing daftar, lalu nilainya dijumlahkan.</p>
        <p>Film yang tinggi di kedua daftar naik. Film yang hanya tinggi di satu daftar tetap berpeluang. Hasilnya tidak selalu lebih baik, tetapi biasanya lebih stabil.</p></div>
    </div>
    <h3>Tentang dinding poster</h3>
    <p class="sub">Tiap film menjadi satu poster. Poster asli diambil dari Wikipedia bila tersedia. Film tanpa poster memakai gambar buatan yang dibuat otomatis dari genre pertama artikel. Susunan dinding dihitung dari rata-rata vektor semua bagian artikel, diproyeksikan ke dua dimensi dengan t-SNE, lalu dirapikan ke dalam baris. Film yang berdekatan cenderung mirip isinya, tetapi jarak jauh tidak dapat dibaca persis. Saat mencari, poster yang lebih terang berarti kemiripan semantik dengan query lebih tinggi.</p>
    <div class="facts">
      <div class="fact"><b>${info.docs}</b><span>artikel film Wikipedia Indonesia</span></div>
      <div class="fact"><b>${Number(info.chunks).toLocaleString("id-ID")}</b><span>potongan teks yang di-embedding</span></div>
      <div class="fact"><b>768</b><span>dimensi vektor tiap potongan</span></div>
      <div class="fact"><b>20</b><span>query evaluasi dengan penilaian relevansi</span></div>
    </div>
    <h3>Batasan</h3>
    <ul class="limits">
      <li>Model hanya membandingkan vektor. Sistem ini tidak memahami makna seperti manusia.</li>
      <li>Koleksi hanya 300 artikel dan 20 query uji, sehingga selisih kecil antarmetode belum tentu bermakna.</li>
      <li>Ground truth kelompok B dinilai secara manual dan memuat unsur subjektif.</li>
      <li>Warna dan gambar poster buatan hanya mengikuti genre pertama, sehingga film dengan banyak genre hanya diwakili satu.</li>
    </ul>`;
}

function buildLegend() {
  const el = $("#legend");
  const all = '<button type="button" data-g="" class="on all">Semua</button>';
  el.innerHTML = '<span class="lg-title">Saring genre</span>' + all + Object.keys(PALETTE).map((g) => `<button type="button" data-g="${g}"><i style="background:${PALETTE[g][0]}"></i>${g}</button>`).join("");
  const sync = () => el.querySelectorAll("button").forEach((x) => x.classList.toggle("on", (x.dataset.g || null) === S.genre));
  el.querySelectorAll("button").forEach((b) => {
    b.onclick = () => {
      S.genre = b.dataset.g || null;
      sync();
      applyWall();
    };
  });
}

function heroFade() {
  if (!DATA.hero) return;
  const cx = window.innerWidth / 2;
  const cy = window.innerHeight * 0.47;
  const rx = Math.min(560, window.innerWidth * 0.52);
  const ry = Math.min(360, window.innerHeight * 0.5);
  S.heroO = S.docs.map((d, i) => {
    if (!S.wallEl[i]) return 1;
    const r = S.wallEl[i].getBoundingClientRect();
    const dx = (r.left + r.width / 2 - cx) / rx;
    const dy = (r.top + r.height / 2 - cy) / ry;
    const t = Math.min(1, Math.max(0, (Math.hypot(dx, dy) - 0.6) / 0.6));
    return 0.12 + 0.88 * t * t * (3 - 2 * t);
  });
  S.heroO.forEach((v, i) => { if (S.wallEl[i]) S.wallEl[i].classList.toggle("veiled", v < 0.75); });
  applyWall();
}

function initWall() {
  buildWall();
  buildLegend();
  bindFlow();
  computeMarks();
  const grid = $("#grid");
  grid.addEventListener("mousemove", (event) => {
    const el = event.target.closest(".poster");
    showTip(el ? Number(el.dataset.pos) : -1, event.clientX, event.clientY);
  });
  grid.addEventListener("mouseleave", () => showTip(-1));
  grid.addEventListener("click", (event) => {
    const el = event.target.closest(".poster");
    if (el) select(Number(el.dataset.pos));
  });
  $("#close").onclick = () => { S.stageOpen = false; renderStage(); };
  $("#reopen").onclick = () => { S.stageOpen = true; renderStage(); };
  document.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight") step(1);
    if (event.key === "ArrowLeft") step(-1);
    if (event.key === "Escape") select(-1);
  });
  renderStage();
  if (DATA.hero) {
    requestAnimationFrame(() => requestAnimationFrame(heroFade));
    setTimeout(heroFade, 900);
    window.addEventListener("resize", heroFade);
  }
}

function main() {
  const mode = DATA.mode;
  if (mode === "wall") { prepareDocs(); initWall(); return; }
  document.querySelectorAll("#wall, #info, #stage, #card, #reopen").forEach((el) => { el.hidden = true; });
  if (mode === "compare") { prepareDocs(); computeMarks(); renderCompare(); }
  if (mode === "eval") renderEval();
  if (mode === "how") renderHow();
}

main();
