// ===================== PabrikSiaga frontend =====================
let CONFIG = null;

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const fmt = (n, d = 1) => Number(n).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d });
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// palet risiko sesuai design tokens
function riskColor(code) {
  return code === 'high' ? cssVar('--down')
    : code === 'medium' ? cssVar('--warn')
    : code === 'watch' ? cssVar('--accent')
    : cssVar('--up');
}

// ---- Theme toggle ----
(function initTheme() {
  const saved = localStorage.getItem('ps-theme') || 'light';
  document.documentElement.setAttribute('data-theme', saved);
  const btn = $('#themeToggle');
  btn.textContent = saved === 'dark' ? '☀' : '☾';
  btn.addEventListener('click', () => {
    const now = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', now);
    localStorage.setItem('ps-theme', now);
    btn.textContent = now === 'dark' ? '☀' : '☾';
  });
})();

// ---- Tab switching ----
$$('nav.tabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    $$('nav.tabs button').forEach(b => b.classList.remove('active'));
    $$('.view').forEach(v => v.classList.remove('active'));
    btn.classList.add('active');
    $('#' + btn.dataset.view).classList.add('active');
  });
});

// ===================== INIT =====================
async function init() {
  const res = await fetch('/api/config');
  CONFIG = await res.json();

  // tidak ada lagi mekanisme fallback model — satu model aktif saja
  $('#modelName').textContent = CONFIG.model_active;
  $('#footerModel').textContent = 'model aktif: ' + CONFIG.model_active;

  buildForm();
}

// ===================== FORM =====================
function buildForm() {
  const meta = CONFIG.input_meta;
  const order = CONFIG.raw_inputs;
  $('#formGrid').innerHTML = order.map(key => {
    const m = meta[key];
    if (m.kind === 'categorical') {
      return `<div class="field" style="grid-column:1/-1">
        <label>${m.label}</label>
        <div class="seg" data-key="${key}">
          ${m.options.map((o, i) => `<button data-val="${o}" class="${i === 0 ? 'active' : ''}">${o}</button>`).join('')}
        </div>
        <div class="help">${m.help || ''}</div>
      </div>`;
    }
    return `<div class="field">
      <label>${m.label} <span class="unit">(${m.unit})</span></label>
      <input type="number" data-key="${key}" data-type="num" min="${m.min}" max="${m.max}" step="${m.step}" value="${m.default}" placeholder="${m.default}" />
      <div class="help">Rentang wajar: ${m.min} – ${m.max} ${m.unit}</div>
    </div>`;
  }).join('');

  $$('#formGrid .seg').forEach(seg => {
    seg.addEventListener('click', e => {
      if (e.target.tagName !== 'BUTTON') return;
      $$('button', seg).forEach(b => b.classList.remove('active'));
      e.target.classList.add('active');
    });
  });
}

function readForm() {
  const out = {};
  $$('#formGrid .seg').forEach(seg => { out[seg.dataset.key] = $('button.active', seg).dataset.val; });
  $$('#formGrid input[data-type="num"]').forEach(n => { out[n.dataset.key] = parseFloat(n.value); });
  return out;
}

$('#btnReset').addEventListener('click', () => {
  buildForm();
  $('#resultBody').classList.add('hidden');
  $('#resultEmpty').classList.remove('hidden');
});

$('#btnRandom').addEventListener('click', () => {
  const meta = CONFIG.input_meta;
  CONFIG.raw_inputs.forEach(key => {
    const m = meta[key];
    if (m.kind === 'categorical') {
      const pick = m.options[Math.floor(Math.random() * m.options.length)];
      const seg = $(`#formGrid .seg[data-key="${CSS.escape(key)}"]`);
      $$('button', seg).forEach(b => b.classList.toggle('active', b.dataset.val === pick));
    } else {
      const val = (m.min + Math.random() * (m.max - m.min)).toFixed(m.step < 1 ? 1 : 0);
      $(`#formGrid input[data-type="num"][data-key="${CSS.escape(key)}"]`).value = val;
    }
  });
});

$('#btnPredict').addEventListener('click', doPredict);

async function doPredict() {
  const btn = $('#btnPredict');
  const old = btn.innerHTML;
  btn.innerHTML = '<span class="spin"></span> Menghitung…';
  btn.disabled = true;
  try {
    const res = await fetch('/api/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(readForm()),
    });
    if (!res.ok) throw new Error((await res.json()).detail || 'gagal');
    renderResult(await res.json());
  } catch (e) {
    alert('Terjadi kesalahan: ' + e.message);
  } finally {
    btn.innerHTML = old;
    btn.disabled = false;
  }
}

// ===================== RESULT + GAUGE + SHAP =====================
function gaugeSVG(prob, code) {
  const cx = 115, cy = 122, r = 90;
  const ang = Math.PI * (1 - prob);
  const x = cx + r * Math.cos(ang), y = cy - r * Math.sin(ang);
  const color = riskColor(code);
  const track = cssVar('--card-2');
  const arc = (a0, a1) => {
    const x0 = cx + r * Math.cos(a0), y0 = cy - r * Math.sin(a0);
    const x1 = cx + r * Math.cos(a1), y1 = cy - r * Math.sin(a1);
    const large = (a0 - a1) > Math.PI ? 1 : 0;
    return `M ${x0} ${y0} A ${r} ${r} 0 ${large} 1 ${x1} ${y1}`;
  };
  return `<svg viewBox="0 0 230 138">
    <path d="${arc(Math.PI, 0)}" stroke="${track}" stroke-width="16" fill="none" stroke-linecap="round"/>
    <path d="${arc(Math.PI, ang)}" stroke="${color}" stroke-width="16" fill="none" stroke-linecap="round"/>
    <circle cx="${x}" cy="${y}" r="9" fill="${color}" stroke="${cssVar('--card')}" stroke-width="3"/>
  </svg>`;
}

function renderResult(d) {
  $('#resultEmpty').classList.add('hidden');
  const body = $('#resultBody');
  body.classList.remove('hidden');
  const pct = d.probability * 100;
  const rc = d.risk.code;
  const verdict = d.prediction === 1
    ? `Probabilitas <b>${fmt(pct, 1)}%</b> melewati ambang <b>${fmt(d.threshold * 100, 0)}%</b> — mesin <b style="color:var(--down)">ditandai berisiko gagal</b>. Jadwalkan inspeksi.`
    : `Probabilitas <b>${fmt(pct, 1)}%</b> di bawah ambang <b>${fmt(d.threshold * 100, 0)}%</b> — mesin <b style="color:var(--up)">dinilai normal</b>.`;

  // Fitur turunan hanya ditampilkan bila model aktif memang memakainya.
  const ENG_META = {
    'Temperature difference [K]': { label: 'Selisih Suhu', digits: 1, unit: ' K' },
    'Mechanical power proxy': { label: 'Proksi Daya', digits: 0, unit: '' },
    'Torque RPM ratio': { label: 'Rasio Torsi/RPM', digits: 4, unit: '' },
  };
  const eng = d.engineered || {};
  const engKeys = Object.keys(eng);
  const chips = engKeys.length ? `
    <div class="eng-chips">
      ${engKeys.map(k => {
        const m = ENG_META[k] || { label: k, digits: 2, unit: '' };
        return `<div class="chip">${m.label}: <b>${fmt(eng[k], m.digits)}${m.unit}</b></div>`;
      }).join('')}
    </div>` : '';

  body.innerHTML = `
    <div class="gauge-wrap">
      <div class="gauge">${gaugeSVG(d.probability, rc)}
        <div class="readout"><div class="pct">${fmt(pct, 1)}%</div><div class="lbl">probabilitas gagal</div></div>
      </div>
      <div class="badge-risk risk-${rc}"><span class="rd"></span> RISIKO ${d.risk.level}</div>
    </div>
    <div class="verdict">${verdict}</div>
    ${chips}
    ${renderShap(d.explanation)}`;
}

function renderShap(exp) {
  if (!exp || !exp.length) return `<div class="note">Penjelasan SHAP tidak tersedia untuk model ini.</div>`;
  const top = exp.slice(0, 7);
  const max = Math.max(...top.map(e => Math.abs(e.value))) || 1;
  const rows = top.map(e => {
    const w = Math.abs(e.value) / max * 50;
    const pos = e.value >= 0;
    return `<div class="shap-row">
      <div class="name" title="${e.feature}">${e.feature}</div>
      <div class="shap-track"><div class="center"></div>
        <div class="fill ${pos ? 'pos' : 'neg'}" style="width:${w}%"></div></div>
      <div class="val">${e.value >= 0 ? '+' : ''}${fmt(e.value, 3)}</div>
    </div>`;
  }).join('');
  return `<div class="shap">
    <h4>Faktor Pendorong Keputusan (SHAP)</h4>
    ${rows}
    <div class="shap-legend">
      <span class="lg-pos">Mendorong ke arah GAGAL</span>
      <span class="lg-neg">Mendorong ke arah NORMAL</span>
    </div>
  </div>`;
}

// ===================== BATCH =====================
let BATCH_DATA = null;
const drop = $('#drop'), fileInput = $('#fileInput');
drop.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => { if (fileInput.files[0]) uploadCSV(fileInput.files[0]); });
['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('drag'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('drag'); }));
drop.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) uploadCSV(f); });

const DROP_DEFAULT = drop ? drop.innerHTML : '';

async function uploadCSV(file) {
  drop.innerHTML = '<div class="ico"><span class="spin"></span></div><p>Memproses <b>' + file.name + '</b>…</p>';
  try {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/predict-batch', { method: 'POST', body: fd });
    if (!res.ok) throw new Error((await res.json()).detail || 'gagal');
    BATCH_DATA = await res.json();
    renderBatch(BATCH_DATA);
  } catch (e) {
    alert('Gagal memproses CSV: ' + e.message);
  } finally {
    drop.innerHTML = DROP_DEFAULT;
  }
}

function renderBatch(d) {
  $('#batchResult').classList.remove('hidden');
  const s = [
    { k: 'Total Mesin', v: d.total, c: 'var(--text)' },
    { k: 'Ditandai Berisiko', v: d.flagged, c: 'var(--down)' },
    { k: 'Dinilai Normal', v: d.healthy, c: 'var(--up)' },
    { k: 'Persentase Berisiko', v: fmt(d.flagged_pct, 1) + '%', c: 'var(--accent)' },
  ];
  $('#batchSummary').innerHTML = s.map(x =>
    `<div class="card metric"><div class="k">${x.k}</div><div class="v" style="color:${x.c}">${x.v}</div></div>`
  ).join('');
  drawBatchRows();
}

$('#filterRisk')?.addEventListener('change', drawBatchRows);

function drawBatchRows() {
  if (!BATCH_DATA) return;
  const filter = $('#filterRisk').value;
  let rows = BATCH_DATA.rows;
  if (filter === '1') rows = rows.filter(r => r.prediction === 1);
  rows = [...rows].sort((a, b) => b.probability - a.probability);
  $('#batchRows').innerHTML = rows.map(r => {
    const pct = r.probability * 100;
    const color = riskColor(r.risk_code);
    return `<tr>
      <td class="num">${r.index + 1}</td>
      <td>${r.Type}</td>
      <td class="num"><span class="mini-bar"><span style="width:${pct}%;background:${color}"></span></span>${fmt(pct, 1)}%</td>
      <td><span class="pill-s ${r.risk_code}">${r.risk}</span></td>
      <td>${r.prediction === 1 ? 'Perlu Perawatan' : 'Normal'}</td>
    </tr>`;
  }).join('');
}

init();
