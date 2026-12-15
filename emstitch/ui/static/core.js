/* EasyStitch - small helpers shared by every page. */
window.ES = (function () {
  'use strict';
  const E = { copyright: 'Copyright © 2026 Evan Krystofiak' };
  const NS = 'http://www.w3.org/2000/svg';

  function fill(n, attrs, kids) {
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
      else if (k === 'value' || k === 'checked' || k === 'disabled') n[k] = v;
      else n.setAttribute(k, v === true ? '' : v);
    }
    n.append(...kids.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
    return n;
  }
  /** Text always goes in as text, so names from files cannot inject markup. */
  E.el = (tag, attrs, ...kids) => fill(document.createElement(tag), attrs, kids);
  E.svg = (tag, attrs, ...kids) => fill(document.createElementNS(NS, tag), attrs, kids);

  async function call(url, opts) {
    let r;
    try { r = await fetch(url, opts); } catch (e) { const x = new Error('EasyStitch is not running.'); x.offline = true; throw x; }
    const j = await r.json().catch(() => ({ error: 'The program sent an unreadable answer.' }));
    if (!r.ok || (j.error && !('mosaics' in j))) throw new Error(j.error || 'Request failed');
    return j;
  }
  E.get = (path, q) => call('/api/' + path + '?' + new URLSearchParams(q || {}));
  E.post = (path, body) => call('/api/' + path, { method: 'POST', headers: { 'X-EasyStitch': '1', 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });

  const num = (v) => typeof v === 'number' && isFinite(v);
  E.num = num;
  E.fmt = {
    int: (v) => (num(v) ? Math.round(v).toLocaleString('en-US') : '—'),
    px: (v) => (num(v) ? v.toFixed(2) + ' px' : '—'),
    len: (nm) => (!num(nm) ? '—' : nm >= 1e6 ? +(nm / 1e6).toPrecision(3) + ' mm' : nm >= 1000 ? +(nm / 1000).toPrecision(4) + ' µm' : +nm.toPrecision(3) + ' nm'),
    bytes: (b) => (!num(b) ? '—' : b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(1) + ' MB' : Math.max(1, Math.round(b / 1e3)) + ' KB'),
    time: (s) => (s < 60 ? Math.round(s) + ' s' : Math.floor(s / 60) + ' min ' + String(Math.floor(s % 60)).padStart(2, '0') + ' s'),
    about: (s) => (s < 60 ? 'less than a minute' : 'about ' + Math.round(s / 60) + ' min'),
    plural: (n, w, many) => `${n} ${n === 1 ? w : many || w + 's'}`,
    date: (t) => { const d = new Date(t); return isNaN(d) ? String(t) : d.toLocaleString('en-US', { dateStyle: 'medium', timeStyle: 'short' }); },
  };

  E.tip = (ev, text) => {
    const t = document.getElementById('tip');
    t.textContent = text; t.style.display = 'block';
    const r = t.getBoundingClientRect();
    t.style.left = Math.min(ev.clientX + 14, innerWidth - r.width - 8) + 'px';
    t.style.top = (ev.clientY + r.height + 24 > innerHeight ? ev.clientY - r.height - 10 : ev.clientY + 16) + 'px';
  };
  E.noTip = () => { document.getElementById('tip').style.display = 'none'; };

  /** Error colors: one hue, brighter = larger error. */
  E.steps = [0.25, 0.5, 1, 1.5, 3];
  E.ramp = ['#27716a', '#1c9184', '#17b3a3', '#4fd3c5', '#98ebe1', '#e2fffb'];
  E.errColor = (v) => E.ramp[E.steps.filter((s) => v >= s).length];
  E.errNames = ['under 0.25 px', '0.25–0.5', '0.5–1', '1–1.5', '1.5–3', 'over 3 px'];
  return E;
})();
