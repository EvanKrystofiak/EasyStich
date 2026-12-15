/* EasyStitch - join map and drift curves. */
(function () {
  'use strict';
  const E = window.ES, S = E.svg, F = E.fmt;

  /** Middle of a tile's imaged area. */
  E.middle = (t) => [0, 1].map((a) => { const v = t.outline.map((p) => p[a]); return (Math.min(...v) + Math.max(...v)) / 2; });
  E.joinName = (qc, s) => `${qc.tiles[s.a].label} / ${qc.tiles[s.b].label}`;
  const joinText = (qc, s) => `${E.joinName(qc, s)}\nfinal image, worst spot: ${F.px(s.rendered)}\nleft-out patches, 95% within: ${F.px(s.p95)}\n${F.plural(s.n, 'match', 'matches')}`;

  E.joinMap = function (qc, key, pick, hot) {
    const [H, W] = qc.shape, k = 760 / W, P = (p) => `${(p[0] * k).toFixed(1)},${(p[1] * k).toFixed(1)}`;
    const g = S('svg', { viewBox: `0 0 760 ${(H * k).toFixed(0)}`, role: 'img', 'aria-label': 'Map of every join, colored by error. The same values are in the table.' });
    for (const t of qc.tiles) g.append(S('polygon', { class: 'tileShape', points: t.outline.map(P).join(' ') }));
    for (const s of qc.seams) {
      if (!s.line) continue;
      const v = s[key], at = { x1: s.line[0] * k, y1: s.line[1] * k, x2: s.line[2] * k, y2: s.line[3] * k };
      g.append(S('line', { ...at, stroke: E.num(v) ? E.errColor(v) : '#9aa3b2', 'stroke-width': 5, 'stroke-linecap': 'round', 'stroke-dasharray': E.num(v) ? null : '1 8' }),
        S('line', { ...at, class: 'joinHit', onclick: () => pick(s), onpointerenter: () => hot(s), onpointermove: (e) => E.tip(e, joinText(qc, s)), onpointerleave: () => { E.noTip(); hot(null); } }));
    }
    for (const t of qc.tiles) if (t.outline.length) { const c = E.middle(t); g.append(S('text', { x: c[0] * k, y: c[1] * k + 6, style: 'font-size:17px', 'text-anchor': 'middle', 'pointer-events': 'none' }, t.label)); }
    return E.el('div', { class: 'chart' }, g);
  };
  E.errLegend = () => E.el('div', { class: 'legend' }, E.errNames.map((n, i) => E.el('span', null, E.el('i', { style: 'background:' + E.ramp[i] }), n)),
    E.el('span', null, 'dotted: not measured'));

  const AX = [['x', 'var(--sx)'], ['y', 'var(--sy)']];
  const limit = (qc) => Math.ceil(Math.max(2, ...qc.tiles.flatMap((t) => t.drift.flat().filter(E.num).map(Math.abs))) / 5) * 5;
  const curve = (a, X, Y) => {
    let d = '', pen = false;
    a.forEach((v, i) => { if (!E.num(v)) { pen = false; return; } d += (pen ? 'L' : 'M') + X(i / (a.length - 1)).toFixed(1) + ' ' + Y(v).toFixed(1); pen = true; });
    return d;
  };

  E.driftGrid = function (qc, sel, pick) {
    const uniq = (k) => [...new Set(qc.tiles.map((t) => t[k]))].sort((a, b) => a - b), rows = uniq('row'), cols = uniq('col');
    const cw = 136, ch = 92, lim = limit(qc);
    const g = S('svg', { viewBox: `0 0 ${cols.length * cw + 4} ${rows.length * ch + 4}`, role: 'group', 'aria-label': 'Drift curve of every tile, placed as in the mosaic' });
    qc.tiles.forEach((t, i) => {
      const x = cols.indexOf(t.col) * cw + 2, y = rows.indexOf(t.row) * ch + 2, w = cw - 8, h = ch - 8;
      const X = (u) => x + u * w, Y = (v) => y + h / 2 - (v / lim) * (h / 2 - 3);
      g.append(S('g', { class: 'cell' + (i === sel ? ' on' : ''), tabindex: 0, role: 'button', 'aria-label': 'Show drift of tile ' + t.label, onclick: () => pick(i), onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(i); } } },
        S('rect', { x, y, width: w, height: h, rx: 4 }), S('line', { x1: x, x2: x + w, y1: Y(0), y2: Y(0), stroke: 'var(--border)' }),
        AX.map(([, c], a) => S('path', { d: curve(t.drift[a], X, Y), fill: 'none', stroke: c, 'stroke-width': 2 })),
        S('text', { x: x + w - 6, y: y + 15, 'text-anchor': 'end' }, t.label)));
    });
    return E.el('div', { class: 'chart' }, g);
  };

  E.driftChart = function (qc, t) {
    const W = 900, H = 260, L = 52, R = 16, T = 12, B = 40, lim = limit(qc), n = t.drift[0].length, lines = t.size[1];
    const X = (u) => L + u * (W - L - R), Y = (v) => T + (H - T - B) * (0.5 - v / lim / 2);
    const g = S('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Drift of tile ${t.label} against scan line` });
    for (const v of [-lim, -lim / 2, 0, lim / 2, lim]) {
      g.append(S('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: v ? 'var(--canvas-grid)' : 'var(--border)' }),
        S('text', { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end' }, (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v)));
    }
    for (const u of [0, 0.25, 0.5, 0.75, 1]) g.append(S('text', { x: X(u), y: H - B + 18, 'text-anchor': u === 1 ? 'end' : u ? 'middle' : 'start' }, F.int(u * lines)));
    g.append(S('text', { x: X(0.5), y: H - 5, 'text-anchor': 'middle' }, 'Scan line, first to last'),
      S('text', { x: 12, y: Y(0), transform: `rotate(-90 12 ${Y(0)})`, 'text-anchor': 'middle' }, 'Drift (px)'));
    AX.forEach(([, c], a) => g.append(S('path', { d: curve(t.drift[a], X, Y), fill: 'none', stroke: c, 'stroke-width': 2, 'stroke-linejoin': 'round' })));
    const cross = S('line', { y1: T, y2: H - B, stroke: 'var(--dim)', visibility: 'hidden' });
    const dots = AX.map(([, c]) => S('circle', { r: 4.5, fill: c, stroke: 'var(--canvas)', 'stroke-width': 2, visibility: 'hidden' }));
    const hide = () => { E.noTip(); [cross, ...dots].forEach((e) => e.setAttribute('visibility', 'hidden')); };
    const move = (e) => {
      const r = g.getBoundingClientRect(), k = Math.min(r.width / W, r.height / H), x = (e.clientX - r.left - (r.width - W * k) / 2) / k;
      const i = Math.max(0, Math.min(n - 1, Math.round((x - L) / (W - L - R) * (n - 1)))), v = t.drift.map((a) => a[i]), cx = X(i / (n - 1));
      if (!E.num(v[0])) { hide(); return; }
      for (const a of ['x1', 'x2']) cross.setAttribute(a, cx);
      dots.forEach((d, a) => { d.setAttribute('cx', cx); d.setAttribute('cy', Y(v[a])); });
      [cross, ...dots].forEach((q) => q.setAttribute('visibility', 'visible'));
      E.tip(e, `line ${F.int(i / (n - 1) * lines)}\nx ${v[0].toFixed(1)} px\ny ${v[1].toFixed(1)} px`);
    };
    g.append(cross, ...dots, S('rect', { x: L, y: T, width: W - L - R, height: H - T - B, fill: 'transparent', onpointerleave: hide, onpointermove: move }));
    return E.el('div', { class: 'chart' }, g);
  };
  /** Lens distortion as lines on one tile. */
  E.lensChart = function (cam) {
    const [w, h] = cam.size, k = 560 / w, zoom = 25, n = (v) => v.toFixed(1);
    const g = S('svg', { viewBox: `-24 -24 608 ${n(h * k + 48)}`, role: 'img', 'aria-label': 'Lens distortion over one tile' },
      S('rect', { width: 560, height: n(h * k), rx: 4, class: 'tileShape' }));
    for (const [x, y, dx, dy] of cam.lens) {
      g.append(S('line', { x1: n(x * k), y1: n(y * k), x2: n((x + dx * zoom) * k), y2: n((y + dy * zoom) * k), stroke: 'var(--sx)', 'stroke-width': 2, 'stroke-linecap': 'round' }),
        S('circle', { cx: n(x * k), cy: n(y * k), r: 3, fill: 'var(--sx)' }),
        S('circle', { cx: n(x * k), cy: n(y * k), r: 16, fill: 'transparent', onpointermove: (e) => E.tip(e, `${F.px(Math.hypot(dx, dy))}\nx ${dx.toFixed(1)} px\ny ${dy.toFixed(1)} px`), onpointerleave: E.noTip }));
    }
    return E.el('div', { class: 'chart' }, g);
  };
  /** One number per tile, placed as in the mosaic; stronger color means a larger warp. */
  E.warpMap = function (qc) {
    const [H, W] = qc.shape, k = 760 / W, top = Math.max(...qc.camera.warp, 1e-6);
    const g = S('svg', { viewBox: `0 0 760 ${(H * k).toFixed(0)}`, role: 'img', 'aria-label': 'Size of the own warp of every tile' });
    qc.tiles.forEach((t, i) => {
      const v = qc.camera.warp[i], c = E.middle(t);
      g.append(S('polygon', { class: 'tileShape', points: t.outline.map((p) => p.map((q) => (q * k).toFixed(1)).join(',')).join(' ') }),
        S('polygon', { points: t.outline.map((p) => p.map((q) => (q * k).toFixed(1)).join(',')).join(' '), fill: 'var(--sx)', 'fill-opacity': (0.55 * v / top).toFixed(2), stroke: 'var(--border)', onpointermove: (e) => E.tip(e, `${t.label}\n${F.px(v)}`), onpointerleave: E.noTip }),
        S('text', { x: c[0] * k, y: c[1] * k + 5, style: 'font-size:14px;fill:var(--text)', 'text-anchor': 'middle', 'pointer-events': 'none' }, v.toFixed(1)));
    });
    return E.el('div', { class: 'chart' }, g);
  };
  E.driftLegend = () => E.el('div', { class: 'legend' }, AX.map(([n, c]) => E.el('span', null, E.el('i', { style: 'background:' + c }), n === 'x' ? 'x (right is positive)' : 'y (down is positive)')));
})();
