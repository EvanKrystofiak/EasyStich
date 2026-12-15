/* EasyStitch - pan and zoom viewer for a finished mosaic, fed by /api/tile. */
(function () {
  'use strict';
  const E = window.ES, F = E.fmt;

  class Viewer {
    /** d: mosaic details, im: answer of /api/image, view: remembered position or null */
    constructor(box, d, im, view, onmove) {
      this.box = box; this.d = d; this.im = im; this.qc = d.qc; this.onmove = onmove;
      this.canvas = E.el('canvas', { tabindex: 0, 'aria-label': 'Stitched mosaic. Drag to move, scroll to zoom; arrow keys, plus and minus also work.' });
      this.read = E.el('div', { class: 'viewRead' });
      box.append(this.canvas, this.read);
      this.g = this.canvas.getContext('2d');
      this.h = im.shapes[0][0]; this.w = im.shapes[0][1];
      this.tiles = new Map(); this.lo = im.lo; this.hi = im.hi;
      this.show = { joins: false, outlines: false, labels: false };
      this.mark = null; this.mouse = null;
      this.v = view;                          // center in mosaic px; s = canvas px per mosaic px
      this.bind();
      this.ro = new ResizeObserver(() => this.resize());
      this.ro.observe(box);
    }
    destroy() { this.dead = true; this.ro.disconnect(); for (const t of this.tiles.values()) { t.img.onload = t.img.onerror = null; t.img.src = ''; } }
    resize() {
      const r = this.box.getBoundingClientRect();
      this.dpr = window.devicePixelRatio || 1;
      this.canvas.width = Math.max(1, Math.round(r.width * this.dpr)); this.canvas.height = Math.max(1, Math.round(r.height * this.dpr));
      if (!this.v) this.fit(); else this.draw();
    }
    fitScale() { return 0.97 * Math.min(this.canvas.width / this.w, this.canvas.height / this.h); }
    fit() { this.v = { x: this.w / 2, y: this.h / 2, s: this.fitScale() }; this.draw(); }
    goTo(x, y, s) { this.v = { x, y, s: s || 1 }; this.draw(); }
    zoom(f, cx, cy) {
      const W = this.canvas.width, H = this.canvas.height, v = this.v;
      if (cx === undefined) { cx = W / 2; cy = H / 2; }
      const s = Math.min(8, Math.max(this.fitScale() / 2, v.s * f));
      const mx = v.x + (cx - W / 2) / v.s, my = v.y + (cy - H / 2) / v.s;
      this.v = { s, x: mx - (cx - W / 2) / s, y: my - (cy - H / 2) / s };
      this.draw();
    }
    pan(dx, dy) {
      const v = this.v, keep = (c, n) => Math.min(n, Math.max(0, c));
      this.v = { s: v.s, x: keep(v.x - dx / v.s, this.w), y: keep(v.y - dy / v.s, this.h) };
      this.draw();
    }
    bind() {
      const c = this.canvas, ptr = new Map();
      let pinch = 0;
      const at = (e) => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) * this.dpr, (e.clientY - r.top) * this.dpr]; };
      const spread = () => { const [a, b] = [...ptr.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };
      c.addEventListener('pointerdown', (e) => { c.setPointerCapture(e.pointerId); ptr.set(e.pointerId, at(e)); c.classList.add('drag'); if (ptr.size === 2) pinch = spread(); });
      c.addEventListener('pointermove', (e) => {
        const p = at(e), o = ptr.get(e.pointerId);
        this.mouse = p;
        if (!o) { this.readout(); return; }
        ptr.set(e.pointerId, p);
        if (ptr.size === 2) {
          const [a, b] = [...ptr.values()], n = spread();
          if (pinch > 0) this.zoom(n / pinch, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
          pinch = n;
        } else if (ptr.size === 1) this.pan(p[0] - o[0], p[1] - o[1]);
      });
      const up = (e) => { ptr.delete(e.pointerId); if (!ptr.size) c.classList.remove('drag'); };
      c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
      c.addEventListener('pointerleave', () => { this.mouse = null; this.readout(); });
      c.addEventListener('wheel', (e) => { e.preventDefault(); const p = at(e); this.zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0016)), p[0], p[1]); }, { passive: false });
      c.addEventListener('dblclick', (e) => { const p = at(e); this.zoom(2, p[0], p[1]); });
      c.addEventListener('keydown', (e) => {
        const n = 90 * this.dpr, k = { ArrowLeft: [n, 0], ArrowRight: [-n, 0], ArrowUp: [0, n], ArrowDown: [0, -n] }[e.key];
        if (e.ctrlKey || e.metaKey) return;
        if (k) this.pan(...k);
        else if (e.key === '+' || e.key === '=') this.zoom(1.4);
        else if (e.key === '-') this.zoom(1 / 1.4);
        else if (e.key === '0') this.fit();
        else return;
        e.preventDefault();
      });
    }
    setContrast(lo, hi) {                     // keep showing the old tiles until the new ones arrive
      this.lo = lo; this.hi = hi;
      if (!this.old || [...this.tiles.values()].some((t) => t.ok)) this.old = this.tiles;
      this.tiles = new Map(); this.draw();
    }
    draw() {
      if (this.queued || this.dead) return;
      this.queued = true;
      requestAnimationFrame(() => { this.queued = false; if (!this.dead) this.paint(); });
    }
    tile(k, x, y, load) {
      const key = k + '/' + x + '/' + y;
      let t = this.tiles.get(key);
      if (t) { this.tiles.delete(key); this.tiles.set(key, t); } else if (load) {
        t = { img: new Image(), ok: false };
        t.img.onload = () => { t.ok = true; this.draw(); };
        t.img.onerror = () => { t.failed = true; };
        t.img.src = '/api/tile?' + new URLSearchParams({ id: this.d.id, k, x, y, lo: Math.round(this.lo), hi: Math.round(this.hi), v: this.im.stamp });
        this.tiles.set(key, t);
      }
      if (t && t.ok) return t.img;
      const o = this.old && this.old.get(key);
      return o && o.ok ? o.img : null;
    }
    paint() {
      const { g, v } = this, W = this.canvas.width, H = this.canvas.height, T = this.im.tile, n = this.im.shapes.length;
      g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
      const X = (x) => (x - v.x) * v.s + W / 2, Y = (y) => (y - v.y) * v.s + H / 2;
      const best = Math.min(n - 1, Math.max(0, Math.floor(Math.log2(1 / v.s) + 0.35)));
      g.imageSmoothingEnabled = v.s < 2; g.imageSmoothingQuality = 'high';
      const x0 = v.x - W / 2 / v.s, x1 = v.x + W / 2 / v.s, y0 = v.y - H / 2 / v.s, y1 = v.y + H / 2 / v.s;
      // coarse levels first, so something is on screen while sharper tiles arrive
      for (let k = n - 1; k >= best; k--) {
        const f = 2 ** k, [h, w] = this.im.shapes[k];
        for (let ty = Math.max(0, Math.floor(y0 / f / T)); ty * T < Math.min(h, y1 / f); ty++) {
          for (let tx = Math.max(0, Math.floor(x0 / f / T)); tx * T < Math.min(w, x1 / f); tx++) {
            const im = this.tile(k, tx, ty, k === best || k === n - 1);
            if (!im) continue;
            const a = Math.round(X(tx * T * f)), b = Math.round(Y(ty * T * f));
            g.drawImage(im, a, b, Math.round(X((tx * T + im.width) * f)) - a, Math.round(Y((ty * T + im.height) * f)) - b);
          }
        }
      }
      while (this.tiles.size > 160) { const [key, t] = this.tiles.entries().next().value; t.img.onload = null; this.tiles.delete(key); }
      if (this.old && [...this.tiles.values()].every((t) => t.ok || t.failed)) this.old = null;
      this.overlay(g, X, Y);
      this.scaleBar(g, W, H);
      this.readout();
      if (this.onmove) this.onmove(this.v);
    }
    overlay(g, X, Y) {
      if (!this.qc) return;
      const p = this.dpr;
      g.lineJoin = g.lineCap = 'round';
      const stroke = (col, w) => { g.strokeStyle = 'rgba(0,0,0,.65)'; g.lineWidth = (w + 2.5) * p; g.stroke(); g.strokeStyle = col; g.lineWidth = w * p; g.stroke(); };
      if (this.show.outlines) for (const t of this.qc.tiles) {
        g.beginPath(); t.outline.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)))); g.closePath();
        stroke('#e3b341', 1.2);
      }
      if (this.show.joins) for (const s of this.qc.seams) if (s.line) {
        g.beginPath(); g.moveTo(X(s.line[0]), Y(s.line[1])); g.lineTo(X(s.line[2]), Y(s.line[3]));
        stroke(E.num(s.rendered) ? E.errColor(s.rendered) : '#9aa3b2', 3);
      }
      if (this.mark && this.mark.line && this.v.s > 0.3) {      // ticks either side, so the join itself stays visible
        const s = this.mark, x = X(s.at[0]), y = Y(s.at[1]), a = 130 * p, b = 175 * p, v = s.axis === 0;
        g.beginPath();
        for (const d of [-1, 1]) { g.moveTo(v ? x : x + d * a, v ? y + d * a : y); g.lineTo(v ? x : x + d * b, v ? y + d * b : y); }
        stroke('#3ad9c7', 3);
      }
      if (this.show.labels) {
        g.font = `600 ${13 * p}px "Segoe UI", sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle';
        for (const t of this.qc.tiles) {
          if (!t.outline.length) continue;
          const [cx, cy] = E.middle(t), x = X(cx), y = Y(cy);
          g.lineWidth = 4 * p; g.strokeStyle = 'rgba(0,0,0,.75)'; g.strokeText(t.label, x, y); g.fillStyle = '#e7ebf2'; g.fillText(t.label, x, y);
        }
      }
    }
    scaleBar(g, W, H) {
      const p = this.dpr, nm = this.d.pixel_size_nm / this.v.s, want = 160 * p * nm, e = 10 ** Math.floor(Math.log10(want));
      const len = [5, 2, 1].map((m) => m * e).find((l) => l <= want), w = len / nm, text = F.len(len);
      g.font = `600 ${14 * p}px "Segoe UI", sans-serif`;
      const bw = Math.max(w, g.measureText(text).width) + 20 * p, x = W - 10 * p - bw, y = H - 10 * p;
      g.fillStyle = 'rgba(0,0,0,.6)'; g.fillRect(x, y - 38 * p, bw, 38 * p);
      g.fillStyle = '#fff'; g.fillRect(x + (bw - w) / 2, y - 12 * p, w, 4 * p);
      g.textAlign = 'center'; g.textBaseline = 'alphabetic'; g.fillText(text, x + bw / 2, y - 19 * p);
    }
    readout() {
      if (!this.v) return;
      const um = this.d.pixel_size_nm / 1000, z = this.v.s * 100;
      let s = (z >= 10 ? Math.round(z) : z.toFixed(1)) + '%';
      if (this.mouse) {
        const x = this.v.x + (this.mouse[0] - this.canvas.width / 2) / this.v.s, y = this.v.y + (this.mouse[1] - this.canvas.height / 2) / this.v.s;
        s += `   x ${(x * um).toFixed(1)} µm   y ${(y * um).toFixed(1)} µm`;
      }
      this.read.textContent = s;
    }
    save() {
      this.paint();
      this.canvas.toBlob((b) => {
        const a = E.el('a', { href: URL.createObjectURL(b), download: `${this.d.name}_x${Math.round(this.v.x)}_y${Math.round(this.v.y)}.png` });
        a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      }, 'image/png');
    }
  }
  E.Viewer = Viewer;
})();
