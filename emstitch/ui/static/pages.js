/* EasyStitch - the five pages. Each is (app) -> DOM element; `tick` refreshes live parts. */
(function () {
  'use strict';
  const E = window.ES, el = E.el, F = E.fmt;
  const P = E.pages = {};

  // ------------------------------------------------------------------ widgets (as in EasyMeta)
  const card = (title, aside, ...body) => el('section', { class: 'card' }, title && el('div', { class: 'cardHead' }, el('h3', null, title), aside), body);
  const kv = (rows) => el('table', { class: 'kv' }, rows.filter((r) => r && r[1] !== null && r[1] !== undefined && r[1] !== '').map(([k, v]) => el('tr', null, el('th', null, k), el('td', null, v))));
  const facts = (items) => el('div', { class: 'facts' }, items.filter(Boolean).map((i) => el('div', { class: 'fact' + (i.accent ? ' accent' : '') },
    el('div', { class: 'factLabel' }, i.label), el('div', { class: 'factValue' }, i.value), i.sub && el('div', { class: 'factSub', title: i.sub }, i.sub))));
  const grid = (head, rows) => el('div', { class: 'gridWrap' }, el('table', { class: 'grid compact' }, el('thead', null, el('tr', null, head.map((h) => el('th', null, h)))), el('tbody', null, rows)));
  const badge = (t, c) => el('span', { class: 'badge ' + (c || 'kind') }, t);
  const head = (title, ...sub) => el('div', { class: 'pageHead' }, el('h1', { class: 'pageTitle' }, title), el('div', { class: 'subtitle' }, sub));
  const check = (kind, title, detail) => el('div', { class: 'check ' + kind }, el('div', { class: 'checkIcon', 'aria-hidden': 'true' }, { warn: '!', ok: '✓', error: '×', info: 'i' }[kind]),
    el('div', null, el('div', { class: 'checkTitle' }, title), detail && el('div', { class: 'checkDetail dim' }, detail)));
  const sourceName = { atlas5: 'Atlas 5', serialem: 'SerialEM', tomo5: 'Tomo5 search map', pyfib: 'pyFIB', leica: 'Leica LAS X' };
  const vendorName = { atlas5: "Atlas's saved stitch", serialem: "SerialEM's own alignment", pyfib: "pyFIB's own stitch" };

  function statusBadge(app, d) {
    const j = app.jobOf(d.id);
    if (j && j.state === 'running') return badge('stitching', 'lm');
    if (j && j.state === 'waiting') return badge('waiting', 'kind');
    return d.image ? badge('stitched', 'good') : badge('not stitched yet', 'unk');
  }
  function notYet(app, d, what) {
    const j = app.jobOf(d.id), busy = j && (j.state === 'running' || j.state === 'waiting');
    const old = d.image && !d.qc;
    return el('div', { class: 'page' }, head(d.name, statusBadge(app, d)), el('div', { class: 'card empty' },
      el('h2', null, busy ? 'Stitching in progress' : old ? 'No quality data for this result' : 'Not stitched yet'),
      el('div', { class: 'dim' }, busy ? `${what} will appear here when it is done.` : old ? `It was made without EasyStitch. Stitch it again to see ${what.toLowerCase()}.` : `Stitch this mosaic to see ${what.toLowerCase()}.`),
      el('button', { class: 'primary', onclick: () => app.go('stitch', busy ? null : d.id) }, busy ? 'Show progress' : 'Stitch…')));
  }

  // ------------------------------------------------------------------ welcome
  P.welcome = (app) => el('div', { class: 'welcome' },
    el('div', { class: 'dropZone', role: 'button', tabindex: 0, onclick: () => app.chooseFolder(), onkeydown: (e) => { if (e.key === 'Enter') app.chooseFolder(); } },
      el('img', { src: 'easystitch.svg', alt: '', width: 72 }), el('h2', null, app.state.folder ? 'No mosaics found in this folder' : 'Open a folder with tiled mosaics'),
      el('div', null, 'Subfolders are searched too, so a whole session folder works.')),
    el('div', { class: 'formatList' },
      el('div', { class: 'card' }, el('h3', null, 'Atlas 5'), el('p', { class: 'dim' }, 'Region folders with a MosaicInfo .ve-mif file and Tile_r*-c*.tif images.')),
      el('div', { class: 'card' }, el('h3', null, 'SerialEM'), el('p', { class: 'dim' }, 'Montages saved as an .mrc stack with its .mrc.mdoc file.')),
      el('div', { class: 'card' }, el('h3', null, 'Tomo5'), el('p', { class: 'dim' }, 'Search maps from a Krios or Glacios: folders with a SearchMap.dm file and Tile_*.mrc images.')),
      el('div', { class: 'card' }, el('h3', null, 'Leica LAS X'), el('p', { class: 'dim' }, 'Tile scans in .lif files. Z stacks are turned into one image per tile.')),
      el('div', { class: 'card' }, el('h3', null, 'pyFIB'), el('p', { class: 'dim' }, 'Tile set folders with a tileset.json file and one image per tile.'))),
    el('p', { class: 'center dim small' }, E.copyright));

  // ------------------------------------------------------------------ overview
  P.overview = function (app, d) {
    const q = d.qc, i = d.info, nm = d.pixel_size_nm;
    const span = [0, 1].map((a) => Math.max(...d.tiles.map((t) => t.nominal[a] + t.size[a])));
    const size = q ? [q.shape[1], q.shape[0]] : span;
    const pic = d.image ? '/api/tile?' + new URLSearchParams({ id: d.id, k: app.image.shapes.length - 1, x: 0, y: 0, lo: Math.round(app.image.lo), hi: Math.round(app.image.hi), v: d.image.stamp })
      : d.preview ? '/api/preview?id=' + d.id : null;
    const preview = card(null, null, pic ? el('img', { class: 'previewImg', src: pic, alt: 'Small picture of the whole mosaic' }) : el('div', { class: 'previewEmpty dim' }, 'No preview'),
      el('div', { class: 'previewNote dim' }, d.image ? el('button', { class: 'linkBtn', onclick: () => app.go('mosaic') }, 'Open in the viewer') : pic ? 'Overview made by the microscope' : ''));
    const right = el('div', null, facts([
      { label: 'Tiles', value: F.int(d.tiles.length), sub: i.missing && i.missing.length ? `${i.missing.length} listed but not on disk` : `${F.int(d.tiles[0].size[0])} × ${F.int(d.tiles[0].size[1])} px each` },
      { label: 'Mosaic size', value: `${F.int(size[0])} × ${F.int(size[1])} px`, sub: `${F.len(size[0] * nm)} × ${F.len(size[1] * nm)}` },
      { label: 'Pixel size', value: F.len(nm) },
      q && { label: 'Typical join error', value: F.px(q.rendered.median), sub: `${F.len(q.rendered.median * nm)}, measured on the final image`, accent: true },
      q && { label: '95% of join spots within', value: F.px(q.rendered.p95), sub: `${F.len(q.rendered.p95 * nm)}, measured on the final image`, accent: true },
      q && { label: 'Brightness step at joins', value: `${F.int(q.step[1])} counts`, sub: q.step[0] === q.step[1] ? 'left as recorded' : `was ${F.int(q.step[0])}` },
    ]));
    const acq = card('Acquisition', null, kv([
      ['Beam', E.num(i.kv) ? `${+i.kv.toPrecision(3)} kV${E.num(i.current_na) ? `, ${+i.current_na.toPrecision(3)} nA` : ''}` : null], ['Microscope', i.microscope], ['Mode', i.mode], ['Objective', i.objective], ['Detector', i.detector],
      ['Z stack', i.slices ? `${i.slices} slices, ${i.z_step_um.toFixed(2)} µm apart` : null], ['Channels', i.channels > 1 ? F.int(i.channels) : null],
      ['Magnification', E.num(i.magnification) ? F.int(i.magnification) + '×' : null], ['Exposure', E.num(i.exposure_s) ? `${i.exposure_s} s` : null], ['Defocus', E.num(i.defocus_um) ? `${i.defocus_um.toFixed(1)} µm` : null],
      ['Dose', E.num(i.electrons_px) ? `${+i.electrons_px.toPrecision(2)} electrons per pixel` : null], ['Pixel values', i.value_scale > 1 ? `counts × ${i.value_scale}` : null], ['Gray values', q && q.inverted ? `Inverted: ${q.inverted} − original value` : null],
      ['Dwell time', E.num(i.dwell_us) ? `${+i.dwell_us.toPrecision(3)} µs${i.line_average > 1 ? `, ${i.line_average}× line average` : ''}` : null],
      ['Stage settle time', E.num(i.settle_s) ? `${i.settle_s} s` : null], ['Started', i.started && F.date(i.started)], ['Finished', i.finished && F.date(i.finished)],
      ['Software', i.software], ['Source', d.path], i.missing && i.missing.length ? ['Missing tiles', i.missing.join(', ')] : null]));
    const page = el('div', { class: 'page' }, head(d.name, d.source === 'leica' ? badge('LM', 'lm') : badge('EM', 'em'), badge(sourceName[d.source] || d.source), statusBadge(app, d), q && q.inverted && badge('inverted', 'kind')),
      el('div', { class: 'overviewGrid' }, preview, right));
    if (!d.image) { page.append(acq, el('button', { class: 'primary bigAction', onclick: () => app.go('stitch', d.id) }, 'Stitch this mosaic…')); return page; }
    const files = card('Files', el('button', { class: 'small', onclick: () => app.reveal() }, 'Open folder'), el('p', { class: 'small dim', style: 'margin:0 0 8px;word-break:break-all' }, d.output), kv((d.outputs || []).map((f) => [f.name, F.bytes(f.bytes)])));
    if (!q) { page.append(el('div', { class: 'twoCol' }, acq, files)); return page; }
    const rows = [['EasyStitch, final image', q.rendered], ['EasyStitch, left-out patches', q.heldout], ['One shift per tile, left-out patches', q.rigid], q.vendor && [vendorName[d.source] || 'Saved by the microscope', q.vendor]].filter(Boolean);
    page.append(el('div', { class: 'twoCol' },
      card('Needs a look', null, el('div', { class: 'checkList' }, q.flags.length ? q.flags.map((f) => check('warn', f)) : check('ok', 'Nothing flagged'))),
      card('Accuracy', null, grid(['Error at joins', 'Median', '95% within', 'Largest'], rows.map(([n, s]) => el('tr', null, el('td', null, n), [s.median, s.p95, s.max].map((v) => el('td', null, F.px(v)))))),
        el('p', { class: 'hint' }, '“Left-out patches” were kept out of the fit and then used to test it. A slow distortion shared by neighboring tiles cannot be seen at any join, so it is not in these numbers.'))),
      el('div', { class: 'twoCol' }, acq, files));
    return page;
  };

  // ------------------------------------------------------------------ stitch
  P.stitch = function (app) {
    const st = app.state, f = app.form || (app.form = { output: st.output, options: { ...st.options }, ids: new Set() });
    const usable = st.mosaics.filter((m) => !m.error);
    const btn = el('button', { class: 'primary bigAction' }), note = el('span', { class: 'dim' });
    const chosen = () => usable.filter((m) => f.ids.has(m.id) && !app.busy(m.id));
    const update = () => {
      const c = chosen(), raw = c.reduce((a, m) => a + m.raw, 0), z = st.size, t = f.options.format;
      const need = raw * ((t !== 'tiff' ? z.zarr : 0) + (t !== 'zarr' ? z.tiff : 0)) + (c.length ? Math.max(...c.map((m) => m.raw)) * (z.work + (t === 'tiff' ? z.zarr : 0)) : 0);
      btn.disabled = !c.length; btn.textContent = c.length ? `Stitch ${F.plural(c.length, 'mosaic')}` : 'Choose a mosaic';
      const tight = E.num(app.state.free) && need > app.state.free;
      note.className = tight ? 'errText' : 'dim';
      note.textContent = c.length ? `Needs about ${F.bytes(need)}${f.output === app.state.output && E.num(app.state.free) ? `; ${F.bytes(app.state.free)} free` : ''}.${tight ? ' There may not be enough space.' : ''}` : '';
    };
    btn.onclick = async () => {
      const c = chosen(), redo = f.output === app.state.output ? c.filter((m) => m.done) : [];
      if (redo.length && !(await app.confirm('Replace earlier results?', `${redo.map((m) => m.name).join(' and ')} ${redo.length === 1 ? 'has' : 'have'} been stitched into this folder before. The earlier files are replaced once the new ones are complete.`, 'Replace'))) return;
      btn.disabled = true;
      const r = await app.act('stitch', { ids: c.map((m) => m.id), output: f.output, options: f.options });
      if (r) { f.ids.clear(); f.output = r.output; app.render(); } else update();
    };
    const picks = usable.map((m) => {
      const busy = app.busy(m.id);
      return el('label', { class: 'pick' }, el('input', { type: 'checkbox', checked: f.ids.has(m.id) && !busy, disabled: busy, onchange: (e) => { if (e.target.checked) f.ids.add(m.id); else f.ids.delete(m.id); update(); } }),
        el('span', { class: 'grow' }, m.name, el('span', { class: 'dim' }, `  ${F.plural(m.tiles, 'tile')}`)), el('span', { class: 'small ' + (m.done && !busy ? 'okText' : 'dim') }, busy ? 'in the queue' : m.done ? 'stitched' : 'not stitched yet'));
    });
    const out = el('input', { type: 'text', value: f.output, 'aria-label': 'Results folder', spellcheck: 'false', oninput: (e) => { f.output = e.target.value; update(); } });
    const seg = el('div', { class: 'btnRow', role: 'group', 'aria-label': 'File types' });
    const drawSeg = () => seg.replaceChildren(...[['both', 'TIFF and Zarr'], ['tiff', 'TIFF only'], ['zarr', 'Zarr only']].map(([k, n]) => el('button', { class: 'seg' + (f.options.format === k ? ' on' : ''), 'aria-pressed': String(f.options.format === k), onclick: () => { f.options.format = k; drawSeg(); update(); } }, n)));
    drawSeg();
    const opt = (name, body, hint) => el('div', { class: 'opt' }, el('div', null, name), body, hint && el('div', { class: 'hint' }, hint));
    const number = (key, min, max, name) => el('input', { type: 'number', min, max, value: f.options[key], 'aria-label': name, onchange: (e) => { f.options[key] = +e.target.value; } });
    const select = (key, list, name) => el('select', { 'aria-label': name, onchange: (e) => { f.options[key] = e.target.value; } }, list.map(([v, n]) => el('option', { value: v, selected: f.options[key] === v }, n)));
    const jobs = el('div');
    const page = el('div', { class: 'page' }, head('Stitch'), jobs,
      el('div', { class: 'twoCol' }, card('Mosaics', null, picks), card('Options', null,
        opt('Results folder', el('div', { class: 'btnRow', style: 'flex-wrap:nowrap' }, out, el('button', { onclick: async () => { const p = await app.folderDialog('Choose the results folder', f.output, 'Use this folder'); if (p) { f.output = out.value = p; update(); } } }, 'Browse…')), 'Each mosaic gets its own folder inside.'),
        opt('File types', seg, 'TIFF opens in Fiji and QuPath, Zarr in napari and Python.'),
        usable.some((m) => m.slices > 1) && opt('Z stacks', select('projection', [['auto', 'Automatic'], ['focus', 'Best focus'], ['max', 'Maximum']], 'Z projection'), 'Best focus suits widefield images, maximum suits confocal. Automatic chooses by how the images were taken.'),
        usable.some((m) => m.channels > 1) && opt('Channel', number('channel', 1, 99, 'Channel number'), 'Which channel to stitch, counted from 1.'),
        opt('Brightness', el('label', { class: 'check2' }, el('input', { type: 'checkbox', checked: f.options.intensity, onchange: (e) => { f.options.intensity = e.target.checked; } }), 'Even out brightness between tiles'), 'Turn this off to keep gray values exactly as recorded.'),
        opt('Invert', el('label', { class: 'check2' }, el('input', { type: 'checkbox', checked: f.options.invert, onchange: (e) => { f.options.invert = e.target.checked; } }), 'Swap dark and bright'), 'Applies to all output files. Areas without image stay black.'),
        opt('Blend width', el('div', { class: 'btnRow' }, number('feather', 1, 400, 'Blend width in pixels'), 'px')),
        opt('Threads', number('workers', 1, st.cores, 'Number of threads'), `This computer has ${st.cores}. Stitching runs at low priority and never uses the GPU.`))),
      el('div', { class: 'startRow' }, btn, note));
    update();
    page.tick = () => drawJobs(app, jobs);
    page.tick();
    return page;
  };

  function drawJobs(app, box) {
    const all = app.state.jobs;
    box.replaceChildren(...(all.length ? [card('Progress', null, all.map((j) => {
      const run = j.state === 'running', now = j.stages.filter((s) => s.percent !== null).pop();
      const say = { waiting: 'Waiting for its turn', running: j.remaining ? F.about(j.remaining) + ' left' : 'Starting', done: `Done in ${F.time(j.elapsed)}`, cancelled: 'Cancelled', failed: 'Failed' }[j.state];
      const key = 'log' + j.id;
      return el('div', { class: 'job' }, el('div', { class: 'jobHead' }, el('div', null, el('strong', null, j.name), el('span', { class: j.state === 'failed' ? 'errText' : j.state === 'done' ? 'okText' : 'dim' }, '   ' + say)),
        run || j.state === 'waiting' ? el('button', { class: 'small', onclick: async () => { if (!run || (await app.confirm('Stop stitching?', `${j.name} will have to start over. Any earlier result is kept.`, 'Stop'))) app.act('cancel', { job: j.id }); } }, 'Cancel')
          : j.state === 'done' ? el('button', { class: 'small', onclick: () => app.select(j.mosaic, 'overview') }, 'Show result') : null),
      run && el('div', { class: 'bar', role: 'progressbar', 'aria-valuenow': Math.round(j.percent), 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-label': 'Progress of ' + j.name }, el('div', { style: `width:${j.percent}%` })),
      run && el('div', { class: 'stages' }, j.stages.map((s) => el('div', { class: 'stage' + (s === now && s.percent < 100 ? ' now' : s.percent === 100 ? ' done' : '') }, s.label, el('span', null, s.percent === null ? '' : s.percent === 100 ? '✓' : s.percent + '%')))),
      j.error && el('div', { class: 'notice' }, j.error),
      j.log.length ? el('details', { open: app.openLogs.has(key), ontoggle: (e) => { if (e.target.open) app.openLogs.add(key); else app.openLogs.delete(key); } }, el('summary', null, 'Details'), el('pre', { class: 'log' }, j.log.join('\n'))) : null);
    }))] : []));
    for (const p of box.querySelectorAll('.log')) p.scrollTop = p.scrollHeight;
  }

  // ------------------------------------------------------------------ mosaic viewer
  P.mosaic = function (app, d) {
    if (!d.image) return notYet(app, d, 'The mosaic');
    const im = app.image, saved = app.views[d.id] || (app.views[d.id] = { v: null, lo: im.lo, hi: im.hi, show: { joins: false, outlines: false, labels: false } });
    if (saved.stamp !== im.stamp) Object.assign(saved, { stamp: im.stamp, v: null, lo: im.lo, hi: im.hi });
    const box = el('div', { class: 'viewBox' }), view = new E.Viewer(box, d, im, saved.v, (v) => { saved.v = v; });
    view.lo = saved.lo; view.hi = saved.hi; view.show = saved.show;
    if (app.target) { view.mark = app.target; view.v = { x: app.target.at[0], y: app.target.at[1], s: 1 }; app.target = null; }
    const top = Math.min(65535, Math.max(im.hi * 1.6, im.hi + 1000));
    let wait;
    const push = () => { saved.lo = +lo.value; saved.hi = Math.max(+hi.value, saved.lo + 100); clearTimeout(wait); wait = setTimeout(() => view.setContrast(saved.lo, saved.hi), 120); };
    const range = (v, name) => el('input', { type: 'range', min: 0, max: top, step: 50, value: v, 'aria-label': name, oninput: push });
    const lo = range(saved.lo, 'Black level'), hi = range(saved.hi, 'White level');
    const toggle = (k, n) => el('label', null, el('input', { type: 'checkbox', checked: saved.show[k], disabled: !d.qc, onchange: (e) => { saved.show[k] = e.target.checked; view.draw(); } }), n);
    const b = (t, title, f) => el('button', { class: 'small', title, 'aria-label': title, onclick: f }, t);
    const bar = el('div', { class: 'viewBar' },
      el('div', { class: 'group' }, b('Fit', 'Show the whole mosaic (0)', () => view.fit()), b('100%', 'One image pixel per screen pixel', () => view.goTo(view.v.x, view.v.y, 1)), b('−', 'Zoom out', () => view.zoom(1 / 1.5)), b('+', 'Zoom in', () => view.zoom(1.5))),
      el('div', { class: 'group' }, toggle('joins', 'Joins'), toggle('outlines', 'Tile outlines'), toggle('labels', 'Tile names')),
      el('div', { class: 'group' }, el('label', null, 'Black', lo), el('label', null, 'White', hi), b('Auto', 'Automatic contrast', () => { lo.value = im.lo; hi.value = im.hi; push(); })),
      b('Save view (.png)', 'Save what is on screen, with the scale bar', () => view.save()));
    const page = el('div', { style: 'display:contents' }, bar, box);
    page.full = true;
    page.leave = () => { clearTimeout(wait); view.destroy(); };
    return page;
  };

  // ------------------------------------------------------------------ joins
  P.joins = function (app, d) {
    const q = d.qc;
    if (!q) return notYet(app, d, 'Join errors');
    const key = app.joinKey || 'rendered', val = (s) => (E.num(s[key]) ? s[key] : -1);
    const list = q.seams.filter((s) => s.line).sort((a, b) => val(b) - val(a)), lost = q.seams.filter((s) => !s.line);
    const open = (s) => { app.target = s; app.go('mosaic'); };
    const rows = new Map(list.map((s) => [s, el('tr', { class: 'go', tabindex: 0, onclick: () => open(s), onkeydown: (e) => { if (e.key === 'Enter') open(s); } },
      el('td', null, E.joinName(q, s)), el('td', null, F.px(s.rendered)), el('td', null, F.px(s.p95)), el('td', null, F.int(s.n)))]));
    const hot = (s) => { for (const [k, r] of rows) r.classList.toggle('hot', k === s); };
    const seg = (k, n) => el('button', { class: 'seg' + (key === k ? ' on' : ''), 'aria-pressed': String(key === k), onclick: () => { app.joinKey = k; app.render(); } }, n);
    return el('div', { class: 'page' }, head('Joins', el('span', { class: 'dim' }, 'Click a join to see it at full resolution.')),
      el('div', { class: 'btnRow', style: 'margin-bottom:14px' }, el('span', { class: 'dim' }, 'Color and sort by'), seg('rendered', 'Final image, worst spot'), seg('p95', 'Left-out patches, 95%')),
      el('div', { class: 'twoCol' }, card('Map', null, E.joinMap(q, key, open, hot), E.errLegend()),
        card('All joins, worst first', null, grid(['Join', 'Final image', 'Left-out', 'Matches'], [...rows.values()]),
          lost.length ? el('p', { class: 'hint' }, `No usable match in ${F.plural(lost.length, 'overlap')}, so ${lost.length === 1 ? 'it was' : 'they were'} not used: ${lost.slice(0, 12).map((s) => E.joinName(q, s)).join(', ')}${lost.length > 12 ? ` and ${lost.length - 12} more (see seams.csv)` : ''}.`) : null)));
  };

  // ------------------------------------------------------------------ drift
  P.drift = function (app, d) {
    const q = d.qc;
    if (!q) return notYet(app, d, 'Drift curves');
    if (q.camera) return el('div', { class: 'page' }, head('Distortion', el('span', { class: 'dim' }, 'Camera images are recorded all at once, so there is no drift within a tile. These are the bends EasyStitch corrects instead.')),
      el('div', { class: 'twoCol' },
        card('Lens distortion', null, E.lensChart(q.camera), el('p', { class: 'hint' }, 'The same in every tile. Lines show which way and how far each point is moved, drawn 25 times too long.')),
        card('Each tile on its own', null, E.warpMap(q), el('p', { class: 'hint' }, 'Typical size of the rotation, stretch and bending of each tile, in px. Thin sections change shape a little under the beam, and refocusing changes the magnification.'))));
    if (!q.tiles.some((t) => t.drift)) return el('div', { class: 'page' }, head('Drift'), card(null, null, el('p', null, 'This result holds no drift curves.')));
    const i = Math.min(app.driftTile || 0, q.tiles.length - 1), t = q.tiles[i];
    return el('div', { class: 'page' }, head('Drift', el('span', { class: 'dim' }, 'How far the sample moved while each tile was being scanned. This is what EasyStitch corrects.')),
      card(`Tile ${t.label}`, E.driftLegend(), E.driftChart(q, t)),
      card('All tiles', el('span', { class: 'dim small' }, 'Same scale everywhere. Click a tile to enlarge it.'), E.driftGrid(q, i, (n) => { app.driftTile = n; app.render(true); })));
  };
})();
