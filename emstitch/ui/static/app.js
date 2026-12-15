/* EasyStitch - window logic: which mosaic and page are shown, polling, dialogs. */
(function () {
  'use strict';
  const E = window.ES, el = E.el, F = E.fmt, $ = (id) => document.getElementById(id);
  const PAGES = [['overview', 'Overview'], ['stitch', 'Stitch'], ['mosaic', 'Mosaic'], ['joins', 'Joins'], ['drift', 'Drift']];

  const app = {
    state: { mosaics: [], jobs: [] }, sel: null, page: 'overview', detail: null, image: null,
    views: {}, openLogs: new Set(), target: null,

    jobOf(id) { return app.state.jobs.find((j) => j.mosaic === id); },
    busy(id) { const j = app.jobOf(id); return !!j && (j.state === 'waiting' || j.state === 'running'); },
    say(text, bad) { $('statusLeft').textContent = text; $('statusLeft').className = bad ? 'errText' : ''; },

    /** Send an action; problems are shown, and null is returned. */
    async act(name, body) {
      try { const r = await E.post(name, body); if (r.mosaics && app.take(r)) await app.load(); else if (r.mosaics) app.refresh(); return r; } catch (e) { app.trouble(e); return null; }
    },
    trouble(e) {
      if (e.offline) { app.offline(); return; }
      app.say(e.message, true);
      app.message('That did not work', e.message);
    },
    offline() {
      if (app.down) return;
      app.down = true;
      app.say('Not connected', true);
      app.message('EasyStitch has stopped', 'Close this window and start EasyStitch again. Finished results are safe.');
    },

    /** Take a new state from the server; returns true if the shown mosaic changed on disk. */
    take(s) {
      const before = app.item();
      app.state = s; app.down = false;
      if (!s.mosaics.some((m) => m.id === app.sel)) app.sel = (s.mosaics.find((m) => !m.error) || s.mosaics[0] || {}).id || null;
      app.chrome();
      const now = app.item();
      return (before && before.stamp) !== (now && now.stamp) || (before && before.id) !== (now && now.id);
    },
    item() { return app.state.mosaics.find((m) => m.id === app.sel) || null; },

    chrome() {
      const s = app.state, it = app.item(), run = s.jobs.find((j) => j.state === 'running');
      $('fileField').textContent = s.folder || 'No folder open';
      $('btnResults').disabled = !(it && it.done); $('btnStitch').disabled = !s.mosaics.some((m) => !m.error);
      if (it) { document.querySelector('[data-action=report]').href = '/report?id=' + it.id; document.querySelector('[data-action=csv]').href = '/seams.csv?id=' + it.id; }
      $('navButtons').replaceChildren(...PAGES.map(([k, n]) => el('button', { class: 'navBtn' + (app.page === k && it ? ' on' : ''), disabled: !it, 'aria-current': app.page === k ? 'page' : null, onclick: () => app.go(k) }, k === 'drift' && it && it.scanned === false ? 'Distortion' : n,
        k === 'stitch' && run ? el('span', { class: 'count' }, Math.round(run.percent) + '%') : null)));
      $('filesCount').textContent = s.mosaics.length ? `${F.plural(s.mosaics.length, 'mosaic')} in this folder${s.cut ? ' (large folder, search cut short)' : ''}` : 'none open';
      $('filesList').replaceChildren(...s.mosaics.map((m) => {
        const j = app.jobOf(m.id), st = m.error ? ['cannot be read', 'bad'] : j && j.state === 'running' ? [`stitching, ${Math.round(j.percent)}%`, 'run'] : j && j.state === 'waiting' ? ['waiting', 'run']
          : j && j.state === 'failed' ? ['failed', 'bad'] : m.done ? ['stitched', 'good'] : ['not stitched yet', ''];
        return el('button', { class: 'fileBtn' + (m.id === app.sel ? ' on' : ''), title: m.path, onclick: () => app.select(m.id) }, el('span', { class: 'fileName' }, m.name), el('span', { class: 'fileMeta ' + st[1] }, (m.error ? '' : m.tiles + ' tiles · ') + st[0]));
      }));
      $('statusRight').textContent = `v${s.version || ''} · ${E.copyright}`;
      app.say(run ? `Stitching ${run.name}: ${Math.round(run.percent)}%${run.remaining ? ', ' + F.about(run.remaining) + ' left' : ''}` : 'Ready');
      document.title = run ? `${Math.round(run.percent)}% · EasyStitch` : 'EasyStitch';
    },

    async load() {                       // details of the selected mosaic
      const id = app.sel, it = app.item();
      app.detail = app.image = null;
      if (id && !it.error) {
        try {
          const d = await E.get('mosaic', { id }), im = d.image ? await E.get('image', { id }) : null;
          if (app.sel !== id) return;
          if (im) d.image.stamp = im.stamp;
          app.detail = d; app.image = im;
        } catch (e) { if (app.sel === id) app.trouble(e); return; }
      }
      app.render();
    },
    select(id, page) { app.target = null; app.sel = id; if (page) app.page = page; app.chrome(); return app.load(); },
    go(page, pick) {
      if (page === 'stitch') { app.form = app.form || { output: app.state.output, options: { ...app.state.options }, ids: new Set() }; if (pick) app.form.ids.add(pick); }
      app.page = page; app.chrome(); app.render();
    },
    render(keepScroll) {
      const box = $('page'), top = box.scrollTop, it = app.item();
      E.noTip();
      if (app.view && app.view.leave) app.view.leave();
      let v;
      if (!it) v = E.pages.welcome(app);
      else if (app.page === 'stitch') v = E.pages.stitch(app);
      else if (it.error) v = el('div', { class: 'page' }, el('h1', { class: 'pageTitle' }, it.name), el('div', { class: 'card errorCard' }, el('h3', null, 'This mosaic cannot be read'), el('pre', null, it.error)));
      else if (!app.detail) v = el('p', { class: 'dim' }, 'Loading…');
      else v = E.pages[app.page](app, app.detail);
      app.view = v; app.drawn = app.jobKey();
      box.className = v.full ? 'full' : '';
      box.replaceChildren(v);
      box.scrollTop = keepScroll ? top : 0;
    },
    jobKey() { return app.state.jobs.map((j) => j.id + j.state).join(); },
    /** Bring the page up to date with the jobs, redrawing it only when one changed state. */
    refresh() {
      if (app.drawn !== app.jobKey() && !(app.view && app.view.full)) app.render(true);
      else if (app.view && app.view.tick) app.view.tick();
    },
    reveal() { app.act('reveal', { id: app.sel }); },

    async poll() {
      try {
        if (app.take(await E.get('state'))) await app.load(); else app.refresh();
      } catch (e) { if (e.offline) app.offline(); }
      const live = app.state.jobs.some((j) => j.state === 'running' || j.state === 'waiting');
      setTimeout(app.poll, app.down ? 5000 : live ? 1000 : 15000);
    },

    // ---------------------------------------------------------------- dialogs
    dialog(title, body, buttons) {       // resolves with the value of the button, or null
      return new Promise((done) => {
        const d = el('dialog', { 'aria-label': title }, el('h3', null, title), body, el('div', { class: 'dlgFoot' }, el('span', { class: 'dim small' }), el('div', { class: 'btnRow' },
          buttons.map(([t, v, main]) => el('button', { class: main ? 'primary' : '', autofocus: main, onclick: () => { d.result = typeof v === 'function' ? v() : v; d.close(); } }, t)))));
        d.addEventListener('close', () => { d.remove(); done(d.result === undefined ? null : d.result); });
        document.body.append(d); d.showModal();
      });
    },
    confirm(title, text, yes) { return app.dialog(title, el('p', null, text), [['Cancel', false], [yes, true, true]]); },
    message(title, text) { return app.dialog(title, el('p', null, text), [['OK', true, true]]); },

    folderDialog(title, start, yes) {
      let path = null;
      const field = el('input', { type: 'text', 'aria-label': 'Folder path', spellcheck: 'false', placeholder: 'Paste a path or pick below' });
      const drives = el('div', { class: 'drives' }), dirs = el('div', { class: 'dirs' }), info = el('p', { class: 'dim small', style: 'margin:8px 0 0' });
      const show = async (p) => {
        try {
          const r = await E.get('browse', p ? { path: p } : {});
          path = r.path; field.value = path || '';
          drives.replaceChildren(...r.drives.map((d) => el('button', { class: 'small', onclick: () => show(d) }, d)));
          const sep = path && (path.endsWith('\\') || path.endsWith('/')) ? '' : path && path.includes('/') ? '/' : '\\';
          dirs.replaceChildren(...(path ? [r.parent && el('button', { onclick: () => show(r.parent) }, '↑ Up one folder'), ...r.folders.map((f) => el('button', { onclick: () => show(path + sep + f) }, f))].filter(Boolean) : []));
          dirs.scrollTop = 0; info.className = 'dim small';
          info.textContent = !path ? 'Choose a drive.' : r.mosaics ? `${F.plural(r.mosaics, 'mosaic')} directly in this folder.` : `${F.plural(r.folders.length, 'subfolder')}.`;
        } catch (e) { info.className = 'errText small'; info.textContent = e.message; if (!path && p) show(null); }
      };
      field.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); show(field.value.trim().replace(/^"|"$/g, '')); } });
      show(start || null);
      return app.dialog(title, el('div', null, el('div', { class: 'pathRow' }, field, el('button', { onclick: () => show(field.value.trim().replace(/^"|"$/g, '')) }, 'Go')), drives, dirs, info), [['Cancel', null], [yes, () => field.value.trim() || null, true]]);
    },
    async chooseFolder() {
      if (document.querySelector('dialog')) return;
      const p = await app.folderDialog('Open folder', app.state.folder, 'Open');
      if (!p) return;
      app.say('Looking for mosaics…');
      const r = await app.act('open', { folder: p });
      if (r) { app.form = null; app.page = 'overview'; app.chrome(); await app.load(); }
    },
  };
  E.app = app;

  // ------------------------------------------------------------------ wiring
  $('fileField').onclick = $('btnOpen').onclick = () => app.chooseFolder();
  $('btnStitch').onclick = () => app.go('stitch', app.sel && !app.item().error ? app.sel : null);
  const menu = $('resultsMenu'), mbtn = $('btnResults'), setMenu = (on) => { menu.classList.toggle('show', on); mbtn.setAttribute('aria-expanded', String(on)); };
  mbtn.onclick = (e) => { e.stopPropagation(); setMenu(!menu.classList.contains('show')); };
  document.addEventListener('click', () => setMenu(false));
  menu.querySelector('[data-action=folder]').onclick = () => app.reveal();
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') setMenu(false);
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'o') { e.preventDefault(); app.chooseFolder(); }
  });
  (async () => {
    try { app.take(await E.get('state')); await app.load(); } catch (e) { app.trouble(e); }
    setTimeout(app.poll, 1000);
  })();
})();
