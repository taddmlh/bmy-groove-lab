// stem slots test: two stems kept per song (Demucs under key, BMY under key|bmy); open, switch, check the label
const puppeteer = require('/opt/npm-tools/node_modules/puppeteer');
const fs = require('fs'), path = require('path');
const REPO = '/home/claude/repo', NM = '/tmp/gltest/node_modules', F = '/tmp/gltest/test.m4a';
const types = { '.js': 'text/javascript', '.html': 'text/html', '.wasm': 'application/wasm', '.json': 'application/json', '.webmanifest': 'application/json', '.css': 'text/css' };
const wait = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const b = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'new', protocolTimeout: 600000, args: ['--no-sandbox', '--autoplay-policy=no-user-gesture-required'] });
  const p = await b.newPage(); await p.setRequestInterception(true);
  p.on('pageerror', e => console.log('PAGEERROR', String(e).slice(0, 300)));
  p.on('request', r => {
    const u = new URL(r.url()); let f = null;
    if (u.hostname === 'cdn.jsdelivr.net') { const m = u.pathname.match(/^\/npm\/((?:@[^/]+\/)?[^@/]+)@[^/]+\/(.*)$/); if (m) f = path.join(NM, m[1], m[2]); }
    else if (u.hostname === 'localhost') f = path.join(REPO, u.pathname === '/' ? 'index.html' : u.pathname);
    if (f && fs.existsSync(f) && fs.statSync(f).isFile()) return r.respond({ status: 200, contentType: types[path.extname(f)] || 'application/octet-stream', body: fs.readFileSync(f) });
    r.respond({ status: 404, body: 'nf' });
  });
  const open = async () => { await p.goto('http://localhost/index.html?nosw&nodemucs', { waitUntil: 'domcontentloaded' }); await wait(2500); await (await p.$('#file')).uploadFile(F); await wait(15000); };
  const label = () => p.evaluate(() => ['stemLabel', 'trackA', 'trackB'].map(i => document.getElementById(i).textContent).join(' | ') + ' | B row ' + (document.getElementById('wDrumsB').parentElement.className || 'shown'));
  await open();
  const key = await p.evaluate(() => new Promise(res => { const r = indexedDB.open('bmy-groove-lab'); r.onsuccess = () => { const q = r.result.transaction('songs').objectStore('songs').getAllKeys(); q.onsuccess = () => res(q.result[0]); }; }));
  await p.evaluate(k => new Promise(res => { const r = indexedDB.open('bmy-groove-lab'); r.onsuccess = () => { const t = r.result.transaction('stems', 'readwrite'), s = t.objectStore('stems');
    const reg = v => [{ a: 0, b: 100, L: new Float32Array(88200).fill(v), R: new Float32Array(88200).fill(v) }];
    s.put({ key: k, regions: reg(0.1), sep: 'Demucs' }); s.put({ key: k + '|bmy', regions: reg(0.2), sep: 'BMY research v4_c' });
    const so = r.result.transaction('songs', 'readwrite').objectStore('songs'), q = so.get(k);
    q.onsuccess = () => { const rec = q.result, st = rec.state, pat = n => [[0, { cells: [{ lane: 'kick', step: 0, velocity: 100 }], notes: [n] }]];
      Object.assign(st, { marks: [0], tab: 0, patterns: pat('FROM-DEMUCS'), transSep: 'demucs', trans: { bmy: { hits: [], flux: [], patterns: pat('FROM-BMY'), swing: { type: 'Off', depth: 0 }, tab: 0 } } });
      so.put(rec); };
    t.oncomplete = () => setTimeout(res, 300); }; }), key);
  const notes = () => p.evaluate(() => document.getElementById('patNotes').textContent + ' | A ' + document.getElementById('transA').className + ' | B ' + document.getElementById('transB').className);
  await p.evaluate(() => caches.open('bmy-groove-lab-models-v1').then(c => c.put(new URL('local/bmy/manifest.json', location.href).href, new Response('{}'))));
  await open(); console.log('open (Demucs) ->', await notes());
  await p.click('#transB'); await wait(2000); console.log('Patterns from B ->', await notes());
  await p.click('#transA'); await wait(2000); console.log('Patterns from A ->', await notes());
  await p.click('#transB'); await wait(2000); await open(); console.log('reopened while on B ->', await notes());
  console.log(await p.evaluate(() => (localStorage.getItem('bmyGLLog') || '').split('\n').slice(-6).join('\n')));
  await p.setViewport({ width: 1180, height: 820 }); await wait(800); await p.screenshot({ path: '/tmp/gltest/shot.png' });
  await b.close();
})();
