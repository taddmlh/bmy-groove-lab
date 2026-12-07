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
  const label = () => p.evaluate(() => document.getElementById('stemLabel').textContent);
  await open();
  const key = await p.evaluate(() => new Promise(res => { const r = indexedDB.open('bmy-groove-lab'); r.onsuccess = () => { const q = r.result.transaction('songs').objectStore('songs').getAllKeys(); q.onsuccess = () => res(q.result[0]); }; }));
  console.log('song key', key);
  await p.evaluate(k => new Promise(res => { const r = indexedDB.open('bmy-groove-lab'); r.onsuccess = () => { const t = r.result.transaction('stems', 'readwrite'), s = t.objectStore('stems');
    const reg = v => [{ a: 0, b: 2, L: new Float32Array(88200).fill(v), R: new Float32Array(88200).fill(v) }];
    s.put({ key: k, regions: reg(0.1), sep: 'Demucs' }); s.put({ key: k + '|bmy', regions: reg(0.2), sep: 'BMY research v4_c' }); t.oncomplete = res; }; }), key);
  await open(); console.log('Demucs selected ->', JSON.stringify(await label()));
  await p.evaluate(() => localStorage.setItem('bmyGLSep', 'bmy')); await open(); console.log('BMY selected ->', JSON.stringify(await label()));
  await p.select('#sepSel', 'demucs'); await wait(3000); console.log('switched to Demucs ->', JSON.stringify(await label()));
  await p.click('#compare'); await wait(1500);
  console.log('compare ->', JSON.stringify(await p.evaluate(() => [document.getElementById('drumsTrack').textContent, document.getElementById('cmpTrack').textContent, document.getElementById('cmpRow').className, document.getElementById('abSwap').textContent])));
  await p.click('#abSwap'); await wait(300);
  console.log('hear B ->', JSON.stringify(await p.evaluate(() => [document.getElementById('drumsTrack').textContent, document.getElementById('cmpTrack').textContent])));
  await p.click('#play'); await wait(1500); await p.click('#abSwap'); await wait(500); await p.click('#play'); await wait(300);
  await p.click('#compare'); await wait(500);
  console.log('compare off ->', JSON.stringify(await p.evaluate(() => [document.getElementById('drumsTrack').textContent, document.getElementById('cmpRow').className])));
  console.log((await p.evaluate(() => (localStorage.getItem('bmyGLLog') || '').split('\n').slice(-5).join('\n'))));
  await b.close();
})();
