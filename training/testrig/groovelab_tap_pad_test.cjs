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
  await p.goto('http://localhost/index.html?nosw&nodemucs', { waitUntil: 'domcontentloaded' }); await wait(2500);
  await p.click('#perfBtn'); await wait(500);
  await p.click('#pMode button[data-m="pad"]'); await wait(300);
  console.log('pad shown:', await p.evaluate(() => !document.getElementById('pPad').classList.contains('hidden')), 'touch label:', await p.evaluate(() => document.getElementById('pLatLbl').textContent + ' ' + document.getElementById('pLat').textContent));
  await p.evaluate(() => { document.getElementById('pBpm').value = 120; document.getElementById('pBpm').dispatchEvent(new Event('change')); document.getElementById('pBpm').dispatchEvent(new Event('input')); });
  await p.click('#pRec'); await wait(2700);           // count-in (1 bar at 120 = 2 s) + start
  const tap = () => p.evaluate(() => document.getElementById('pPad').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })));
  for (let k = 0; k < 4; k++) { await tap(); await wait(250); }
  for (let k = 0; k < 3; k++) { await tap(); await wait(55); }
  await wait(300); await tap();
  await wait(1500);
  console.log(await p.evaluate(() => document.getElementById('pStatus').textContent));
  await p.setViewport({ width: 1180, height: 820 }); await p.click('#perfBtn'); await wait(800); await p.screenshot({ path: '/tmp/gltest/pad.png' });
  console.log(await p.evaluate(() => (localStorage.getItem('bmyGLLog') || '').split('\n').slice(-3).join('\n')));
  await b.close();
})();
