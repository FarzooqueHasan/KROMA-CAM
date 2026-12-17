const { app, BrowserWindow, ipcMain, session } = require('electron');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

// Keep rendering when the window is covered, minimized or in the background.
app.commandLine.appendSwitch('disable-renderer-backgrounding');
app.commandLine.appendSwitch('disable-background-timer-throttling');
app.commandLine.appendSwitch('disable-features', 'CalculateNativeWinOcclusion');

// Enforce GPU hardware acceleration for 24+ FPS real-time filters and hand tracking.
app.commandLine.appendSwitch('ignore-gpu-blocklist');
app.commandLine.appendSwitch('enable-gpu-rasterization');
app.commandLine.appendSwitch('enable-zero-copy');
app.commandLine.appendSwitch('enable-accelerated-video-decode');
app.commandLine.appendSwitch('enable-webgl');

if (!app.requestSingleInstanceLock()) app.quit();

const FRAME_BYTES = 960 * 540 * 4;
let win = null, host = null, hostReady = false;
let lastStatus = { state: 'starting' };

function setStatus(s) {
  lastStatus = s;
  if (win && !win.isDestroyed()) win.webContents.send('vcam-status', s);
}

function startHost() {
  const dir = app.isPackaged ? path.join(process.resourcesPath, 'native') : path.join(__dirname, 'native');
  const exe = path.join(dir, 'kromacam_host.exe');
  if (!fs.existsSync(exe)) return setStatus({ state: 'error', message: 'kromacam_host.exe not found' });

  host = spawn(exe, [], { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
  let buf = '';
  host.stdout.on('data', (d) => {
    buf += d.toString();
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (line === 'READY') { hostReady = true; setStatus({ state: 'ready' }); }
      else if (line.startsWith('ERROR')) setStatus({ state: 'error', message: line });
    }
  });
  host.stderr.on('data', (d) => console.error('[host]', d.toString()));
  host.stdin.on('error', () => {});
  host.on('exit', (code) => {
    hostReady = false; host = null;
    if (lastStatus.state !== 'error') setStatus({ state: 'stopped', message: 'host exited (' + code + ')' });
  });
}

ipcMain.on('frame', (_e, data) => {
  if (!host || !hostReady || !host.stdin.writable) return;
  const buf = Buffer.isBuffer(data)
    ? data
    : (ArrayBuffer.isView(data) ? Buffer.from(data.buffer, data.byteOffset, data.byteLength) : Buffer.from(data));
  if (buf.byteLength !== FRAME_BYTES) return;
  if (host.stdin.writableLength > FRAME_BYTES) return; // drop frame immediately if pipe has backlog
  host.stdin.write(buf);
});
ipcMain.handle('vcam-get-status', () => lastStatus);

app.whenReady().then(() => {
  session.defaultSession.setPermissionRequestHandler((_wc, perm, cb) => cb(perm === 'media'));
  session.defaultSession.setPermissionCheckHandler((_wc, perm) => perm === 'media');

  win = new BrowserWindow({
    width: 1440,
    height: 880,
    minWidth: 1020,
    minHeight: 640,
    backgroundColor: '#f2ede4',
    title: 'KROMA CAM — TheWhales India',
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
    },
  });
  win.loadFile(path.join(__dirname, 'kroma_cam.html'));
  startHost();
});

app.on('before-quit', () => { if (host) { try { host.stdin.end(); } catch (_) {} } });
app.on('window-all-closed', () => app.quit());
