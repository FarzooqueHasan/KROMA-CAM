const { contextBridge, ipcRenderer } = require('electron');
contextBridge.exposeInMainWorld('kromaBridge', {
  sendFrame: (buf) => ipcRenderer.send('frame', buf),
  onStatus: (cb) => ipcRenderer.on('vcam-status', (_e, s) => cb(s)),
  getStatus: () => ipcRenderer.invoke('vcam-get-status'),
});
