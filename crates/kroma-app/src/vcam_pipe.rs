use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;

use kroma_core::FRAME_BYTES;

/// Dedicated zero-allocation, non-blocking virtual camera pipe to `kromacam_host.exe` (Windows).
/// Uses a 2-buffer recycled pool + bounded channel of capacity 1 so Chrome/Zoom/Meet backpressure
/// NEVER stalls the 60 FPS GPU loop and never allocates 2 MB per frame.
pub struct VCamPipe {
    tx: Option<SyncSender<Vec<u8>>>,
    recycle_rx: Option<Receiver<Vec<u8>>>,
    pub status: String,
}

impl VCamPipe {
    pub fn start() -> Self {
        let exe = Self::find_host_exe();
        let Some(exe_path) = exe else {
            return Self {
                tx: None,
                recycle_rx: None,
                status: "Preview Only (no kromacam_host.exe)".into(),
            };
        };

        let Ok(mut child): Result<Child, _> = Command::new(&exe_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            return Self {
                tx: None,
                recycle_rx: None,
                status: "VCam Host Launch Failed".into(),
            };
        };

        let Some(mut stdin) = child.stdin.take() else {
            return Self {
                tx: None,
                recycle_rx: None,
                status: "VCam Pipe Unavailable".into(),
            };
        };

        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(1);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(2);
        // Pre-allocate 2 reusable frame buffers once at startup
        let _ = recycle_tx.try_send(vec![0u8; FRAME_BYTES]);
        let _ = recycle_tx.try_send(vec![0u8; FRAME_BYTES]);

        thread::spawn(move || {
            for frame in rx {
                if frame.len() == FRAME_BYTES && stdin.write_all(&frame).is_err() {
                    break;
                }
                let _ = recycle_tx.try_send(frame);
            }
            let _ = child.kill();
        });

        Self {
            tx: Some(tx),
            recycle_rx: Some(recycle_rx),
            status: "KROMA Camera • Live".into(),
        }
    }

    pub fn is_live(&self) -> bool {
        self.tx.is_some()
    }

    /// Zero-allocation non-blocking send: copies into a recycled buffer only if the writer
    /// thread is ready, otherwise drops silently without ever stalling the 60 FPS GPU loop.
    pub fn try_send(&self, rgba: &[u8]) {
        if rgba.len() != FRAME_BYTES {
            return;
        }
        if let (Some(tx), Some(rx)) = (&self.tx, &self.recycle_rx) {
            if let Ok(mut buf) = rx.try_recv() {
                buf.copy_from_slice(rgba);
                let _ = tx.try_send(buf);
            }
        }
    }

    fn find_host_exe() -> Option<PathBuf> {
        let mut p = std::env::current_exe().ok()?;
        p.pop();
        let candidate = p.join("native").join("kromacam_host.exe");
        if candidate.exists() {
            Some(candidate)
        } else {
            None
        }
    }
}
