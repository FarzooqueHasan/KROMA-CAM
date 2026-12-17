use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, SyncSender};
use std::thread;

use kroma_core::FRAME_BYTES;

/// Dedicated non-blocking virtual camera pipe to `kromacam_host.exe` (Windows).
/// Uses a bounded channel of size 1 so slow consumers never stall the 60 FPS GPU loop.
pub struct VCamPipe {
    tx: Option<SyncSender<Vec<u8>>>,
    pub status: String,
}

impl VCamPipe {
    pub fn start() -> Self {
        let exe = Self::find_host_exe();
        let Some(exe_path) = exe else {
            return Self {
                tx: None,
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
                status: "VCam Host Launch Failed".into(),
            };
        };

        let Some(mut stdin) = child.stdin.take() else {
            return Self { tx: None, status: "VCam Pipe Unavailable".into() };
        };

        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(1);
        thread::spawn(move || {
            for frame in rx {
                if frame.len() == FRAME_BYTES && stdin.write_all(&frame).is_err() {
                    break;
                }
            }
            let _ = child.kill();
        });

        Self {
            tx: Some(tx),
            status: "KROMA Camera • Live".into(),
        }
    }

    pub fn try_send(&self, rgba: &[u8]) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(rgba.to_vec());
        }
    }

    fn find_host_exe() -> Option<PathBuf> {
        let mut p = std::env::current_exe().ok()?;
        p.pop();
        let candidate = p.join("native").join("kromacam_host.exe");
        if candidate.exists() { Some(candidate) } else { None }
    }
}
