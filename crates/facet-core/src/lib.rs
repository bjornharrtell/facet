//! Enrollment and verification engine shared by the daemon and CLI.
use anyhow::{ensure, Result};
use facet_camera::Frame;
use facet_vision::{align, cosine, Detector, Embedder, Gray};
use std::path::Path;

/// Cosine similarity required to accept (SFace's recommended cutoff is 0.363).
pub const MATCH_THRESHOLD: f32 = 0.5;
/// Minimum brightness gain of the face region under the IR strobe (liveness).
pub const LIVENESS_MIN_DELTA: f32 = 8.0;
const MIN_LIVE_MATCHES: usize = 2;

pub struct Engine {
    det: Detector,
    emb: Embedder,
    device: String,
}

#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub similarity: f32,
    pub delta: f32,
}

#[derive(Debug)]
pub struct Verdict {
    pub matched: bool,
    pub samples: Vec<Sample>,
}

impl Engine {
    pub fn new(models: &str, device: &str) -> Result<Self> {
        Ok(Self {
            det: Detector::new(&format!("{models}/face_detection_yunet_2023mar.onnx"))?,
            emb: Embedder::new(&format!("{models}/face_recognition_sface_2021dec.onnx"))?,
            device: device.into(),
        })
    }

    /// Capture a burst and return (embedding, strobe delta) for each lit frame containing a face.
    pub fn scan(&self) -> Result<Vec<(Vec<f32>, f32)>> {
        self.scan_until(|_| false)
    }

    /// Like `scan`, but stops processing frames once `done` returns true for the results so far.
    fn scan_until(&self, mut done: impl FnMut(&[(Vec<f32>, f32)]) -> bool) -> Result<Vec<(Vec<f32>, f32)>> {
        let frames = facet_camera::capture(&self.device, 4, 14)?;
        let means: Vec<f32> = frames.iter().map(Frame::mean).collect();
        let lo = means.iter().cloned().fold(f32::MAX, f32::min);
        let hi = means.iter().cloned().fold(f32::MIN, f32::max);
        ensure!(hi - lo > 5.0, "no IR strobe detected; camera unsupported");
        let mid = (lo + hi) / 2.0;
        let mut out = Vec::new();
        for i in 0..frames.len() {
            if means[i] <= mid {
                continue;
            }
            let dark = if i > 0 && means[i - 1] <= mid {
                &frames[i - 1]
            } else if i + 1 < frames.len() && means[i + 1] <= mid {
                &frames[i + 1]
            } else {
                continue;
            };
            let lit = &frames[i];
            let img = Gray { w: lit.width as usize, h: lit.height as usize, data: &lit.gray };
            if let Some(face) = self.det.detect(&img, 0.6)?.first() {
                let delta = region_delta(lit, dark, &face.bbox);
                out.push((self.emb.embed(&align(&img, face))?, delta));
                if done(&out) {
                    break;
                }
            }
        }
        Ok(out)
    }

    pub fn enroll(&self, store: &Path) -> Result<usize> {
        let live: Vec<_> = self.scan()?.into_iter().filter(|(_, d)| *d >= LIVENESS_MIN_DELTA).collect();
        ensure!(live.len() >= 3, "no live face found ({} usable frames)", live.len());
        let text: Vec<String> = live
            .iter()
            .map(|(e, _)| e.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "))
            .collect();
        write_private(store, &text.join("\n"))?;
        Ok(live.len())
    }

    pub fn verify(&self, store: &Path) -> Result<Verdict> {
        let enrolled = load(store)?;
        let to_sample = |(e, delta): &(Vec<f32>, f32)| Sample {
            similarity: enrolled.iter().map(|g| cosine(g, e)).fold(f32::MIN, f32::max),
            delta: *delta,
        };
        let accepted = |s: &Sample| s.similarity >= MATCH_THRESHOLD && s.delta >= LIVENESS_MIN_DELTA;
        let scanned = self.scan_until(|out| out.iter().map(to_sample).filter(accepted).count() >= MIN_LIVE_MATCHES)?;
        let samples: Vec<Sample> = scanned.iter().map(to_sample).collect();
        let matched = samples.iter().filter(|s| accepted(s)).count() >= MIN_LIVE_MATCHES;
        Ok(Verdict { matched, samples })
    }
}

/// Mean brightness gain (lit - dark) over the central part of the face box.
fn region_delta(lit: &Frame, dark: &Frame, b: &[f32; 4]) -> f32 {
    let (w, h) = (lit.width as i32, lit.height as i32);
    let x0 = ((b[0] + b[2] * 0.25) as i32).clamp(0, w - 1);
    let x1 = ((b[0] + b[2] * 0.75) as i32).clamp(x0 + 1, w);
    let y0 = ((b[1] + b[3] * 0.25) as i32).clamp(0, h - 1);
    let y1 = ((b[1] + b[3] * 0.75) as i32).clamp(y0 + 1, h);
    let mut sum = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) as usize;
            sum += lit.gray[i] as f32 - dark.gray[i] as f32;
        }
    }
    sum / ((x1 - x0) * (y1 - y0)) as f32
}

fn write_private(path: &Path, text: &str) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?;
    f.write_all(text.as_bytes())?;
    Ok(())
}

fn load(path: &Path) -> Result<Vec<Vec<f32>>> {
    let text = std::fs::read_to_string(path)?;
    let v: Vec<Vec<f32>> = text
        .lines()
        .map(|l| l.split(' ').map(|x| x.parse()).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()?;
    ensure!(!v.is_empty(), "empty enrollment");
    Ok(v)
}

/// Path of the enrollment file for a user; rejects names that could escape the directory.
pub fn user_store(dir: &str, user: &str) -> Result<std::path::PathBuf> {
    ensure!(
        !user.is_empty() && user.len() < 64 && user.chars().all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c)) && !user.starts_with('.'),
        "invalid user name"
    );
    Ok(Path::new(dir).join(format!("{user}.emb")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: u32, h: u32, v: u8) -> Frame {
        Frame { width: w, height: h, gray: vec![v; (w * h) as usize] }
    }

    #[test]
    fn user_store_rejects_traversal() {
        assert!(user_store("/d", "../etc/passwd").is_err());
        assert!(user_store("/d", ".hidden").is_err());
        assert!(user_store("/d", "").is_err());
        assert_eq!(user_store("/d", "bjorn").unwrap(), Path::new("/d/bjorn.emb"));
    }

    #[test]
    fn region_delta_measures_strobe_gain() {
        let d = region_delta(&frame(100, 100, 90), &frame(100, 100, 10), &[20.0, 20.0, 40.0, 40.0]);
        assert!((d - 80.0).abs() < 1e-3);
    }

    #[test]
    fn store_roundtrip_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!("facet-test-{}.emb", std::process::id()));
        write_private(&path, "0.5 0.25\n1 2").unwrap();
        assert_eq!(load(&path).unwrap(), vec![vec![0.5, 0.25], vec![1.0, 2.0]]);
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        std::fs::write(&path, "").unwrap();
        assert!(load(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
