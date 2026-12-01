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
/// Enrollment quality gates: detector confidence and face width in pixels.
const MIN_ENROLL_SCORE: f32 = 0.75;
const MIN_ENROLL_FACE_WIDTH: f32 = 80.0;
/// Embeddings kept per enrollment round, spread across the burst.
pub const SAMPLES_PER_ROUND: usize = 4;

pub struct Engine {
    det: Detector,
    emb: Embedder,
    device: String,
}

/// One lit frame that contained a face.
pub struct Capture {
    pub embedding: Vec<f32>,
    pub delta: f32,
    pub score: f32,
    pub face_width: f32,
}

impl Capture {
    fn good_for_enrollment(&self) -> bool {
        self.delta >= LIVENESS_MIN_DELTA && self.score >= MIN_ENROLL_SCORE && self.face_width >= MIN_ENROLL_FACE_WIDTH
    }
}

/// A labelled enrolled embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct Template {
    pub label: String,
    pub embedding: Vec<f32>,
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

    /// Capture a burst and return every lit frame containing a face.
    pub fn scan(&self) -> Result<Vec<Capture>> {
        self.scan_until(|_| false)
    }

    /// Like `scan`, but stops processing frames once `done` returns true for the results so far.
    fn scan_until(&self, mut done: impl FnMut(&[Capture]) -> bool) -> Result<Vec<Capture>> {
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
                out.push(Capture {
                    embedding: self.emb.embed(&align(&img, face))?,
                    delta,
                    score: face.score,
                    face_width: face.bbox[2],
                });
                if done(&out) {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// One enrollment round: returns up to `SAMPLES_PER_ROUND` quality-checked captures,
    /// evenly spread over the burst so they differ slightly in pose.
    pub fn enroll_round(&self) -> Result<Vec<Capture>> {
        let good: Vec<Capture> = self.scan()?.into_iter().filter(Capture::good_for_enrollment).collect();
        ensure!(good.len() >= 2, "no clear live face found ({} usable frames); face the camera in good light", good.len());
        Ok(spread(good, SAMPLES_PER_ROUND))
    }

    pub fn verify(&self, store: &Path) -> Result<Verdict> {
        let enrolled = load_templates(store)?;
        ensure!(!enrolled.is_empty(), "no enrollment");
        let to_sample = |c: &Capture| Sample {
            similarity: enrolled.iter().map(|t| cosine(&t.embedding, &c.embedding)).fold(f32::MIN, f32::max),
            delta: c.delta,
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

/// Pick `n` items evenly spaced across `v`.
fn spread<T>(v: Vec<T>, n: usize) -> Vec<T> {
    if v.len() <= n {
        return v;
    }
    let step = v.len() as f32 / n as f32;
    let keep: Vec<usize> = (0..n).map(|i| (i as f32 * step) as usize).collect();
    v.into_iter().enumerate().filter(|(i, _)| keep.contains(i)).map(|(_, x)| x).collect()
}

/// Load templates; a missing file means nothing is enrolled. Lines are `label<TAB>floats`
/// (a line without a tab is an unlabelled legacy entry).
pub fn load_templates(path: &Path) -> Result<Vec<Template>> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (label, nums) = l.split_once('\t').unwrap_or(("default", l));
            Ok(Template { label: label.into(), embedding: nums.split(' ').map(str::parse).collect::<Result<_, _>>()? })
        })
        .collect()
}

pub fn save_templates(path: &Path, templates: &[Template]) -> Result<()> {
    let lines: Vec<String> = templates
        .iter()
        .map(|t| format!("{}\t{}", t.label, t.embedding.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")))
        .collect();
    write_private(path, &lines.join("\n"))
}

/// Replace all templates carrying `label` with `new`, keeping the others.
pub fn replace_label(path: &Path, label: &str, new: Vec<Vec<f32>>) -> Result<()> {
    ensure!(
        !label.is_empty() && label.chars().all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c)),
        "invalid label"
    );
    let mut all = load_templates(path)?;
    all.retain(|t| t.label != label);
    all.extend(new.into_iter().map(|embedding| Template { label: label.into(), embedding }));
    save_templates(path, &all)
}

/// Remove templates with `label`; returns how many were removed.
pub fn remove_label(path: &Path, label: &str) -> Result<usize> {
    let mut all = load_templates(path)?;
    let before = all.len();
    all.retain(|t| t.label != label);
    save_templates(path, &all)?;
    Ok(before - all.len())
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
        replace_label(&path, "glasses", vec![vec![0.5, 0.25]]).unwrap();
        replace_label(&path, "plain", vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        replace_label(&path, "glasses", vec![vec![9.0, 9.0]]).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        let t = load_templates(&path).unwrap();
        assert_eq!(t.iter().filter(|t| t.label == "plain").count(), 2);
        assert!(t.contains(&Template { label: "glasses".into(), embedding: vec![9.0, 9.0] }));
        assert_eq!(remove_label(&path, "plain").unwrap(), 2);
        assert_eq!(load_templates(&path).unwrap().len(), 1);
        assert!(replace_label(&path, "bad label", vec![]).is_err());
        std::fs::write(&path, "1 2\n").unwrap();
        assert_eq!(load_templates(&path).unwrap()[0].label, "default");
        std::fs::remove_file(&path).unwrap();
        assert!(load_templates(&path).unwrap().is_empty());
    }

    #[test]
    fn spread_picks_evenly() {
        assert_eq!(spread((0..8).collect(), 4), vec![0, 2, 4, 6]);
        assert_eq!(spread(vec![1, 2], 4), vec![1, 2]);
    }
}
