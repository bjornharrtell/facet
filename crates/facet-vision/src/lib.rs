//! Face detection (YuNet) and embedding (SFace) on grayscale IR frames, via tract.
use anyhow::{anyhow, Result};
use tract_onnx::prelude::*;

type Plan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

const DET: usize = 640;
const STRIDES: [usize; 3] = [8, 16, 32];
/// ArcFace 112x112 five-point template.
const TEMPLATE: [(f32, f32); 5] = [
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
];

#[derive(Debug, Clone)]
pub struct Face {
    pub score: f32,
    /// x, y, w, h in source pixels.
    pub bbox: [f32; 4],
    pub landmarks: [(f32, f32); 5],
}

/// Grayscale image, row-major.
pub struct Gray<'a> {
    pub w: usize,
    pub h: usize,
    pub data: &'a [u8],
}

impl Gray<'_> {
    fn at(&self, x: f32, y: f32) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let px = |xx: f32, yy: f32| -> f32 {
            let xi = (xx as i32).clamp(0, self.w as i32 - 1) as usize;
            let yi = (yy as i32).clamp(0, self.h as i32 - 1) as usize;
            self.data[yi * self.w + xi] as f32
        };
        let top = px(x0, y0) * (1.0 - fx) + px(x0 + 1.0, y0) * fx;
        let bot = px(x0, y0 + 1.0) * (1.0 - fx) + px(x0 + 1.0, y0 + 1.0) * fx;
        top * (1.0 - fy) + bot * fy
    }
}

fn load(path: &str, shape: &[usize]) -> Result<Plan> {
    Ok(tract_onnx::onnx()
        .model_for_path(path)?
        .with_input_fact(0, f32::fact(shape).into())?
        .into_optimized()?
        .into_runnable()?)
}

pub struct Detector(Plan);

impl Detector {
    pub fn new(path: &str) -> Result<Self> {
        Ok(Self(load(path, &[1, 3, DET, DET])?))
    }

    /// Detect faces, best first. Images larger than 640 are not supported (IR cams are small).
    pub fn detect(&self, img: &Gray, threshold: f32) -> Result<Vec<Face>> {
        if img.w > DET || img.h > DET {
            return Err(anyhow!("image too large for detector"));
        }
        let mut input = tract_ndarray::Array4::<f32>::zeros((1, 3, DET, DET));
        for y in 0..img.h {
            for x in 0..img.w {
                let v = img.data[y * img.w + x] as f32;
                for c in 0..3 {
                    input[[0, c, y, x]] = v;
                }
            }
        }
        let out = self.0.run(tvec!(input.into_tensor().into()))?;
        let mut faces = Vec::new();
        for (i, &s) in STRIDES.iter().enumerate() {
            let cls = out[i].as_slice::<f32>()?;
            let obj = out[3 + i].as_slice::<f32>()?;
            let bbox = out[6 + i].as_slice::<f32>()?;
            let kps = out[9 + i].as_slice::<f32>()?;
            let cols = DET / s;
            for idx in 0..cols * cols {
                let score = (cls[idx].clamp(0.0, 1.0) * obj[idx].clamp(0.0, 1.0)).sqrt();
                if score < threshold {
                    continue;
                }
                let (r, c) = ((idx / cols) as f32, (idx % cols) as f32);
                let sf = s as f32;
                let b = &bbox[idx * 4..idx * 4 + 4];
                let (cx, cy) = ((c + b[0]) * sf, (r + b[1]) * sf);
                let (w, h) = (b[2].exp() * sf, b[3].exp() * sf);
                let k = &kps[idx * 10..idx * 10 + 10];
                let mut landmarks = [(0.0, 0.0); 5];
                for n in 0..5 {
                    landmarks[n] = ((k[2 * n] + c) * sf, (k[2 * n + 1] + r) * sf);
                }
                faces.push(Face { score, bbox: [cx - w / 2.0, cy - h / 2.0, w, h], landmarks });
            }
        }
        faces.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut kept: Vec<Face> = Vec::new();
        for f in faces {
            if kept.iter().all(|k| iou(&k.bbox, &f.bbox) < 0.3) {
                kept.push(f);
            }
        }
        Ok(kept)
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let (x1, y1) = (a[0].max(b[0]), a[1].max(b[1]));
    let (x2, y2) = ((a[0] + a[2]).min(b[0] + b[2]), (a[1] + a[3]).min(b[1] + b[3]));
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    inter / (a[2] * a[3] + b[2] * b[3] - inter).max(1e-6)
}

/// Warp the face to the 112x112 template; returns row-major gray pixels.
pub fn align(img: &Gray, face: &Face) -> Vec<f32> {
    let n = 5.0;
    let (mut sx, mut sy, mut dx, mut dy) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..5 {
        sx += face.landmarks[i].0;
        sy += face.landmarks[i].1;
        dx += TEMPLATE[i].0;
        dy += TEMPLATE[i].1;
    }
    let (sx, sy, dx, dy) = (sx / n, sy / n, dx / n, dy / n);
    let (mut num_a, mut num_b, mut den) = (0.0, 0.0, 0.0);
    for i in 0..5 {
        let (x, y) = (face.landmarks[i].0 - sx, face.landmarks[i].1 - sy);
        let (u, v) = (TEMPLATE[i].0 - dx, TEMPLATE[i].1 - dy);
        num_a += x * u + y * v;
        num_b += x * v - y * u;
        den += x * x + y * y;
    }
    // Forward map src -> dst is [a -b; b a]; invert it to sample the source.
    let (a, b) = (num_a / den, num_b / den);
    let m = a * a + b * b;
    let mut out = vec![0.0; 112 * 112];
    for y in 0..112 {
        for x in 0..112 {
            let (u, v) = (x as f32 - dx, y as f32 - dy);
            let px = (a * u + b * v) / m + sx;
            let py = (-b * u + a * v) / m + sy;
            out[y * 112 + x] = img.at(px, py);
        }
    }
    out
}

pub struct Embedder(Plan);

impl Embedder {
    pub fn new(path: &str) -> Result<Self> {
        Ok(Self(load(path, &[1, 3, 112, 112])?))
    }

    /// L2-normalised 128-d embedding.
    pub fn embed(&self, aligned: &[f32]) -> Result<Vec<f32>> {
        let mut input = tract_ndarray::Array4::<f32>::zeros((1, 3, 112, 112));
        for y in 0..112 {
            for x in 0..112 {
                for c in 0..3 {
                    input[[0, c, y, x]] = aligned[y * 112 + x];
                }
            }
        }
        let out = self.0.run(tvec!(input.into_tensor().into()))?;
        let mut v = out[0].as_slice::<f32>()?.to_vec();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        v.iter_mut().for_each(|x| *x /= norm);
        Ok(v)
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_of_identical_unit_vectors_is_one() {
        assert!((cosine(&[0.6, 0.8], &[0.6, 0.8]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
    }

    #[test]
    fn iou_of_overlapping_boxes() {
        assert!((iou(&[0.0, 0.0, 10.0, 10.0], &[0.0, 0.0, 10.0, 10.0]) - 1.0).abs() < 1e-6);
        assert!((iou(&[0.0, 0.0, 10.0, 10.0], &[5.0, 0.0, 10.0, 10.0]) - 1.0 / 3.0).abs() < 1e-5);
        assert_eq!(iou(&[0.0, 0.0, 1.0, 1.0], &[5.0, 5.0, 1.0, 1.0]), 0.0);
    }

    #[test]
    fn align_identity_template_copies_pixels() {
        let (w, h) = (112, 112);
        let data: Vec<u8> = (0..w * h).map(|i| (i % 251) as u8).collect();
        let img = Gray { w, h, data: &data };
        let face = Face { score: 1.0, bbox: [0.0; 4], landmarks: TEMPLATE };
        let out = align(&img, &face);
        assert_eq!(out.len(), 112 * 112);
        assert!((out[50 * 112 + 40] - data[50 * 112 + 40] as f32).abs() < 1e-3);
    }
}
