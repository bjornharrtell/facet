//! Minimal V4L2 frame capture.
use anyhow::{bail, Result};
use v4l::buffer::Type;
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture;
use v4l::{Device, FourCC};

pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// 8-bit grayscale, row-major.
    pub gray: Vec<u8>,
}

impl Frame {
    pub fn mean(&self) -> f32 {
        let sum: u64 = self.gray.iter().map(|&p| p as u64).sum();
        sum as f32 / self.gray.len().max(1) as f32
    }

    pub fn to_pgm(&self) -> Vec<u8> {
        let mut out = format!("P5\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.extend_from_slice(&self.gray);
        out
    }
}

/// Capture `count` grayscale frames from `path`, discarding the first `skip`.
pub fn capture(path: &str, skip: usize, count: usize) -> Result<Vec<Frame>> {
    let dev = Device::with_path(path)?;
    let mut fmt = dev.format()?;
    let fourcc = fmt.fourcc;
    if fourcc != FourCC::new(b"GREY") && fourcc != FourCC::new(b"YUYV") {
        fmt.fourcc = FourCC::new(b"GREY");
        fmt = dev.set_format(&fmt)?;
    }
    let (w, h, fourcc) = (fmt.width, fmt.height, fmt.fourcc);
    let mut stream = Stream::with_buffers(&dev, Type::VideoCapture, 4)?;
    let mut frames = Vec::new();
    for i in 0..skip + count {
        let (buf, _) = stream.next()?;
        if i < skip {
            continue;
        }
        let gray = if fourcc == FourCC::new(b"GREY") {
            buf.to_vec()
        } else if fourcc == FourCC::new(b"YUYV") {
            buf.chunks_exact(2).map(|p| p[0]).collect()
        } else {
            bail!("unsupported pixel format {fourcc}");
        };
        frames.push(Frame { width: w, height: h, gray });
    }
    Ok(frames)
}

/// The camera firmware strobes the IR emitter on alternate frames.
/// Returns (lit, dark): the brightest and dimmest of the captured frames.
pub fn split_lit_dark(mut frames: Vec<Frame>) -> Option<(Frame, Frame)> {
    if frames.len() < 2 {
        return None;
    }
    frames.sort_by(|a, b| a.mean().total_cmp(&b.mean()));
    let lit = frames.pop()?;
    let dark = frames.remove(0);
    Some((lit, dark))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(v: u8) -> Frame {
        Frame { width: 2, height: 2, gray: vec![v; 4] }
    }

    #[test]
    fn splits_brightest_and_dimmest() {
        let (lit, dark) = split_lit_dark(vec![frame(10), frame(80), frame(12), frame(78)]).unwrap();
        assert_eq!((lit.mean(), dark.mean()), (80.0, 10.0));
        assert!(split_lit_dark(vec![frame(1)]).is_none());
    }

    #[test]
    fn pgm_has_header_and_pixels() {
        let pgm = frame(7).to_pgm();
        assert!(pgm.starts_with(b"P5\n2 2\n255\n"));
        assert_eq!(&pgm[pgm.len() - 4..], &[7; 4]);
    }
}
