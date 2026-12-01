use anyhow::Result;

const ENROLL_PROMPTS: [&str; 4] = [
    "Look straight at the camera",
    "Turn your head slightly left",
    "Turn your head slightly right",
    "Tilt your chin slightly up",
];

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let device = env("FACET_DEVICE", "/dev/video2");
    let user = std::env::var("SUDO_USER").unwrap_or_else(|_| env("USER", "user"));
    let store = || facet_core::user_store(&env("FACET_DIR", "/var/lib/facet"), &user);
    let engine = || facet_core::Engine::new(&env("FACET_MODELS", "/usr/share/facet/models"), &device);
    match args.next().as_deref() {
        Some("enroll") => {
            let label = args.next().unwrap_or_else(|| "default".into());
            let engine = engine()?;
            let mut embeddings = Vec::new();
            for (i, prompt) in ENROLL_PROMPTS.iter().enumerate() {
                println!("[{}/{}] {prompt}...", i + 1, ENROLL_PROMPTS.len());
                std::thread::sleep(std::time::Duration::from_secs(3));
                let round = match engine.enroll_round() {
                    Ok(r) => r,
                    Err(e) => {
                        println!("      {e:#}; retrying");
                        std::thread::sleep(std::time::Duration::from_secs(2));
                        engine.enroll_round()?
                    }
                };
                println!("      captured {} samples", round.len());
                embeddings.extend(round.into_iter().map(|c| c.embedding));
            }
            let n = embeddings.len();
            facet_core::replace_label(&store()?, &label, embeddings)?;
            println!("enrolled '{label}' ({n} samples)");
        }
        Some("list") => {
            let mut counts: Vec<(String, usize)> = Vec::new();
            for t in facet_core::load_templates(&store()?)? {
                match counts.iter_mut().find(|(l, _)| *l == t.label) {
                    Some((_, n)) => *n += 1,
                    None => counts.push((t.label, 1)),
                }
            }
            if counts.is_empty() {
                println!("not enrolled");
            }
            for (label, n) in counts {
                println!("{label}: {n} samples");
            }
        }
        Some("remove") => {
            let label = args.next().ok_or_else(|| anyhow::anyhow!("usage: facet remove <label>"))?;
            println!("removed {} samples", facet_core::remove_label(&store()?, &label)?);
        }
        Some("clear") => {
            let path = store()?;
            if path.exists() {
                std::fs::remove_file(path)?;
            }
            println!("cleared");
        }
        Some("verify") => {
            let v = engine()?.verify(&store()?)?;
            for s in &v.samples {
                println!("similarity {:.3} strobe-delta {:.1}", s.similarity, s.delta);
            }
            println!("{}", if v.matched { "MATCH" } else { "NO MATCH" });
            std::process::exit(if v.matched { 0 } else { 1 });
        }
        Some("probe") => {
            for (i, f) in facet_camera::capture(&device, 0, 30)?.iter().enumerate() {
                println!("frame {i:2}: mean {:.1}", f.mean());
            }
        }
        _ => eprintln!("usage: facet enroll [label]|list|remove <label>|clear|verify|probe"),
    }
    Ok(())
}
