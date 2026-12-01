use anyhow::Result;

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
        Some("enroll") => println!("enrolled {} embeddings", engine()?.enroll(&store()?)?),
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
        _ => eprintln!("usage: facet enroll|verify|probe"),
    }
    Ok(())
}
