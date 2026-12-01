//! Face authentication daemon: owns the camera and models, answers `AUTH <user>` with OK/NO.
//! Requests are served one at a time, which also arbitrates camera access.
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::time::{Duration, Instant};

const MAX_FAILURES: u32 = 5;
const LOCKOUT: Duration = Duration::from_secs(30);
/// A failed scan for a user is answered from memory for this long, so callers that retry
/// in a loop cannot keep the camera and CPU busy.
const RETRY_COOLDOWN: Duration = Duration::from_secs(3);

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}

/// Socket passed in by systemd (fd 3) when started via facetd.socket.
fn activated_socket() -> Option<UnixListener> {
    use std::os::fd::FromRawFd;
    let pid_ok = std::env::var("LISTEN_PID").ok()?.parse::<u32>().ok()? == std::process::id();
    let fds = std::env::var("LISTEN_FDS").ok()?.parse::<u32>().ok()?;
    (pid_ok && fds == 1).then(|| unsafe { UnixListener::from_raw_fd(3) })
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).format_timestamp(None).init();
    let sock = env("FACET_SOCKET", "/run/facet/facetd.sock");
    let dir = env("FACET_DIR", "/var/lib/facet");
    let engine = facet_core::Engine::new(&env("FACET_MODELS", "/usr/share/facet/models"), &env("FACET_DEVICE", "/dev/video2"))?;
    let listener = match activated_socket() {
        Some(l) => l,
        None => {
            if let Some(p) = std::path::Path::new(&sock).parent() {
                std::fs::create_dir_all(p)?;
            }
            let _ = std::fs::remove_file(&sock);
            let l = UnixListener::bind(&sock)?;
            // PAM runs inside many processes (gdm, sudo, ...); the answer only matters to the caller.
            std::fs::set_permissions(&sock, std::fs::Permissions::from_mode(0o666))?;
            l
        }
    };
    log::info!("facetd ready");

    let (mut failures, mut locked_until) = (0u32, Instant::now());
    let mut last_fail: Option<(String, Instant)> = None;
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut line = String::new();
        if BufReader::new((&stream).take(256)).read_line(&mut line).is_err() {
            continue;
        }
        let reply = match line.trim().split_once(' ') {
            Some(("AUTH", user)) if Instant::now() < locked_until => {
                log::warn!("auth {user}: locked out");
                "NO\n"
            }
            Some(("AUTH", user)) if last_fail.as_ref().is_some_and(|(u, t)| u == user && t.elapsed() < RETRY_COOLDOWN) => "NO\n",
            Some(("AUTH", user)) => match facet_core::user_store(&dir, user).and_then(|s| engine.verify(&s)) {
                Ok(v) if v.matched => {
                    log::info!("auth {user}: ok");
                    failures = 0;
                    "OK\n"
                }
                Ok(v) => {
                    log::warn!("auth {user}: no match {:?}", v.samples);
                    failures += 1;
                    last_fail = Some((user.to_string(), Instant::now()));
                    "NO\n"
                }
                Err(e) => {
                    log::warn!("auth {user}: error {e:#}");
                    "NO\n"
                }
            },
            _ => "ERR\n",
        };
        if failures >= MAX_FAILURES {
            locked_until = Instant::now() + LOCKOUT;
            failures = 0;
        }
        let _ = stream.write_all(reply.as_bytes());
    }
    Ok(())
}
