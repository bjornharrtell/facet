//! Thin PAM module: one request to facetd, no heavy work. Raw FFI, no libpam headers needed.
use std::ffi::{c_char, c_int, c_void, CStr};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

const PAM_SUCCESS: c_int = 0;
const PAM_AUTH_ERR: c_int = 7;
const PAM_AUTHINFO_UNAVAIL: c_int = 9;
const PAM_IGNORE: c_int = 25;
/// The socket path is fixed in production builds: an environment override would let an
/// unprivileged caller of a privileged PAM client substitute a fake daemon.
fn socket() -> String {
    #[cfg(feature = "test-socket")]
    if let Ok(p) = std::env::var("FACET_SOCKET") {
        return p;
    }
    "/run/facet/facetd.sock".into()
}

extern "C" {
    fn pam_get_user(pamh: *mut c_void, user: *mut *const c_char, prompt: *const c_char) -> c_int;
}

fn ask(user: &str) -> std::io::Result<String> {
    let mut s = UnixStream::connect(socket())?;
    s.set_read_timeout(Some(Duration::from_secs(12)))?;
    writeln!(s, "AUTH {user}")?;
    let mut line = String::new();
    BufReader::new(&s).read_line(&mut line)?;
    Ok(line)
}

#[no_mangle]
pub unsafe extern "C" fn pam_sm_authenticate(pamh: *mut c_void, _flags: c_int, _argc: c_int, _argv: *const *const c_char) -> c_int {
    let mut user: *const c_char = std::ptr::null();
    if unsafe { pam_get_user(pamh, &mut user, std::ptr::null()) } != PAM_SUCCESS || user.is_null() {
        return PAM_AUTHINFO_UNAVAIL;
    }
    let user = unsafe { CStr::from_ptr(user) }.to_string_lossy().into_owned();
    match ask(&user) {
        Ok(r) if r.trim() == "OK" => PAM_SUCCESS,
        Ok(_) => PAM_AUTH_ERR,
        Err(_) => PAM_AUTHINFO_UNAVAIL, // daemon down: fall through to password
    }
}

#[no_mangle]
pub extern "C" fn pam_sm_setcred(_: *mut c_void, _: c_int, _: c_int, _: *const *const c_char) -> c_int {
    PAM_IGNORE
}
