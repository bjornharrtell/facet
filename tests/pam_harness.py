"""Exercise pam_facet through libpam. Build with: cargo build --release -p pam_facet --features test-socket
Run from the repo root with FACET_DIR/FACET_SOCKET/FACET_MODELS set and an enrolled $USER."""
import ctypes, os, subprocess, time

pam = ctypes.CDLL('libpam.so.0', mode=ctypes.RTLD_GLOBAL)
mod = ctypes.CDLL('target/release/libpam_facet.so')

class Conv(ctypes.Structure):
    _fields_ = [('conv', ctypes.c_void_p), ('data', ctypes.c_void_p)]

def run(user):
    h = ctypes.c_void_p()
    assert pam.pam_start(b'other', user.encode(), ctypes.byref(Conv(None, None)), ctypes.byref(h)) == 0
    r = mod.pam_sm_authenticate(h, 0, 0, None)
    pam.pam_end(h, 0)
    return r

me = os.environ['USER']
assert run(me) == 9, 'daemon down should return PAM_AUTHINFO_UNAVAIL'
d = subprocess.Popen(['./target/release/facetd'], stderr=subprocess.DEVNULL)
time.sleep(2)
try:
    assert run(me) == 0, 'enrolled user in front of camera should succeed'
    assert run('nobody') == 7, 'unenrolled user should be PAM_AUTH_ERR'
finally:
    d.terminate()
print('ok')
