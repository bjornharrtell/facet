# facet

Face authentication for Linux using an IR camera. Rust, no Python, no dlib.

- `facetd`: systemd socket-activated daemon; owns the camera, keeps models loaded, rate-limits failures.
- `pam_facet`: thin PAM module; one request to `facetd`, falls back to the password if the daemon is unavailable.
- `facet`: CLI (`enroll`, `list`, `remove`, `clear`, `verify`, `probe`).
- Inference: YuNet detection + SFace embeddings via [tract](https://github.com/sonos/tract) (pure Rust ONNX).
- Liveness: the IR emitter strobes on alternate frames; the face must brighten under the strobe.
- Storage: embeddings only (`/var/lib/facet/<user>.emb`, mode 0600), no images.

Status: working on one ThinkPad T14 Gen 5. Liveness is a simple heuristic and has not been tested against photo or screen spoofs; do not rely on it for sensitive actions.

## Install

```sh
scripts/fetch-models.sh
make build && sudo make install
sudo systemctl enable --now facetd.socket facetd.service
sudo facet enroll        # guided: 4 rounds (straight, left, right, up); optional label, e.g. `facet enroll glasses`
sudo pam-auth-update     # enable "Facet face authentication"
```

Manage with `facet list`, `facet remove <label>`, `facet clear`; verify with `facet verify`. Re-enrolling a label replaces it. `FACET_DEVICE` (default `/dev/video2`, the IR node) is set in `facetd.service`.
`scripts/install-local.sh` automates this on Ubuntu.

Failed scans are answered from memory for 3 s per user, but services that poll polkit repeatedly are still best given their own `polkit-1` PAM file without `pam_facet`.

## Development

```sh
cargo test
FACET_DIR=/tmp/facet FACET_MODELS=models cargo run --release -p facet-cli -- enroll
```

`tests/pam_harness.py` exercises the PAM module via libpam (build with `--features test-socket`).

## License

MIT, see [LICENSE](LICENSE). Downloaded models (YuNet, SFace) come from OpenCV Zoo under their own licenses.
