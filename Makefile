PREFIX ?= /usr
MODELS = models/face_detection_yunet_2023mar.onnx models/face_recognition_sface_2021dec.onnx

.PHONY: build install uninstall
build:
	cargo build --release --locked
install:
	@for m in $(MODELS); do test -f $$m || { echo "run scripts/fetch-models.sh first"; exit 1; }; done
	install -Dm755 target/release/facetd $(DESTDIR)$(PREFIX)/libexec/facetd
	install -Dm755 target/release/facet $(DESTDIR)$(PREFIX)/bin/facet
	install -Dm644 target/release/libpam_facet.so $(DESTDIR)/lib/security/pam_facet.so
	install -Dm644 -t $(DESTDIR)$(PREFIX)/share/facet/models $(MODELS)
	install -Dm644 packaging/pam-config $(DESTDIR)/usr/share/pam-configs/facet
	install -Dm644 -t $(DESTDIR)/etc/systemd/system packaging/facetd.socket packaging/facetd.service
uninstall:
	rm -f $(PREFIX)/libexec/facetd $(PREFIX)/bin/facet /lib/security/pam_facet.so
	rm -f /usr/share/pam-configs/facet
	rm -rf $(PREFIX)/share/facet /etc/systemd/system/facetd.socket /etc/systemd/system/facetd.service
