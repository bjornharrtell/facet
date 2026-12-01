#!/bin/sh
# One-shot local migration: install facet, enroll, enable in PAM, verify, then remove Howdy.
set -e
cd "$(dirname "$0")/.."
ME=${SUDO_USER:-$USER}

make build
sudo make install
sudo systemctl daemon-reload
sudo systemctl enable facetd.socket facetd.service
sudo systemctl restart facetd.socket
sudo systemctl restart facetd.service

if [ ! -f "/var/lib/facet/$ME.emb" ] || ! sudo test -s "/var/lib/facet/$ME.emb"; then
  echo; echo ">>> Sit in front of the camera. Enrolling in 3s..."; sleep 3
  sudo env SUDO_USER="$ME" facet enroll
fi

sudo pam-auth-update --package
sudo -k
echo; echo ">>> Testing sudo with face (Howdy still installed, facet has priority)..."
START=$(date +%s)
sudo -k; sudo true && echo "sudo OK in $(( $(date +%s) - START ))s" || { echo "sudo failed - NOT removing Howdy"; exit 1; }
sudo journalctl -u facetd --since "-1min" --no-pager | tail -4

echo; printf "Remove Howdy now? [y/N] "; read a
[ "$a" = y ] || exit 0
sudo apt-get purge -y howdy howdy-gtk
sudo rm -rf /etc/howdy
sudo rm -f /etc/apt/sources.list.d/boltgolt-ubuntu-howdy-resolute.sources
sudo pam-auth-update --package
grep -rl howdy /etc/pam.d || echo "no howdy left in PAM"
sudo -k; sudo true && echo "sudo still works"
