#!/usr/bin/env bash
# Install/refresh the llama-server systemd unit. Creates /etc/default/llama-server
# from the example on first run, filling in this host's Tailscale IP.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sudo install -m 0644 "$here/llama-server.service" /etc/systemd/system/llama-server.service
if [[ ! -f /etc/default/llama-server ]]; then
  ip=$(tailscale ip -4)
  sed "s/^LLAMA_HOST=.*/LLAMA_HOST=$ip/" "$here/llama-server.env.example" | sudo tee /etc/default/llama-server >/dev/null
fi
sudo systemctl daemon-reload
sudo systemctl enable --now llama-server
sudo systemctl restart llama-server
