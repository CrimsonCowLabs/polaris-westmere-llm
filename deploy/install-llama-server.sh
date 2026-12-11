#!/usr/bin/env bash
# Install/refresh the llama-server systemd unit and its chat template. Creates
# /etc/default/llama-server from the example on first run, filling in this
# host's Tailscale IP.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sudo install -m 0644 "$here/llama-server.service" /etc/systemd/system/llama-server.service
# Stock gpt-oss template with a pinnable "Current date:" line (#11).
sudo install -D -m 0644 "$here/gpt-oss-pinned-date.jinja" /etc/llama-server/gpt-oss-pinned-date.jinja
if [[ ! -f /etc/default/llama-server ]]; then
  ip=$(tailscale ip -4)
  sed -e "s/^LLAMA_HOST=.*/LLAMA_HOST=$ip/" \
      -e "s/\"current_date\":\"[0-9-]*\"/\"current_date\":\"$(date +%F)\"/" \
      "$here/llama-server.env.example" | sudo tee /etc/default/llama-server >/dev/null
elif ! grep -q -- '--chat-template-file /etc/llama-server/gpt-oss-pinned-date.jinja' /etc/default/llama-server; then
  echo "note: /etc/default/llama-server doesn't use the pinned-date template;" \
       "see LLAMA_ARGS in $here/llama-server.env.example" >&2
fi
sudo systemctl daemon-reload
sudo systemctl enable --now llama-server
sudo systemctl restart llama-server
