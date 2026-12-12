#!/usr/bin/env bash
# Install/refresh the llama-server systemd unit and its chat template. Creates
# /etc/default/llama-server from the example on first run, filling in this
# host's Tailscale IP. Restarts the service and waits until /health answers, so
# a zero exit means the server is actually serving.
#
# HEALTH_TIMEOUT (seconds, default 300) bounds the wait for the model to load.
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
env_file=/etc/default/llama-server
health_timeout=${HEALTH_TIMEOUT:-300}
step_name="starting"

step() { step_name=$1; echo "==> $1"; }

show_journal() {
  echo "--- last 20 lines of the llama-server journal ---" >&2
  sudo journalctl -u llama-server -n 20 --no-pager >&2 || true
}

on_error() {
  local status=$? line=$1 cmd=$2
  trap - ERR
  echo >&2
  echo "FAILED: $step_name" >&2
  echo "  line $line: $cmd (exit $status)" >&2
  echo "llama-server was NOT installed/started cleanly; fix the above and rerun $0" >&2
  exit "$status"
}
trap 'on_error "$LINENO" "$BASH_COMMAND"' ERR

die() {
  trap - ERR
  echo >&2
  echo "FAILED: $step_name" >&2
  echo "  $1" >&2
  [[ ${2:-} == journal ]] && show_journal
  exit 1
}

# Value of KEY= in the env file: the first word after "=", minus a trailing comment.
env_value() { sed -n "s/^$1=\([^[:space:]#]*\).*/\1/p" "$env_file" | head -n1; }

step "Checking prerequisites"
for cmd in sudo systemctl curl; do
  command -v "$cmd" >/dev/null || die "'$cmd' not found on PATH"
done

step "Installing systemd unit"
sudo install -m 0644 "$here/llama-server.service" /etc/systemd/system/llama-server.service

# Stock gpt-oss template with a pinnable "Current date:" line (#11).
step "Installing pinned-date chat template"
sudo install -D -m 0644 "$here/gpt-oss-pinned-date.jinja" /etc/llama-server/gpt-oss-pinned-date.jinja

if [[ ! -f $env_file ]]; then
  step "Creating $env_file from the example"
  # "|| true" inside the substitution keeps a tailscale failure away from the
  # ERR trap (set -E would run it in the subshell); the empty check reports it.
  ip=$(tailscale ip -4 || true)
  ip=${ip%%$'\n'*}
  [[ -n $ip ]] || die "'tailscale ip -4' gave no address; is tailscale up?"
  sed -e "s/^LLAMA_HOST=.*/LLAMA_HOST=$ip/" \
      -e "s/\"current_date\":\"[0-9-]*\"/\"current_date\":\"$(date +%F)\"/" \
      "$here/llama-server.env.example" | sudo tee "$env_file" >/dev/null
  echo "    LLAMA_HOST=$ip"
else
  step "Keeping existing $env_file"
  if ! grep -q -- '--chat-template-file /etc/llama-server/gpt-oss-pinned-date.jinja' "$env_file"; then
    echo "    note: $env_file doesn't use the pinned-date template;" \
         "see LLAMA_ARGS in $here/llama-server.env.example" >&2
  fi
fi

host=$(env_value LLAMA_HOST)
port=$(env_value LLAMA_PORT)
[[ -n $host && -n $port ]] || die "LLAMA_HOST or LLAMA_PORT is missing from $env_file"

step "Reloading systemd and (re)starting llama-server"
sudo systemctl daemon-reload
sudo systemctl enable --quiet llama-server
sudo systemctl restart llama-server

url="http://$host:$port/health"
step "Waiting up to ${health_timeout}s for $url"
start=$SECONDS
dots=0
while true; do
  if curl -sf -o /dev/null --max-time 5 "$url"; then
    break
  fi
  dots=1
  # "activating" covers ExecStartPre waiting for tailscale0; anything else
  # (failed, or inactive after exhausting restarts) means it isn't coming up.
  state=$(systemctl is-active llama-server 2>/dev/null || true)
  case $state in
    active|activating|reloading) ;;
    *) die "llama-server is '$state', not running" journal ;;
  esac
  (( SECONDS - start < health_timeout )) \
    || die "no healthy answer from $url after ${health_timeout}s (service is '$state'); raise HEALTH_TIMEOUT if the model is still loading" journal
  printf '.'
  sleep 5
done
if (( dots )); then echo; fi

echo
echo "OK: llama-server is up and healthy at http://$host:$port (ready after $((SECONDS - start))s)"
