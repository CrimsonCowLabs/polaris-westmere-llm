#!/usr/bin/env bash
# Install/refresh the llama-prewarm systemd unit: the pre-warm proxy
# (tools/prewarm.py, #37/#38) on the tailnet address, port 8081, in front of
# llama-server on 8080. Restarts the proxy and waits until /health answers 200
# through it, so a zero exit means the proxy is up and llama-server behind it
# is healthy. Never touches llama-server, its unit or /etc/default/llama-server
# (only reads LLAMA_HOST and LLAMA_PORT from it).
#
# PROXY_TIMEOUT (seconds, default 60) bounds the wait.
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
unit=llama-prewarm
env_file=/etc/default/llama-server
proxy_timeout=${PROXY_TIMEOUT:-60}
step_name="starting"

step() { step_name=$1; echo "==> $1"; }

show_journal() {
  echo "--- last 20 lines of the $unit journal ---" >&2
  sudo journalctl -u "$unit" -n 20 --no-pager >&2 || true
}

on_error() {
  local status=$? line=$1 cmd=$2
  trap - ERR
  echo >&2
  echo "FAILED: $step_name" >&2
  echo "  line $line: $cmd (exit $status)" >&2
  echo "$unit was NOT installed/started cleanly; fix the above and rerun $0" >&2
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

# Value of KEY= in a file: the first word after "=", minus a trailing comment.
file_value() { sed -n "s/^$2=\([^[:space:]#]*\).*/\1/p" "$1" | head -n1; }

step "Checking prerequisites"
for cmd in sudo systemctl curl /usr/bin/python3; do
  command -v "$cmd" >/dev/null || die "'$cmd' not found"
done
[[ -f $env_file ]] || die "$env_file is missing; install llama-server first (deploy/install-llama-server.sh)"
host=$(file_value "$env_file" LLAMA_HOST)
[[ -n $host ]] || die "LLAMA_HOST is missing from $env_file"
port=$(sed -n 's/^Environment=PREWARM_PORT=\([0-9]*\).*/\1/p' "$here/$unit.service")
[[ -n $port ]] || die "no Environment=PREWARM_PORT= in $here/$unit.service"
script=$(sed -n 's|^ExecStart=/usr/bin/python3 -u \([^ ]*\).*|\1|p' "$here/$unit.service")
[[ -f $script ]] || die "the unit runs '$script', which doesn't exist; is the deploy clone at ~/src/pwl-deploy?"

step "Installing systemd unit"
sudo install -m 0644 "$here/$unit.service" "/etc/systemd/system/$unit.service"

step "Reloading systemd and (re)starting $unit"
sudo systemctl daemon-reload
sudo systemctl enable --quiet "$unit"
sudo systemctl restart "$unit"

url="http://$host:$port/health"
step "Waiting up to ${proxy_timeout}s for HTTP 200 from $url"
start=$SECONDS
code=000
while true; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$url" || true)
  [[ $code == 200 ]] && break
  state=$(systemctl is-active "$unit" 2>/dev/null || true)
  case $state in
    active|activating|reloading) ;;
    *) die "$unit is '$state', not running" journal ;;
  esac
  if (( SECONDS - start >= proxy_timeout )); then
    if [[ $code == 000 ]]; then
      die "no answer from $url after ${proxy_timeout}s (service is '$state')" journal
    fi
    die "the proxy answers $url with HTTP $code, not 200: is llama-server healthy? (systemctl status llama-server)" journal
  fi
  sleep 2
done

echo
echo "OK: $unit is up at http://$host:$port, in front of llama-server (ready after $((SECONDS - start))s)"
