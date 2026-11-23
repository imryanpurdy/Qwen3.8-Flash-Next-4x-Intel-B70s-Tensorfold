#!/usr/bin/env bash
# Stops the server ./start.sh started: SIGINT (in-flight requests drain, then it exits), then waits up to 120 s.
# It never force-kills: a kill while kernels are in flight can reset the GPU engine. A server that does not exit is
# reported, and left for you to look at.
set -euo pipefail
cd "$(dirname "$0")"
PIDF=.state/serve.pid
[ -f "$PIDF" ] || { echo "stop.sh: nothing running (no .state/serve.pid)"; exit 0; }
PID=$(cat "$PIDF")
if ! kill -0 "$PID" 2> /dev/null; then
  echo "stop.sh: pid $PID is not running"
  rm -f "$PIDF"
  exit 0
fi
grep -q tensorfold-native "/proc/$PID/cmdline" 2> /dev/null || { echo "stop.sh: pid $PID is not the server; not touching it" >&2; exit 1; }
kill -INT "$PID"
echo "stop.sh: draining pid $PID"
for _ in $(seq 1 120); do
  if ! kill -0 "$PID" 2> /dev/null; then
    rm -f "$PIDF"
    echo "stop.sh: stopped"
    exit 0
  fi
  sleep 1
done
echo "stop.sh: pid $PID is still running after 120 s; not killing it (see .state/serve.log)" >&2
exit 1
