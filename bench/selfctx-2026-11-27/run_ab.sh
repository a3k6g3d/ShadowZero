#!/bin/bash
# STATUS 232 A/B: the model managing its own context (on) against the page's own folding (off), task A then B, each A-B-B-A, on the 8091 test server
# (16K window).  Stops when the user's server (8081) comes back up.  Results: results.jsonl beside this script.
D="$(cd "$(dirname "$0")" && pwd)"
H="$D/ab_selfctx.js"
OUT="$D/results.jsonl"
for run in "on A" "off A" "off A" "on A" "off B" "on B" "on B" "off B"; do
  set -- $run
  if curl -s -o /dev/null --max-time 2 http://127.0.0.1:8081/health; then echo "8081 is up: the user's server is back, stopping"; exit 2; fi
  echo "== $(date +%T) $1 $2"
  node "$H" "$1" "$2" 8091 "$OUT" | cut -c1-400
done
echo "== done $(date +%T)"
