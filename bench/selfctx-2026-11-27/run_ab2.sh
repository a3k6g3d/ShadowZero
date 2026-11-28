#!/bin/bash
# STATUS 232, second round: 'snap' (off, and the 65% snapshot off) against 'on' again, task A then B, A-B-B-A; 8091 test server.  Results: results2.jsonl.
D="$(cd "$(dirname "$0")" && pwd)"
for run in "snap A" "on A" "on A" "snap A" "on B" "snap B" "snap B" "on B"; do
  set -- $run
  if curl -s -o /dev/null --max-time 2 http://127.0.0.1:8081/health; then echo "8081 is up: the user's server is back, stopping"; exit 2; fi
  echo "== $(date +%T) $1 $2"
  node "$D/ab_selfctx.js" "$1" "$2" 8091 "$D/results2.jsonl" | cut -c1-700
done
echo "== done $(date +%T)"
