#!/usr/bin/env bash
# Split one suite across two workers with --tasks, then merge their summaries.
#
#   examples/split_and_merge.sh                  # reach with the idle policy
#   POLICY=examples/my_policy.py:MyPolicy examples/split_and_merge.sh
#   OUT_DIR=runs/reach examples/split_and_merge.sh
#
# Each worker writes its summary (--out) and an episode log next to it, so a
# crashed worker reruns the same command with --resume. `hibench merge` refuses
# parts whose options, policy or protocol version differ. Workers here run one
# after the other; on a cluster each line is its own job.
#
# Environment:
#   HIBENCH   hibench command [hibench]; e.g. HIBENCH="python -m hibench.cli"
#   SUITE     suite [reach]
#   POLICY    --policy value [idle]
#   OUT_DIR   where the summaries go [a new temporary directory]
set -euo pipefail

HIBENCH="${HIBENCH:-hibench}"
SUITE="${SUITE:-reach}"
POLICY="${POLICY:-idle}"
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
mkdir -p "$OUT_DIR"

start=$(date +%s)
# reach has tasks 0-2: worker 0 takes 0-1, worker 1 takes 2.
$HIBENCH run "$SUITE" --policy "$POLICY" -o max_steps=10 --tasks 0-1 --out "$OUT_DIR/w0.json"
$HIBENCH run "$SUITE" --policy "$POLICY" -o max_steps=10 --tasks 2 --out "$OUT_DIR/w1.json"
wall=$(( $(date +%s) - start ))

$HIBENCH merge "$OUT_DIR/w0.json" "$OUT_DIR/w1.json" --wall-s "$wall" --out "$OUT_DIR/summary.json"
echo "summary: $OUT_DIR/summary.json"
