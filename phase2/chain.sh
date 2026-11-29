#!/bin/bash
# Phase-2 stage chain on one 8-GPU node.
#   P2_SITE=<site.env> STAGES="stage0 stage1a stage1b" bash phase2/chain.sh
# For every stage: plan lanes, release placeholder occupiers on the lane GPUs,
# list them in park_guard's no_floor file (timed cards never share a duty-cycle
# load), run all lanes in parallel, wait.  When the chain ends (or dies), the
# no_floor entries are removed and every GPU is parked again.
set -u
: "${P2_SITE:?set P2_SITE}"
source "$P2_SITE"
REPO=$(cd "$(dirname "$0")/.." && pwd)
FREE=${P2_FREE_GPUS:-/llm-align/liuchonghan/runs/ovb_paper/code/paper/free_gpus.sh}
PARK=${P2_PARK_GPUS:-/llm-align/liuchonghan/runs/ovb_paper/code/paper/park_gpus.sh}
NOFLOOR=/dev/shm/liuchonghan_zhanka/no_floor_gpus
export P2_PARK_GPUS="$PARK"
export P2_NOFLOOR_FILE="$NOFLOOR"
LOG=$P2_ROOT/logs/chain.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

finish() {
  say "chain exit: removing no_floor entries and parking GPUs"
  rm -f "$NOFLOOR"
  sleep 5
  bash "$PARK" "0 1 2 3 4 5 6 7" >/dev/null 2>&1
}
trap finish EXIT

cd "$REPO"
export PYTHONPATH=$REPO
for stage in ${STAGES:?set STAGES}; do
  RUN=$P2_RUNS/$stage
  mkdir -p "$RUN"
  all_lanes=$($PY -m phase2.plan "$stage" "$RUN") || { say "plan $stage failed"; exit 2; }
  lanes=$($PY -m phase2.lane --pending "$RUN") || { say "pending check $stage failed"; exit 2; }
  if [ -z "$lanes" ]; then
    say "stage $stage already complete (all_lanes=[$all_lanes]), skipping"
    continue
  fi
  gpus=$($PY -c "import json,sys; r,ls=sys.argv[1],sys.argv[2].split(); print(' '.join(sorted({str(g) for l in ls for g in json.load(open(f'{r}/lanes/{l}.json'))['gpus']})))" "$RUN" "$lanes")
  say "stage $stage active_lanes=[$lanes] gpus=[$gpus]"
  mkdir -p "$(dirname "$NOFLOOR")"
  for g in $gpus; do grep -qx "$g" "$NOFLOOR" 2>/dev/null || echo "$g" >> "$NOFLOOR"; done
  sleep 3
  bash "$FREE" "$gpus" >> "$LOG" 2>&1 || say "warning: free_gpus reported busy cards"
  pids=""
  for lane in $lanes; do
    $PY -m phase2.lane "$RUN" "$lane" > "$RUN/lane_$lane.log" 2>&1 &
    pids="$pids $!"
  done
  for p in $pids; do wait "$p"; done
  say "stage $stage done"
  if [ -n "${P2_AFTER_STAGE:-}" ]; then $P2_AFTER_STAGE "$stage" "$RUN" >> "$LOG" 2>&1; fi
done
say "CHAIN_DONE stages=[$STAGES]"
