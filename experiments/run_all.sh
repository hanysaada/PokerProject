#!/bin/sh
# Phase 2 + Phase 3, unattended. Each experiment: own timestamped console log, then a git commit of its results
# (NOTE: this commits to the current git repository after every step).
# Resumable: rerunning skips finished jobs. Usage: experiments/run_all.sh [workers]
W=${1:-8}
cd "$(dirname "$0")/.."
mkdir -p results/logs
step() {
  name=$1; shift
  log="results/logs/${name}_console_$(date +%Y%m%d-%H%M%S).log"
  echo "$(date '+%Y-%m-%d %H:%M:%S') START $name" >> results/logs/run_all_progress.log
  if "$@" --workers "$W" > "$log" 2>&1; then status=OK; else status=FAILED; fi
  echo "$(date '+%Y-%m-%d %H:%M:%S') $status $name" >> results/logs/run_all_progress.log
  git add -A results PROJECT_PLAN.md >/dev/null 2>&1
  git commit -q -m "Results: $name ($status)" >/dev/null 2>&1
}
step core_exp1_exp2 python3 -m experiments.run_experiments
for e in e3 e7 e4 e6 e8 l2 s1 l1 s2 e5 c1; do
  step "secondary_$e" python3 -m experiments.secondary "$e"
done
step agreement_ceiling python3 -m experiments.agreement_ceiling
echo "$(date '+%Y-%m-%d %H:%M:%S') ALL DONE" >> results/logs/run_all_progress.log
