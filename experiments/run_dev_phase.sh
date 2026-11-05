#!/bin/sh
# Phase 1 in V3 order; each step's console output goes to its own timestamped log.
set -e
cd "$(dirname "$0")/.."
mkdir -p results/logs
for step in mc precheck evalsize alpha; do
  python3 -m experiments.dev_phase "$step" "$@" > "results/logs/dev_${step}_console_$(date +%Y%m%d-%H%M%S).log" 2>&1
done
