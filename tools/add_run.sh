#!/bin/bash
# Copy one finished (or stopped) run folder into experiments/<name>/ of this repo.
# Usage (from anywhere):  tools/add_run.sh <run dir on /scratch> <name>
#   e.g. tools/add_run.sh /scratch/e1448a25/omni2/train_test/n1 epoch1_n1   (names used by analysis/plot_runs.py)
# Copies inputs, logs and learning curve; of the checkpoints only checkpoint_best.pth and the final
# checkpoint_<epoch>.pth (no intermediate checkpoint_<epoch>_<n>.pth, no checkpoint_0.pth).
# slurm.<id>.out/.err are copied as stdout.<id>.log / stderr.<id>.log (several legs keep all their logs).
# Small, flat copy (no recursion): safe on the debug node.
set -euo pipefail
src=${1:?run dir}; name=${2:?name}
repo=$(cd "$(dirname "$0")/.." && pwd)
dst=$repo/experiments/$name
mkdir -p "$dst"
cd "$src"
# lc.csv, then lc0.csv, lc1.csv ... from resumed legs (sevenn unique_filepath); log.sevenn is appended by every leg
for f in input.yaml input_continue.yaml job.sh dataset.py lc*.csv log*.sevenn gpu.log precompile.log \
         goal.*.txt checkpoint_best.pth; do
  [ -f "$f" ] && cp -p "$f" "$dst/"
done
# final checkpoint: checkpoint_<int>.pth with the largest epoch
final=$(ls checkpoint_[0-9]*.pth 2>/dev/null | grep -E '^checkpoint_[0-9]+\.pth$' | grep -v '^checkpoint_0\.pth$' \
        | sort -t_ -k2 -n | tail -1 || true)
[ -n "$final" ] && cp -p "$final" "$dst/"
for f in slurm.*.out slurm.*.err; do
  [ -f "$f" ] || continue
  id=${f#slurm.}; id=${id%.*}
  case $f in *.out) cp -p "$f" "$dst/stdout.$id.log" ;; *.err) cp -p "$f" "$dst/stderr.$id.log" ;; esac
done
# Slurm accounting of every job of this run (one sacct call by job ids)
ids=$(ls slurm.*.out 2>/dev/null | sed -E 's/^slurm\.([0-9]+)\.out$/\1/' | paste -sd, -)
[ -n "$ids" ] && sacct -j "$ids" -X -o JobID,JobName%24,Partition,State,ExitCode,Start,End,Elapsed,NNodes,NodeList,AllocTRES%60 \
  > "$dst/sacct.txt" 2>&1 || true
ls -la "$dst"
