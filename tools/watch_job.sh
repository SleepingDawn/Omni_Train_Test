#!/bin/bash
# Watch one Slurm job from the debug node; post start and end to Slack; print one line per event.
# Slack end message: '[Hangang] Slurm job <id> finished (MM-DD HH:MM)' + sacct table
# (JobID JobName State Elapsed ExitCode NodeList). Start message off with NOTIFY_START=0.
# Usage: tools/watch_job.sh <jobid> <run dir> [name]
# Run it under Claude Code's Monitor (each stdout line is an event) or by hand in the foreground.
# Ends by itself: when the job's final state is read from sacct, or after MAX_HOURS.
#
# Slack webhook: read from ~/.config/omni2/slack_webhook (chmod 600; never in this repo).
# Slurm load (HANGANG policy): one `squeue -j <id>` every POLL (default 180) + 0-20 s, never under 60 s; sacct once, only after squeue no longer
# lists the job twice in a row; backoff 60 -> 120 -> 240 ... 900 s on errors / "RPC rate limited".
set -u
JOB=${1:?jobid}; RUN=${2:?run dir}; NAME=${3:-$JOB}
MAX_HOURS=${MAX_HOURS:-30}
POLL=${POLL:-180}; [ "$POLL" -lt 60 ] && POLL=60   # policy: at most one status check a minute
HOOK_FILE=${SLACK_WEBHOOK_FILE:-$HOME/.config/omni2/slack_webhook}
PY=/appsdata/e1448a25/omni2/env/venv/bin/python

slack() {  # $1 = text
  [ -r "$HOOK_FILE" ] || { echo "WARN no webhook file $HOOK_FILE"; return; }
  local body
  body=$("$PY" -I -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "$1")
  curl -sS --max-time 20 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
       --data-binary "$body" "$(cat "$HOOK_FILE")" | grep -q '^200$' || echo "WARN slack post failed"
}

lc_tail() {  # last learning-curve row, valid MAEs
  local lc; lc=$(ls -t "$RUN"/lc*.csv 2>/dev/null | head -1)   # newest leg's learning curve
  [ -n "$lc" ] || { echo "(no lc.csv)"; return; }
  "$PY" -I - "$lc" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print('(lc.csv empty)'); sys.exit()
r = rows[-1]
v = {k.split('validset_')[-1]: r[k] for k in r if 'validset_' in k and k.endswith('_MAE')}
print(f"epoch {r['epoch']} batch {r['batch']} | valid " + ', '.join(f'{k} {float(x):.4g}' for k, x in v.items()))
PY
}

finish_msg() {  # $1 = sacct -P output with header; Slack text in the [Hangang] format
  "$PY" -I - "$1" <<'PY'
import sys
from datetime import datetime
lines = [l.split('|') for l in sys.argv[1].strip().splitlines()]
head, rows = lines[0], lines[1:]
end = rows[0][head.index('End')] if rows else ''
try:
    when = datetime.strptime(end, '%Y-%m-%dT%H:%M:%S').strftime('%m-%d %H:%M')
except ValueError:
    when = end
cols = [c for c in head if c != 'End']
tab = [[r[head.index(c)] for c in cols] for r in [head] + rows]
w = [max(len(r[i]) for r in tab) for i in range(len(cols))]
body = '\n'.join('  '.join(x.ljust(w[i]) for i, x in enumerate(r)).rstrip() for r in tab)
job = rows[0][head.index('JobID')] if rows else '?'
print(f'[Hangang] Slurm job {job} finished ({when})\n```\n{body}\n```')
PY
}

host=$(hostname -s)
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
last=""; gone=0; back=60
echo "WATCH start job $JOB ($NAME) run $RUN on $host"
while [ "$(date +%s)" -lt "$deadline" ]; do
  out=$(squeue -j "$JOB" -h -o '%T|%R' 2>&1); rc=$?
  if [ $rc -ne 0 ] && ! grep -qi 'invalid job id' <<<"$out"; then
    echo "WARN squeue rc=$rc: ${out:0:200} (retry in ${back}s)"
    sleep $back; back=$(( back * 2 > 900 ? 900 : back * 2 )); continue
  fi
  back=60
  st=${out%%|*}
  if [ $rc -ne 0 ] || [ -z "$out" ]; then
    gone=$((gone + 1))
  else
    gone=0
    if [ "$st" != "$last" ]; then
      echo "STATE job $JOB $st ${out#*|}"
      [ "$st" = RUNNING ] && [ "${NOTIFY_START:-1}" = 1 ] && \
        slack "[Hangang] Slurm job $JOB started ($(date +'%m-%d %H:%M')) $NAME on ${out#*|}"
      last=$st
    fi
  fi
  if [ $gone -ge 2 ]; then
    fin=$(sacct -j "$JOB" -X -P -o JobID,JobName%40,State,Elapsed,ExitCode,NodeList,End 2>&1)
    rec=$(sed -n 2p <<<"$fin")
    IFS='|' read -r _ _ state el ec nl _ <<<"$rec"; state=${state%% *}
    case $state in
      COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE)
        lct=$(lc_tail)
        slack "$(finish_msg "$fin")"
        echo "JOB_END job $JOB $state exit $ec elapsed $el nodes $nl | $lct"
        exit 0 ;;
      *) echo "WARN job gone from squeue, sacct says '${fin:0:200}'; waiting"; gone=0 ;;
    esac
  fi
  sleep $(( POLL + RANDOM % 21 ))
done
echo "JOB_END job $JOB UNKNOWN (watcher stopped after ${MAX_HOURS} h; check sacct)"
slack "[Hangang] Slurm job $JOB ($NAME): watcher stopped after ${MAX_HOURS} h, state unknown"
