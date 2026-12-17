#!/bin/bash
# Watch one Slurm job from the debug node; post start and end to Slack; print one line per event.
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
  [ -f "$RUN/lc.csv" ] || { echo "(no lc.csv)"; return; }
  "$PY" -I - "$RUN/lc.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print('(lc.csv empty)'); sys.exit()
r = rows[-1]
v = {k.split('_validset_')[-1]: r[k] for k in r if '_validset_' in k and k.endswith('_MAE')}
print(f"epoch {r['epoch']} batch {r['batch']} | valid " + ', '.join(f'{k} {float(x):.4g}' for k, x in v.items()))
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
      [ "$st" = RUNNING ] && slack ":arrow_forward: omni $NAME (job $JOB) RUNNING on ${out#*|}"
      last=$st
    fi
  fi
  if [ $gone -ge 2 ]; then
    fin=$(sacct -j "$JOB" -X -n -P -o State,ExitCode,Elapsed,NodeList 2>&1)
    state=${fin%%|*}; state=${state%% *}
    case $state in
      COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE)
        IFS='|' read -r _ ec el nl <<<"$fin"
        lct=$(lc_tail)
        icon=':white_check_mark:'; [ "$state" = COMPLETED ] || icon=':x:'
        slack "$icon omni $NAME (job $JOB) $state exit $ec elapsed $el on $nl
$lct"
        echo "JOB_END job $JOB $state exit $ec elapsed $el nodes $nl | $lct"
        exit 0 ;;
      *) echo "WARN job gone from squeue, sacct says '${fin:0:200}'; waiting"; gone=0 ;;
    esac
  fi
  sleep $(( POLL + RANDOM % 21 ))
done
echo "JOB_END job $JOB UNKNOWN (watcher stopped after ${MAX_HOURS} h; check sacct)"
slack ":warning: omni $NAME (job $JOB): watcher stopped after ${MAX_HOURS} h, state unknown"
