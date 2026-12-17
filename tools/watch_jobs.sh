#!/bin/bash
# Watch several Slurm jobs with one `squeue -j id1,id2,...` per poll; post start and end of each to Slack.
# Usage: tools/watch_jobs.sh <jobid>:<run dir>:<name> [<jobid>:<run dir>:<name> ...]
# Exits after the poll round in which one or more jobs ended (prints one JOB_END line per ended job), so the
# caller (Claude Code background task) wakes up, handles the results and starts it again for the remaining jobs.
# Start notices are sent once per job: the state is kept in STATE_FILE across restarts.
# Slurm load (HANGANG policy): one squeue for all jobs every POLL (default 180) + 0-20 s, never under 60 s;
# sacct once for the jobs that left squeue in two polls in a row; backoff 60 -> 900 s on errors.
# Slack: '[Hangang] Slurm job <id> started/finished (MM-DD HH:MM)', GOAL/PURPOSE from <run dir>/goal.<id>.txt
# (tools/submit.sh), sacct table in a code block; webhook in
# ~/.config/omni2/slack_webhook (chmod 600; never in this repo).
set -u
[ $# -ge 1 ] || { echo "usage: $0 jobid:rundir:name ..."; exit 2; }
MAX_HOURS=${MAX_HOURS:-30}
POLL=${POLL:-180}; [ "$POLL" -lt 60 ] && POLL=60
HOOK_FILE=${SLACK_WEBHOOK_FILE:-$HOME/.config/omni2/slack_webhook}
STATE_FILE=${STATE_FILE:-/scratch/e1448a25/omni2/train_test/.watch_state}
PY=/appsdata/e1448a25/omni2/env/venv/bin/python
touch "$STATE_FILE"

declare -A RUN NAME GONE
IDS=()
for spec in "$@"; do
  IFS=':' read -r j r n <<<"$spec"
  IDS+=("$j"); RUN[$j]=$r; NAME[$j]=${n:-$j}; GONE[$j]=0
done

slack() {  # $1 = text
  [ -r "$HOOK_FILE" ] || { echo "WARN no webhook file $HOOK_FILE"; return; }
  local body
  body=$("$PY" -I -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "$1")
  curl -sS --max-time 20 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
       --data-binary "$body" "$(cat "$HOOK_FILE")" | grep -q '^200$' || echo "WARN slack post failed"
}

lc_tail() {  # $1 = run dir; newest leg's last learning-curve row, valid MAEs
  local lc; lc=$(ls -t "$1"/lc*.csv 2>/dev/null | head -1)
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

finish_msg() {  # $1 = sacct -P output (header + one row), $2 = goal lines: Slack text in the [Hangang] format
  "$PY" -I - "$1" "${2:-}" <<'PY'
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
goal = sys.argv[2].strip() if len(sys.argv) > 2 else ''
print(f'[Hangang] Slurm job {job} finished ({when})' + (f'\n{goal}' if goal else '') + f'\n```\n{body}\n```')
PY
}

goal_lines() {  # $1 = job id, $2 = run dir: GOAL / PURPOSE lines recorded by tools/submit.sh
  grep -E '^(GOAL|PURPOSE):' "$2/goal.$1.txt" 2>/dev/null || true
}

noted() { grep -q "^$1 $2\$" "$STATE_FILE"; }   # was a notice for (job, state) already sent?
note() { echo "$1 $2" >> "$STATE_FILE"; }

deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
back=60
echo "WATCH start jobs ${IDS[*]} on $(hostname -s)"
while [ "$(date +%s)" -lt "$deadline" ]; do
  idl=$(IFS=,; echo "${IDS[*]}")
  out=$(squeue -j "$idl" -h -o '%i|%T|%R' 2>&1); rc=$?
  if [ $rc -ne 0 ]; then
    if grep -qi 'invalid job id' <<<"$out"; then out=""; else
      echo "WARN squeue rc=$rc: ${out:0:200} (retry in ${back}s)"
      sleep $back; back=$(( back * 2 > 900 ? 900 : back * 2 )); continue
    fi
  fi
  back=60
  gone_ids=()
  for j in "${IDS[@]}"; do
    line=$(grep "^$j|" <<<"$out" || true)
    if [ -z "$line" ]; then
      GONE[$j]=$(( GONE[$j] + 1 )); [ "${GONE[$j]}" -ge 2 ] && gone_ids+=("$j")
      continue
    fi
    GONE[$j]=0
    IFS='|' read -r _ st where <<<"$line"
    if ! noted "$j" "$st"; then
      echo "STATE job $j ${NAME[$j]} $st $where"
      [ "$st" = RUNNING ] && [ "${NOTIFY_START:-1}" = 1 ] && \
        slack "$(printf '[Hangang] Slurm job %s started (%s) %s on %s\n%s' "$j" "$(date +'%m-%d %H:%M')" \
                 "${NAME[$j]}" "$where" "$(goal_lines "$j" "${RUN[$j]}")")"
      note "$j" "$st"
    fi
  done
  ended=0
  if [ ${#gone_ids[@]} -gt 0 ]; then
    gl=$(IFS=,; echo "${gone_ids[*]}")
    fin=$(sacct -j "$gl" -X -P -o JobID,JobName%40,State,Elapsed,ExitCode,NodeList,End 2>&1)
    head=$(sed -n 1p <<<"$fin")
    for j in "${gone_ids[@]}"; do
      rec=$(grep "^$j|" <<<"$fin" || true)
      IFS='|' read -r _ _ state el ec nl _ <<<"$rec"; state=${state%% *}
      case $state in
        COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE)
          slack "$(finish_msg "$head
$rec" "$(goal_lines "$j" "${RUN[$j]}")")"
          note "$j" "END"
          echo "JOB_END job $j ${NAME[$j]} $state exit $ec elapsed $el nodes $nl | $(lc_tail "${RUN[$j]}")"
          ended=1 ;;
        *) echo "WARN job $j gone from squeue, sacct says '${rec:0:200}'; waiting"; GONE[$j]=0 ;;
      esac
    done
  fi
  [ $ended -eq 1 ] && exit 0
  sleep $(( POLL + RANDOM % 21 ))
done
echo "JOB_END UNKNOWN jobs ${IDS[*]}: watcher stopped after ${MAX_HOURS} h (check sacct)"
slack "[Hangang] watcher for jobs ${IDS[*]} stopped after ${MAX_HOURS} h, state unknown"
