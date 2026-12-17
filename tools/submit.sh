#!/bin/bash
# Submit a Slurm job from the current directory and record its goal and purpose.
# Usage: tools/submit.sh -g "GOAL" -p "PURPOSE" [sbatch options] job.sh
#   '<jobid>' in GOAL or PURPOSE is replaced by the new job id (e.g. "output logs/run.<jobid>.out").
# Writes ./goal.<jobid>.txt (GOAL, PURPOSE, SUBMITTED lines; read by watch_jobs.sh for the Slack notices and
# copied by add_run.sh) and appends one line to $GOAL_INDEX. Prints the job id.
# One sbatch call, no retry: if sbatch fails or returns no id, nothing is recorded (HANGANG policy: do not
# resubmit at once; check for the job name first).
set -euo pipefail
GOAL_INDEX=${GOAL_INDEX:-/scratch/e1448a25/omni2/job_goals.tsv}
goal=""; purpose=""
while getopts "g:p:" opt; do
  case $opt in g) goal=$OPTARG ;; p) purpose=$OPTARG ;; *) exit 2 ;; esac
done
shift $((OPTIND - 1))
[ -n "$goal" ] && [ -n "$purpose" ] && [ $# -ge 1 ] || { echo "usage: $0 -g GOAL -p PURPOSE [sbatch options] job.sh" >&2; exit 2; }

out=$(sbatch --parsable "$@")
jobid=${out%%;*}
[[ $jobid =~ ^[0-9]+$ ]] || { echo "sbatch returned no job id: $out" >&2; exit 1; }
goal=${goal//<jobid>/$jobid}; purpose=${purpose//<jobid>/$jobid}
{
  echo "GOAL: $goal"
  echo "PURPOSE: $purpose"
  echo "SUBMITTED: $(date +'%Y-%m-%d %H:%M') from $PWD: sbatch $*"
} > "goal.$jobid.txt"
printf '%s\t%s\t%s\t%s\t%s\n' "$jobid" "$(date +'%Y-%m-%d %H:%M')" "$PWD" "$goal" "$purpose" >> "$GOAL_INDEX"
echo "$jobid"
