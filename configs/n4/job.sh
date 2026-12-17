#!/bin/bash
#SBATCH --job-name=omni-l3i5-n4
#SBATCH --partition=normal
#SBATCH --comment="field=mse;appl=pytorch-ddp"
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
# train_test n4: SevenNet-l3i5 fine-tune, 1-epoch scaling run on 4 node(s) x 4 GH200 (configs/train_test, see README.md).
# omni2 copy of SevenNet_dev/train/omni/job.sh (account e1448a25). Changes from the repo script:
# - partition normal; no #SBATCH --cpus-per-task (local.md); srun keeps --cpus-per-task
# - set-env.sh by absolute path, with VENV / UV_CACHE_DIR of omni2
# - srun shape taken from the allocation (same script for 1 GPU, 1 node and 2 node runs)
# One leg of --time (longer runs continue from the newest checkpoint), one task per GPU. data.batch_size is per GPU.
# No resubmission here: legs are chained at submission with --dependency=afterok. A leg stopped by TRAIN_WALL
# exits 0 and the next one continues from the newest checkpoint. Any failure exits non-zero and stops the chain.
TRAIN_WALL=${TRAIN_WALL:-160m}   # --time 03:00:00 minus 20 min (GNU timeout needs a single unit)
NEPOCH=1                          # finished when checkpoint_${NEPOCH}.pth exists
CPT=${CPT:-72}                    # cpus per task: 72 = one GH200 NUMA node (4 tasks per node, or a 1 GPU job)
export VENV=/appsdata/e1448a25/omni2/env/venv
export UV_CACHE_DIR=/scratch/e1448a25/.uv-cache
ENVSH=/home01/e1448a25/workdir/omni2/SevenNet_dev/envsetup/set-env.sh

source "$ENVSH" || exit 1
cd "$SLURM_SUBMIT_DIR"
echo "leg start $(date) job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

if [ -f checkpoint_${NEPOCH}.pth ]; then echo "already finished"; exit 0; fi

# newest intermediate checkpoint -> continue config
latest=$(ls -t checkpoint_*.pth 2>/dev/null | grep -v -e init -e best | head -1)
INPUT=input.yaml
if [ -n "$latest" ]; then
  echo "resume from $latest"
  python -I - "$latest" <<'PY' || exit 1
import sys, yaml
cfg = yaml.safe_load(open('input.yaml'))
cfg['train']['continue'] = {'checkpoint': sys.argv[1], 'reset_optimizer': False,
                            'reset_scheduler': False, 'reset_epoch': False,
                            'reset_data_progress': False}
yaml.safe_dump(cfg, open('input_continue.yaml', 'w'), sort_keys=False)
PY
  INPUT=input_continue.yaml
fi

# LunaTP kernels, built once on the batch host, cache in $LUNAEQ_CACHE_DIR
if [ ! -f .lunatp_ready ]; then
  ckpt=$(python -I -c "import yaml; print(yaml.safe_load(open('input.yaml'))['train']['continue']['checkpoint'])")
  sevenn lunatp_precompile "$ckpt" --train --max_workers 48 > precompile.log 2>&1 || { echo "precompile failed"; exit 1; }
  touch .lunatp_ready
fi

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 >> gpu.log &
gmon=$!

NN=$SLURM_JOB_NUM_NODES
NPN=${SLURM_NTASKS_PER_NODE%%(*}
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export SEVENN_DIST_TIMEOUT_MIN=15   # NCCL watchdog: a hung rank ends the job after ~16 min
# init and network choice only (small): a multi-node log must show 'Using network AWS Libfabric', not Socket
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export INPUT ENVSH

# each task sources set-env.sh on its own node: srun does not carry ulimit -n
# --kill-on-bad-exit=1: one dead rank ends the step within seconds
timeout --signal=TERM --kill-after=5m $TRAIN_WALL \
  srun --nodes=$NN --ntasks=$((NN * NPN)) --ntasks-per-node=$NPN --cpus-per-task=$CPT --cpu-bind=cores \
       --gpu-bind=none --gres-flags=allow-task-sharing --kill-on-bad-exit=1 \
  bash -c '
    source "$ENVSH" || exit 1
    export PYTORCH_ALLOC_CONF=expandable_segments:True
    export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
    export LOCAL_WORLD_SIZE=${SLURM_NTASKS_PER_NODE%%(*}
    [ "$SLURM_LOCALID" = 0 ] && echo "$(hostname) rank $RANK ulimit-n $(ulimit -n) NCCL_NET=$NCCL_NET NCCL_PROTO=$NCCL_PROTO plugin=$NCCL_NET_PLUGIN"
    exec sevenn "$INPUT" -d'
rc=$?
kill $gmon
echo "leg end $(date) rc=$rc"

if [ -f checkpoint_${NEPOCH}.pth ]; then
  echo "run finished"
  exit 0
elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
  echo "wall limit reached, next leg continues"
  exit 0
fi
echo "training exited with rc=$rc (not timeout)"
exit $rc
