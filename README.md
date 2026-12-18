# omni_train_test: SevenNet-l3i5 on MPtrj, 20-epoch GPU / node scaling (KISTI HANGANG, GH200)

The pretrained SevenNet-l3i5 (`sevenn/pretrained_potentials/SevenNet_l3i5/checkpoint_l3i5.pth`,
SevenNet 0.13.0 from the `train-v2` branch of SevenNet_dev) is fine-tuned for 20 epochs of
MPtrj (CHGNet uncorrected, `chg_uncorr/lmdb`: 1,575,394 train, last 5,000 valid) on 1, 2 and 4 GPUs
of one node and on 2 and 4 nodes. The goal is the time gain from GPU and node parallelism and an
analysis of how training can be accelerated on this hardware (GH200 nodes, 4 GPUs each, Slingshot).

![Validation MAE and learning rate versus epoch](analysis/training_validation_vs_epoch.png)

All five epoch20 runs finished (last one 2026-12-18). Last [snapshot](analysis/progress/SNAPSHOT.md) of the
run folders (`python analysis/plot_runs.py --src /scratch/e1448a25/omni2/train_test`, written to `analysis/progress/`).

[Validation MAE versus structures seen](analysis/training_validation_vs_frames.png),
[scaling](analysis/scaling.png) ([numbers](analysis/scaling_summary.csv)) and
[figure notes](analysis/PLOT_NOTES.md).

## Runs

Weak scaling: 32 structures per GPU in every run, so the global batch and the number of steps per epoch
change with the GPU count. All runs use the same Muon + OneCycleLR settings
([configs/](configs/README.md)); accuracy at a given epoch is therefore not directly comparable between
runs, time per epoch is. Runs longer than 23 h 20 min stop themselves and continue in a further 24 h job.

| Run | Slurm job(s) | Nodes x GPU | Global batch | Steps / epoch | Status |
|---|---|---|---:|---:|---|
| [epoch20_g1](experiments/epoch20_g1/) | 1405887 | 1 x 1 | 32 | 49,232 | COMPLETED 2026-12-18 (Slurm 17:35:35) |
| [epoch20_g2](experiments/epoch20_g2/) | 1405888 | 1 x 2 | 64 | 24,616 | COMPLETED 2026-12-17 (Slurm 10:03:09) |
| [epoch20_n1](experiments/epoch20_n1/) | 1405889 | 1 x 4 | 128 | 12,308 | COMPLETED 2026-12-17 (Slurm 04:19:14) |
| [epoch20_n2](experiments/epoch20_n2/) | 1405346 (test leg, 3.5 epochs), 1405890 | 2 x 4 | 256 | 6,154 | COMPLETED 2026-12-17 (Slurm 00:26:26 + 01:49:15) |
| [epoch20_n4](experiments/epoch20_n4/) | 1405891 | 4 x 4 | 512 | 3,077 | COMPLETED 2026-12-17 (Slurm 01:09:53) |
| [test1g_job1384676](experiments/test1g_job1384676/) | 1384676 | 1 x 1 | 32 | 63 (2,000 str.) | COMPLETED 2026-12-16, pipeline test (Adam) |

| Run | Time / epoch (median) | Structures/s | Speedup | Efficiency | Valid E MAE (eV/atom) | Valid F MAE (eV/Å) | Valid S MAE (kbar) |
|---|---:|---:|---:|---:|---:|---:|---:|
| epoch20_g1 | 52 min 54 s | 496 | 1 | 100 % | 0.008173 | 0.028817 | 2.276 |
| epoch20_g2 | 29 min 39 s | 886 | 1.78 | 89 % | 0.008079 | 0.028408 | 2.240 |
| epoch20_n1 | 12 min 56 s | 2,029 | 4.09 | 102 % | 0.007980 | 0.028044 | 2.213 |
| epoch20_n2 | 6 min 35 s | 3,988 | 8.04 | 100 % | 0.007910 | 0.027776 | 2.189 |
| epoch20_n4 | 3 min 28 s | 7,589 | 15.3 | 96 % | 0.007858 | 0.027595 | 2.172 |
| test1g_job1384676 | 5.2 s | 385 | - | - | 0.006296 | 0.023788 | 1.433 |

Valid MAE = last row of each learning curve (epoch 20). Speedup and efficiency against the median epoch of
epoch20_g1; g1 and g2 ran without --exclusive and shared their nodes.

Accuracy: in every run the best force and stress validation is the first record (epoch 0.5; e.g. epoch20_n4
0.007727 / 0.026890 / 2.143). With `max_lr` 0.001 for Muon the validation error rose during the high-lr phase and
did not come back by epoch 20. Over the last two epochs (lr 3.5e-5 to 1e-5) the validation MAE changed by less than
0.5 % (energy) and 0.1 % (force, stress): the flat end comes from the annealed learning rate. Runs with a larger
global batch (fewer, less noisy steps at the same `max_lr`) stay closer to their start. The validation error of the
pretrained l3i5 itself on this validation set (epoch 0) was not measured.

## Training settings (all epoch20 runs)

- Optimizer `muon` (sevenn/train/muon.py): Muon on the e3nn linear and radial weight matrices
  (985,600 parameters), auxiliary Adam on the rest (185,544). Scheduler `onecyclelr` over the 20 epochs, stepped every
  batch: `max_lr` [0.001 Muon, 0.0001 Adam], `pct_start` 0.01 (warm-up 0.2 epoch), cosine, `div_factor` 25,
  `final_div_factor` 4.
- Huber loss (δ 0.01), force weight 1, stress weight 0.01; validation and checkpoint every 0.5 epoch.
- LunaTP kernels (`use_lunatp: true`), DDP with one task per GPU; multi-node runs use NCCL over Slingshot
  (aws-ofi-nccl, `NCCL_PROTO=^LL128`).

## Layout

- [configs/](configs/): `g1`, `g2`, `n1`, `n2`, `n4` inputs and [how to run them](configs/README.md).
- [experiments/](experiments/): one folder per run with the inputs used, `lc*.csv` (one per leg), `log.sevenn`,
  `stdout.<job>.log`, `stderr.<job>.log`, `gpu.log`, `precompile.log`, `sacct.txt`, `goal.<job>.txt`, and only the final
  (`checkpoint_<epoch>.pth`) and best checkpoint.
- [analysis/plot_runs.py](analysis/plot_runs.py): redraws the figures and `scaling_summary.csv`.
- [tools/add_run.sh](tools/add_run.sh): copies a run folder from /scratch into `experiments/`.
- [tools/submit.sh](tools/submit.sh): `sbatch` with a recorded GOAL and PURPOSE (`goal.<jobid>.txt` in the run
  folder, copied into `experiments/`).
- [tools/watch_jobs.sh](tools/watch_jobs.sh): watches Slurm jobs from the debug node (one `squeue` per poll for all)
  and posts start and end to Slack with the job's GOAL, PURPOSE and the sacct table (webhook read from `~/.config/omni2/slack_webhook`, not in this repository).

## Adding a run

```bash
cd /home01/e1448a25/workdir/omni2/omni_train_test
tools/add_run.sh /scratch/e1448a25/omni2/train_test/n1 epoch20_n1
/appsdata/e1448a25/omni2/env/venv/bin/python analysis/plot_runs.py
# fill the rows above, then
git add -A && git commit -m "Add epoch20_n1 (job <id>)" && git push
```

Training data is not in this repository; `dataset.py` reads it in place under
`$DATA_ROOT/Dataset/chg_uncorr/lmdb` on HANGANG.
