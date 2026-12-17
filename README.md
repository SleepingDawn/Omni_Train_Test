# omni_train_test: SevenNet-l3i5 fine-tune on MPtrj (KISTI HANGANG, GH200)

Scaling and fine-tune tests for the omni2 project: the pretrained SevenNet-l3i5
(`sevenn/pretrained_potentials/SevenNet_l3i5/checkpoint_l3i5.pth`, SevenNet 0.13.0 from the
`train-v2` branch of SevenNet_dev) is fine-tuned on MPtrj (CHGNet uncorrected,
`chg_uncorr/lmdb`, 1,580,394 structures) with LunaTP kernels, on 1 GPU, 1 node (4 GPU),
2 nodes and 4 nodes.

![Validation and train MAE versus structures seen](analysis/learning_curves.png)

[Training time and throughput](analysis/timing.png)

## Recorded runs

| Run | Slurm job | Nodes x GPU | Global batch | Train / valid structures | Batches | Status |
|---|---|---|---:|---|---:|---|
| [test1g_job1384676](experiments/test1g_job1384676/) | 1384676 | 1 x 1 | 32 | 2,000 / 256 (first 2,256 rows) | 63 | COMPLETED, 2026-12-16 |

Last row of each learning curve (validation set of that run):

| Run | Energy MAE (eV/atom) | Force MAE (eV/Å) | Stress MAE (kbar) | Training time |
|---|---:|---:|---:|---|
| test1g_job1384676 | 0.006296 | 0.023788 | 1.433 | 5.2 s for 63 batches incl. 2 validations (17.4 s sevenn wall) |

The 1 GPU test only checks that the pipeline runs (data, LunaTP, DDP launcher, checkpoints).
It has two learning-curve points and is not a measure of accuracy or speed.

## Layout

- [configs/](configs/): inputs for the multi-GPU runs `n1` (1 x 4), `n2` (2 x 4), `n4` (4 x 4),
  with [how to run them](configs/README.md). Split: last 5,000 rows valid, the rest train
  (fixed, not the official MPtrj split).
- [experiments/](experiments/): one folder per run with the inputs actually used, `lc.csv`,
  `log.sevenn`, `stdout.<job>.log`, `stderr.<job>.log`, `gpu.log`, `precompile.log`, and only the
  final (`checkpoint_<epoch>.pth`) and best checkpoint.
- [analysis/plot_runs.py](analysis/plot_runs.py): redraws both figures from every
  `experiments/*/lc.csv` and `log.sevenn`.
- [tools/add_run.sh](tools/add_run.sh): copies a run folder from /scratch into `experiments/`.

## Adding a run

```bash
cd /home01/e1448a25/workdir/omni2/omni_train_test
tools/add_run.sh /scratch/e1448a25/omni2/train_test/n1 n1_job<id>
/appsdata/e1448a25/omni2/env/venv/bin/python analysis/plot_runs.py
# add a row to the tables above, then
git add -A && git commit -m "Add n1_job<id>" && git push
```

Training time in `timing.png` is the sum of `Batch N elapsed` in `log.sevenn`: each segment covers
training since the previous record plus that record's validation and checkpoint writing. Start-up and
the LunaTP kernel build (`precompile.log`, 367 s on first use) are not included. Throughput = structures per second over all GPUs.

Training data is not in this repository; `dataset.py` reads it in place under
`$DATA_ROOT/Dataset/chg_uncorr/lmdb` on HANGANG.
