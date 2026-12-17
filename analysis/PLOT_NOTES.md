# Figure notes

Companion notes for the figures written by [`plot_runs.py`](plot_runs.py). The layout follows
`alphalm4/7net_oc20pp_resample` (2 x 2 panels, 5.0 x 4.25 in, 8 pt, 300 dpi, white-filled markers,
legend below). Colours: 1 GPU gray, 2 GPU orange, 4 GPU blue, 8 GPU green, 16 GPU vermilion (Okabe-Ito).
Until an `epoch50_*` run exists the figures show the 1 GPU pipeline test.

## Learning curves

![validation error vs epoch](training_validation_vs_epoch.png)

![validation error vs structures seen](training_validation_vs_frames.png)

Panels: validation energy MAE (eV/atom), force MAE (eV/Å), stress MAE (kbar) from `lc.csv`, and the
learning rate of the Muon parameter group (log scale; recorded at the validation points, every 0.5 epoch).
All `lc*.csv` legs of a run are joined. Epoch = `epoch - 1 + batch / steps per epoch`; structures seen =
`steps done x global batch`. With about 100 points per run, every 10th point carries a marker. Runs with more GPUs take fewer, larger steps per epoch with the
same `max_lr`, so their curves differ for optimisation reasons as well as noise.

## Scaling

![scaling](scaling.png)

- Cumulative time: running sum of `Batch N elapsed` in `log.sevenn`. Each segment is the training since the
  previous record plus that record's validation and checkpoint writing (processing_by_batch.py). Start-up,
  dataset opening and the LunaTP kernel build (`precompile.log`) are not included; the Slurm elapsed time
  is in each run's `sacct.txt`.
- Time per epoch: median over the complete epochs of a run (robust to the restart of a leg and to slow
  outliers), with the ideal line `T(base) x GPUs(base) / GPUs`.
- Speedup = `T(base) / T`, parallel efficiency = speedup / (GPUs / GPUs(base)); base = the run with the
  fewest GPUs that has a complete epoch (normally 1 GPU). Runs still in progress are included from their
  first complete epoch.

`scaling_summary.csv` also lists the mean GPU utilisation and peak memory from `gpu.log` (first node only,
30 s samples) and the mean data-loading wait per batch from `log.sevenn`. Those are the first numbers to
read for acceleration: low GPU utilisation with a large data-loading wait points at the loader
(`num_workers`, lmdb reads), low utilisation without it at small per-GPU batches or communication.

## Regeneration

`python analysis/plot_runs.py` from the repository root (Matplotlib, PyYAML, Pillow). It uses Arial if
installed and DejaVu Sans otherwise, and prints the saved pixel size and dpi of each PNG.
