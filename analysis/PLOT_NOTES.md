# Figure notes

Companion notes for the figures written by [`plot_runs.py`](plot_runs.py). The layout follows
`alphalm4/7net_oc20pp_resample` (2 x 2 panels, 5.0 x 4.25 in, 8 pt, 300 dpi, white-filled markers,
legend below). Colours: 1 GPU gray, 2 GPU orange, 4 GPU blue, 8 GPU green, 16 GPU vermilion (Okabe-Ito).
Until an `epoch1_*` run exists the figures show the 1 GPU pipeline test.

## Learning curves

![validation error vs training fraction](training_validation_vs_fraction.png)

![validation error vs structures seen](training_validation_vs_frames.png)

Panels: validation energy MAE (eV/atom), force MAE (eV/Å), stress MAE (kbar) from `lc.csv`, and the
learning rate of the Muon parameter group (log scale; recorded only at validation points, so the 1 %
warm-up of OneCycleLR falls between the first two points). Training fraction = `batch / steps per epoch`;
structures seen = `batch x global batch`. Runs with more GPUs take fewer, larger steps per epoch with the
same `max_lr`, so their curves differ for optimisation reasons as well as noise.

## Scaling

![scaling](scaling.png)

- Cumulative time: running sum of `Batch N elapsed` in `log.sevenn`. Each segment is the training since the
  previous record plus that record's validation and checkpoint writing (processing_by_batch.py). Start-up,
  dataset opening and the LunaTP kernel build (`precompile.log`) are not included; the Slurm elapsed time
  is in each run's `sacct.txt`.
- Epoch time: the sum over the whole epoch (complete runs only), with the ideal line `T(base) x GPUs(base) / GPUs`.
- Speedup = `T(base) / T`, parallel efficiency = speedup / (GPUs / GPUs(base)); base = the completed run
  with the fewest GPUs (normally 1 GPU).

`scaling_summary.csv` also lists the mean GPU utilisation and peak memory from `gpu.log` (first node only,
30 s samples) and the mean data-loading wait per batch from `log.sevenn`. Those are the first numbers to
read for acceleration: low GPU utilisation with a large data-loading wait points at the loader
(`num_workers`, lmdb reads), low utilisation without it at small per-GPU batches or communication.

## Regeneration

`python analysis/plot_runs.py` from the repository root (Matplotlib, PyYAML, Pillow). It uses Arial if
installed and DejaVu Sans otherwise, and prints the saved pixel size and dpi of each PNG.
