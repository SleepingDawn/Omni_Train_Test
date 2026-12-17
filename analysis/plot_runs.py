#!/usr/bin/env python3
"""Learning curves and GPU/node scaling of the SevenNet-l3i5 1-epoch runs (style of alphalm4/7net_oc20pp_resample).

Run from the repository root:  python analysis/plot_runs.py
Reads experiments/<run>/{lc.csv, log.sevenn, input.yaml, gpu.log} for the runs in RUNS that exist.
Writes under analysis/:
  training_validation_vs_fraction.png  valid energy / force / stress MAE and learning rate vs training fraction
  training_validation_vs_frames.png    the same vs structures seen (M)
  scaling.png                          cumulative time, epoch time, speedup and parallel efficiency vs GPUs
  scaling_summary.csv                  the numbers behind scaling.png plus GPU utilisation and data-loading time
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from PIL import Image

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments"

# Okabe-Ito colours, white-filled markers; one entry per run folder in experiments/.
# main=False: plotted only when no main run exists (the 1 GPU pipeline test).
RUNS = {
    "epoch1_g1": {"label": "1 GPU", "nodes": 1, "color": "#6f6f6f", "marker": "o", "main": True},
    "epoch1_g2": {"label": "2 GPU", "nodes": 1, "color": "#E69F00", "marker": "^", "main": True},
    "epoch1_n1": {"label": "4 GPU (1 node)", "nodes": 1, "color": "#0072B2", "marker": "s", "main": True},
    "epoch1_n2": {"label": "8 GPU (2 nodes)", "nodes": 2, "color": "#009E73", "marker": "D", "main": True},
    "epoch1_n4": {"label": "16 GPU (4 nodes)", "nodes": 4, "color": "#D55E00", "marker": "v", "main": True},
    "test1g_job1384676": {"label": "1 GPU test (2,000 str.)", "nodes": 1, "color": "#6f6f6f", "marker": "o",
                          "main": False},
}

PANELS = [
    ("validset_Energy_MAE", "Valid energy", "Energy MAE (eV/atom)"),
    ("validset_Force_MAE", "Valid force", "Force MAE (eV/Å)"),
    ("validset_Stress_MAE", "Valid stress", "Stress MAE (kbar)"),
    ("lr", "Learning rate (Muon group)", "lr"),
]


def configure_plot_style() -> None:
    family = "DejaVu Sans"
    try:
        fm.findfont(fm.FontProperties(family="Arial"), fallback_to_default=False)
    except ValueError:
        pass
    else:
        family = "Arial"
    plt.rcParams.update({
        "font.family": family,
        "font.size": 8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
    })


def hms(text: str) -> float:
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def column(row: dict, key: str) -> float:
    """lc.csv column; the valid set is 'validset_*' (epoch1 runs) or '<name>_validset_*' (older runs)."""
    if key in row:
        return float(row[key])
    for k, v in row.items():
        if k.endswith("_" + key):
            return float(v)
    return float("nan")


def read_run(folder: Path) -> dict:
    log = (folder / "log.sevenn").read_text(errors="replace")
    m = re.search(r"total world size is (\d+)", log)
    gpus = int(m.group(1)) if m else 1
    per_gpu = yaml.safe_load((folder / "input.yaml").read_text())["data"]["batch_size"]
    gbatch = per_gpu * gpus

    with (folder / "lc.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No rows in {folder / 'lc.csv'}")
    m = re.findall(r"Batch \d+/(\d+)", log)
    total_steps = int(m[-1]) if m else max(int(r["batch"]) for r in rows)
    lc = []
    for row in rows:
        batch = float(row["batch"])
        item = {"fraction": batch / total_steps, "frames_seen": batch * gbatch}
        for key, _, _ in PANELS:
            item[key] = column(row, key)
        lc.append(item)
    lc.sort(key=lambda r: r["fraction"])

    # "Batch N elapsed": training since the previous record + validation + checkpoint (processing_by_batch.py)
    seg = {}
    for b, t in re.findall(r"Batch (\d+) elapsed: ([\d:.]+)", log):
        seg[int(b)] = hms(t)  # a resumed leg repeats batches: keep the last
    seg = sorted(seg.items())
    cum, t = [(0.0, 0.0)], 0.0
    for b, s in seg:
        t += s
        cum.append((b / total_steps, t))
    dl = [float(x) for x in re.findall(r"data loading, per \(sec\): ([\d.]+)", log)]

    util, mem = [], []
    gpu_log = folder / "gpu.log"
    if gpu_log.exists():
        for line in gpu_log.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                try:
                    util.append(float(parts[2].split()[0]))
                    mem.append(float(parts[3].split()[0]))
                except ValueError:
                    pass
    return {
        "gpus": gpus, "gbatch": gbatch, "steps": total_steps, "lc": lc, "cum": cum,
        "epoch_s": t if seg else float("nan"),
        "dl_per_batch_s": sum(dl) / len(dl) if dl else float("nan"),
        "gpu_util": sum(util) / len(util) if util else float("nan"),
        "gpu_mem_max_mib": max(mem) if mem else float("nan"),
        "complete": bool(seg) and seg[-1][0] == total_steps,
    }


def read_runs() -> dict[str, dict]:
    data = {}
    for name, spec in RUNS.items():
        folder = EXP / name
        if (folder / "lc.csv").exists() and (folder / "log.sevenn").exists():
            data[name] = read_run(folder)
            print(f"{name}: {folder}")
    if any(RUNS[n]["main"] for n in data):
        data = {n: r for n, r in data.items() if RUNS[n]["main"]}
    if not data:
        raise SystemExit("no run of RUNS found in experiments/")
    return data


def style_axis(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, ls=":", lw=0.5, alpha=0.45)


def plot_kw(spec: dict) -> dict:
    return {"color": spec["color"], "marker": spec["marker"], "markerfacecolor": "white", "markeredgewidth": 0.9}


def legend(fig, names) -> None:
    handles = [Line2D([0], [0], lw=1.2, label=RUNS[n]["label"], **plot_kw(RUNS[n])) for n in names]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=min(len(handles), 3), fontsize=8)


def save(fig, out_png: Path) -> None:
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    im = Image.open(out_png)
    print(out_png, im.size, im.info.get("dpi"))


def make_lc_fig(runs: dict, xkey: str, xlabel: str, out_png: Path, xscale: float = 1.0) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.25))
    for ax, (metric, title, ylabel) in zip(axes.ravel(), PANELS):
        for name, run in runs.items():
            xs = [r[xkey] / xscale for r in run["lc"]]
            ys = [r[metric] for r in run["lc"]]
            ax.plot(xs, ys, **plot_kw(RUNS[name]))
        if metric == "lr":
            ax.set_yscale("log")
        style_axis(ax, title, ylabel)
    legend(fig, runs)
    fig.supxlabel(xlabel, fontsize=8, y=0.08)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.20, top=0.91, wspace=0.36, hspace=0.46)
    save(fig, out_png)


def make_scaling_fig(runs: dict, out_png: Path) -> list[dict]:
    done = {n: r for n, r in runs.items() if r["complete"]}
    base_name = min(done, key=lambda n: done[n]["gpus"]) if done else None
    rows = []
    for name, r in runs.items():
        row = {"run": name, "nodes": RUNS[name]["nodes"], "gpus": r["gpus"], "global_batch": r["gbatch"],
               "steps": r["steps"], "complete": r["complete"], "epoch_time_s": round(r["epoch_s"], 1),
               "structures_per_s": "", "speedup": "", "efficiency": "",
               "gpu_util_mean_pct": round(r["gpu_util"], 1), "gpu_mem_max_mib": r["gpu_mem_max_mib"],
               "data_loading_per_batch_s": round(r["dl_per_batch_s"], 4)}
        if r["complete"]:
            row["structures_per_s"] = round(r["steps"] * r["gbatch"] / r["epoch_s"], 1)
            if base_name:
                b = done[base_name]
                sp = b["epoch_s"] / r["epoch_s"]
                row["speedup"] = round(sp, 3)
                row["efficiency"] = round(sp / (r["gpus"] / b["gpus"]), 3)
        rows.append(row)

    fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.25))
    ax = axes[0, 0]
    for name, r in runs.items():
        ax.plot([c[0] for c in r["cum"]], [c[1] / 3600 for c in r["cum"]], **plot_kw(RUNS[name]))
    style_axis(ax, "Cumulative time", "Time (h)")
    ax.set_xlabel("Training fraction", fontsize=8)

    names = sorted(done, key=lambda n: done[n]["gpus"])
    g = [done[n]["gpus"] for n in names]
    if names:
        b = done[base_name]
        ideal_t = [b["epoch_s"] / 3600 * b["gpus"] / x for x in g]
        axes[0, 1].plot(g, ideal_t, color="#bbbbbb", ls="--", lw=0.9, label="ideal")
        axes[1, 0].plot(g, [x / b["gpus"] for x in g], color="#bbbbbb", ls="--", lw=0.9)
        axes[1, 1].axhline(100, color="#bbbbbb", ls="--", lw=0.9)
        for n in names:
            r, row = done[n], next(x for x in rows if x["run"] == n)
            axes[0, 1].plot([r["gpus"]], [r["epoch_s"] / 3600], ls="", **plot_kw(RUNS[n]))
            axes[1, 0].plot([r["gpus"]], [row["speedup"]], ls="", **plot_kw(RUNS[n]))
            axes[1, 1].plot([r["gpus"]], [100 * row["efficiency"]], ls="", **plot_kw(RUNS[n]))
    for ax, title, ylabel in ((axes[0, 1], "Epoch time", "Time (h)"),
                              (axes[1, 0], f"Speedup vs {done[base_name]['gpus'] if base_name else '-'} GPU", "Speedup (x)"),
                              (axes[1, 1], "Parallel efficiency", "Efficiency (%)")):
        style_axis(ax, title, ylabel)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.set_xlim(0.75, 21)
        ax.set_xlabel("GPUs", fontsize=8)
    axes[0, 1].set_yscale("log")
    axes[1, 0].set_yscale("log", base=2)
    axes[1, 1].set_ylim(0, 110)
    legend(fig, runs)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.20, top=0.91, wspace=0.40, hspace=0.62)
    save(fig, out_png)
    return rows


def main() -> None:
    configure_plot_style()
    runs = read_runs()
    make_lc_fig(runs, "fraction", "Training fraction", HERE / "training_validation_vs_fraction.png")
    make_lc_fig(runs, "frames_seen", "Structures seen (M)", HERE / "training_validation_vs_frames.png", xscale=1.0e6)
    rows = make_scaling_fig(runs, HERE / "scaling.png")
    with (HERE / "scaling_summary.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
