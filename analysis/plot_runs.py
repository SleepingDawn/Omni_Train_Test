#!/usr/bin/env python3
"""Learning curves and GPU/node scaling of the SevenNet-l3i5 runs (style of alphalm4/7net_oc20pp_resample).

Run from the repository root:  python analysis/plot_runs.py
Progress of runs still going (reads the /scratch run folders, writes analysis/progress/):
                               python analysis/plot_runs.py --src /scratch/e1448a25/omni2/train_test
Reads experiments/<run>/{lc*.csv, log*.sevenn, input.yaml, gpu.log} for the runs in RUNS that exist
(each resumed leg writes new files: lc.csv, lc0.csv, lc1.csv ... and log.sevenn, log0.sevenn ...).
Writes under analysis/:
  training_validation_vs_epoch.png    valid energy / force / stress MAE and learning rate vs epoch
  training_validation_vs_frames.png   the same vs structures seen (M)
  scaling.png                         cumulative time, time per epoch, speedup and parallel efficiency vs GPUs
  scaling_summary.csv                 the numbers behind scaling.png plus GPU utilisation and data-loading time
"""
from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
from PIL import Image

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments"

# Okabe-Ito colours, white-filled markers; one entry per run folder in experiments/.
# main=False: plotted only when no main run exists (the 1 GPU pipeline test).
RUNS = {
    "epoch20_g1": {"label": "1 GPU", "nodes": 1, "color": "#6f6f6f", "marker": "o", "main": True},
    "epoch20_g2": {"label": "2 GPU", "nodes": 1, "color": "#E69F00", "marker": "^", "main": True},
    "epoch20_n1": {"label": "4 GPU (1 node)", "nodes": 1, "color": "#0072B2", "marker": "s", "main": True},
    "epoch20_n2": {"label": "8 GPU (2 nodes)", "nodes": 2, "color": "#009E73", "marker": "D", "main": True},
    "epoch20_n4": {"label": "16 GPU (4 nodes)", "nodes": 4, "color": "#D55E00", "marker": "v", "main": True},
    "test1g_job1384676": {"label": "1 GPU test (2,000 str.)", "nodes": 1, "color": "#6f6f6f", "marker": "o",
                          "main": False},
}

PANELS = [
    ("validset_Energy_MAE", "Valid energy", "Energy MAE (eV/atom)"),
    ("validset_Force_MAE", "Valid force", "Force MAE (eV/Å)"),
    ("validset_Stress_MAE", "Valid stress", "Stress MAE (kbar)"),
    ("lr", "Learning rate (Muon group)", "lr"),
]

HEAD = re.compile(r"Epoch (\d+)/(\d+)\s+Batch (\d+)/(\d+)")
ELAPSED = re.compile(r"Batch (\d+) elapsed: ([\d:.]+)")
DL = re.compile(r"data loading, per \(sec\): ([\d.]+)")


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
    """lc.csv column; the valid set is 'validset_*' (epoch50 runs) or '<name>_validset_*' (older runs)."""
    if key in row:
        return float(row[key])
    for k, v in row.items():
        if k.endswith("_" + key):
            return float(v)
    return float("nan")


def lc_files(folder: Path) -> list[Path]:
    """lc.csv first, then lc0.csv, lc1.csv ... (order of the legs)."""
    def order(p: Path) -> int:
        m = re.fullmatch(r"lc(\d*)\.csv", p.name)
        return -1 if not m.group(1) else int(m.group(1))
    return sorted((p for p in folder.glob("lc*.csv") if re.fullmatch(r"lc\d*\.csv", p.name)), key=order)


def read_run(folder: Path) -> dict:
    log = "\n".join(p.read_text(errors="replace") for p in sorted(folder.glob("log*.sevenn")))
    m = re.search(r"total world size is (\d+)", log)
    gpus = int(m.group(1)) if m else 1
    per_gpu = yaml.safe_load((folder / "input.yaml").read_text())["data"]["batch_size"]
    gbatch = per_gpu * gpus

    # timing: "Batch N elapsed" belongs to the last "Epoch e/E  Batch N/T" header before it
    seg, dl = {}, []
    epoch = n_epoch = steps = None
    for line in log.splitlines():
        h = HEAD.search(line)
        if h:
            epoch, n_epoch, steps = int(h.group(1)), int(h.group(2)), int(h.group(4))
            continue
        e = ELAPSED.search(line)
        if e and epoch is not None:
            seg[(epoch, int(e.group(1)))] = hms(e.group(2))  # a resumed leg repeats a record: keep the last
            continue
        d = DL.search(line)
        if d:
            dl.append(float(d.group(1)))

    rows = {}
    for path in lc_files(folder):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                rows[(int(row["epoch"]), int(row["batch"]))] = row
    if not rows:
        raise RuntimeError(f"No lc rows in {folder}")
    steps = steps or max(b for _, b in rows)
    n_epoch = n_epoch or max(e for e, _ in rows)
    lc = []
    for (ep, b), row in sorted(rows.items()):
        item = {"epoch": ep - 1 + b / steps, "frames_seen": ((ep - 1) * steps + b) * gbatch}
        for key, _, _ in PANELS:
            item[key] = column(row, key)
        lc.append(item)

    keys = sorted(seg)
    cum, t = [(0.0, 0.0)], 0.0
    for ep, b in keys:
        t += seg[(ep, b)]
        cum.append((ep - 1 + b / steps, t))
    # an epoch is complete when its last record (batch == steps) is there
    per_epoch = {}
    for ep, b in keys:
        per_epoch.setdefault(ep, []).append(seg[(ep, b)])
    epoch_times = [sum(v) for ep, v in sorted(per_epoch.items()) if (ep, steps) in seg]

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
        "gpus": gpus, "gbatch": gbatch, "steps": steps, "n_epoch": n_epoch, "lc": lc, "cum": cum,
        "epochs_done": len(epoch_times),
        "epoch_s": statistics.median(epoch_times) if epoch_times else float("nan"),
        "total_s": t,
        "finished": bool(keys) and keys[-1] == (n_epoch, steps),
        "dl_per_batch_s": sum(dl) / len(dl) if dl else float("nan"),
        "gpu_util": sum(util) / len(util) if util else float("nan"),
        "gpu_mem_max_mib": max(mem) if mem else float("nan"),
    }


def read_runs(src: Path = EXP) -> dict[str, dict]:
    """Runs of RUNS under src: experiments/<name>, or a live run folder <src>/<g1|g2|n1|n2|n4>."""
    data = {}
    for name in RUNS:
        for folder in (src / name, src / name.split("_", 1)[-1]):
            if lc_files(folder) and list(folder.glob("log*.sevenn")) and (folder / "input.yaml").exists():
                data[name] = read_run(folder)
                print(f"{name}: {folder}")
                break
    if any(RUNS[n]["main"] for n in data):
        data = {n: r for n, r in data.items() if RUNS[n]["main"]}
    if not data:
        raise SystemExit(f"no run of RUNS found in {src}")
    return data


def style_axis(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, ls=":", lw=0.5, alpha=0.45)


def plot_kw(spec: dict, n_points: int = 0) -> dict:
    kw = {"color": spec["color"], "marker": spec["marker"], "markerfacecolor": "white", "markeredgewidth": 0.9}
    if n_points > 30:  # 100 points per run: mark every 10th
        kw["markevery"] = max(1, n_points // 10)
    return kw


def legend(fig, names) -> None:
    handles = [Line2D([0], [0], lw=1.2, label=RUNS[n]["label"], **plot_kw(RUNS[n])) for n in names]
    fig.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(handles), 3), fontsize=8)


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
            ax.plot(xs, ys, **plot_kw(RUNS[name], len(xs)))
        if metric == "lr":
            ax.set_yscale("log")
        style_axis(ax, title, ylabel)
    legend(fig, runs)
    two_rows = len(runs) > 3
    fig.supxlabel(xlabel, fontsize=8, y=0.135 if two_rows else 0.08)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.25 if two_rows else 0.20, top=0.91, wspace=0.36, hspace=0.46)
    save(fig, out_png)


def make_scaling_fig(runs: dict, out_png: Path) -> list[dict]:
    timed = {n: r for n, r in runs.items() if r["epochs_done"] > 0}
    base_name = min(timed, key=lambda n: timed[n]["gpus"]) if timed else None
    rows = []
    for name, r in runs.items():
        row = {"run": name, "nodes": RUNS[name]["nodes"], "gpus": r["gpus"], "global_batch": r["gbatch"],
               "steps_per_epoch": r["steps"], "epochs_done": r["epochs_done"], "finished": r["finished"],
               "epoch_time_median_s": round(r["epoch_s"], 1), "total_time_s": round(r["total_s"], 1),
               "structures_per_s": "", "speedup": "", "efficiency": "",
               "gpu_util_mean_pct": round(r["gpu_util"], 1), "gpu_mem_max_mib": r["gpu_mem_max_mib"],
               "data_loading_per_batch_s": round(r["dl_per_batch_s"], 4)}
        if name in timed:
            row["structures_per_s"] = round(r["steps"] * r["gbatch"] / r["epoch_s"], 1)
            b = timed[base_name]
            sp = b["epoch_s"] / r["epoch_s"]
            row["speedup"] = round(sp, 3)
            row["efficiency"] = round(sp / (r["gpus"] / b["gpus"]), 3)
        rows.append(row)

    fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.25))
    ax = axes[0, 0]
    for name, r in runs.items():
        ax.plot([c[0] for c in r["cum"]], [c[1] / 3600 for c in r["cum"]], **plot_kw(RUNS[name], len(r["cum"])))
    style_axis(ax, "Cumulative time", "Time (h)")
    ax.set_xlabel("Epoch", fontsize=8)

    names = sorted(timed, key=lambda n: timed[n]["gpus"])
    g = [timed[n]["gpus"] for n in names]
    if names:
        b = timed[base_name]
        axes[0, 1].plot(g, [b["epoch_s"] / 60 * b["gpus"] / x for x in g], color="#bbbbbb", ls="--", lw=0.9)
        axes[1, 0].plot(g, [x / b["gpus"] for x in g], color="#bbbbbb", ls="--", lw=0.9)
        axes[1, 1].axhline(100, color="#bbbbbb", ls="--", lw=0.9)
        for n in names:
            r, row = timed[n], next(x for x in rows if x["run"] == n)
            axes[0, 1].plot([r["gpus"]], [r["epoch_s"] / 60], ls="", **plot_kw(RUNS[n]))
            axes[1, 0].plot([r["gpus"]], [row["speedup"]], ls="", **plot_kw(RUNS[n]))
            axes[1, 1].plot([r["gpus"]], [100 * row["efficiency"]], ls="", **plot_kw(RUNS[n]))
    base_label = f"{timed[base_name]['gpus']} GPU" if base_name else "-"
    for ax, title, ylabel in ((axes[0, 1], "Time per epoch (median)", "Time (min)"),
                              (axes[1, 0], f"Speedup vs {base_label}", "Speedup (x)"),
                              (axes[1, 1], "Parallel efficiency", "Efficiency (%)")):
        style_axis(ax, title, ylabel)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.set_xlim(0.75, 21)
        ax.set_xlabel("GPUs", fontsize=8)
    axes[0, 1].set_yscale("log")
    axes[1, 0].set_yscale("log", base=2)
    for ax, ticks in ((axes[0, 1], [1, 2, 3, 5, 10, 20, 30, 50, 100, 200]), (axes[1, 0], [1, 2, 4, 8, 16])):
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[1, 1].set_ylim(0, 110)
    legend(fig, runs)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.22 if len(runs) > 3 else 0.20, top=0.91, wspace=0.40, hspace=0.62)
    save(fig, out_png)
    return rows


def main() -> None:
    import argparse
    from datetime import datetime
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=EXP,
                    help="where the runs are: experiments/ (default) or the live run folder on /scratch, "
                         "e.g. /scratch/e1448a25/omni2/train_test (runs in progress are plotted up to now)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default analysis/, or analysis/progress/ when --src is not experiments/)")
    args = ap.parse_args()
    out = args.out or (HERE if args.src.resolve() == EXP.resolve() else HERE / "progress")
    out.mkdir(parents=True, exist_ok=True)
    configure_plot_style()
    runs = read_runs(args.src)
    make_lc_fig(runs, "epoch", "Epoch", out / "training_validation_vs_epoch.png")
    make_lc_fig(runs, "frames_seen", "Structures seen (M)", out / "training_validation_vs_frames.png", xscale=1.0e6)
    rows = make_scaling_fig(runs, out / "scaling.png")
    if out != HERE:
        lines = [f"Snapshot {datetime.now():%Y-%m-%d %H:%M} from {args.src}", "",
                 "![learning curves](training_validation_vs_epoch.png)", "", "![scaling](scaling.png)", "",
                 "[numbers](scaling_summary.csv), [vs structures seen](training_validation_vs_frames.png)", ""]
        lines += [f"- {r['run']}: {r['epochs_done']} complete epochs, finished={r['finished']}" for r in rows]
        (out / "SNAPSHOT.md").write_text("\n".join(lines) + "\n")
    with (out / "scaling_summary.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
