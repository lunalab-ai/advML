from statistics import median

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import torch

from advml_w13 import mode_counts
from advml_w14a import sample

CONDITIONS = (
    ("DDPM", 160, 1.0),
    ("DDIM", 40, 0.0),
    ("DDIM", 10, 0.0),
    ("Stochastic", 10, 1.0),
)


def starting_noise(n, seed):
    return torch.randn((n, 2), generator=torch.Generator().manual_seed(seed))


def compare(model, schedule, heldout, centers, seeds=(101, 102, 103, 104, 105)):
    if not seeds:
        raise ValueError("Supply at least one initial seed.")
    initial_batches = [starting_noise(len(heldout), seed) for seed in seeds]
    sample(model, initial_batches[0][:128], schedule, 10, 0.0, 1)
    rows, showcase = [], {}
    for label, steps, eta in CONDITIONS:
        runs = [
            sample(model, initial, schedule, steps, eta, 1000 + seed)
            for initial, seed in zip(initial_batches, seeds)
        ]
        hits = [mode_counts(run.points, centers) for run in runs]
        shares = [
            [round(100 * count / len(heldout), 3) for count in hit]
            for hit in hits
        ]
        rows.append({
            "sampler": label,
            "steps": steps,
            "eta": eta,
            "calls": runs[0].model_calls,
            "cpu_ms": round(1000 * median(run.seconds for run in runs), 2),
            "left_pct": round(median(x[0] for x in shares), 2),
            "right_pct": round(median(x[1] for x in shares), 2),
            "outside_pct": round(median(x[2] for x in shares), 2),
            "outside_range_pct": [min(x[2] for x in shares), max(x[2] for x in shares)],
            "per_seed_counts": hits,
        })
        showcase[(label, steps, eta)] = runs[0]
    return rows, showcase


def _scatter(ax, points, centers, title):
    ax.scatter(*points.numpy().T, s=7, alpha=0.55, c="#166d67", linewidths=0)
    for center in centers:
        ax.add_patch(Circle(tuple(center.tolist()), 0.70, fill=False, linestyle="--",
                            linewidth=1, color="#c25b38"))
    ax.set(xlim=(-3.4, 3.4), ylim=(-3.4, 3.4), title=title, aspect="equal")
    ax.set_xticks([-3, 0, 3])
    ax.set_yticks([-3, 0, 3])
    ax.grid(alpha=0.17)


def comparison_figure(heldout, centers, runs):
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.1), layout="constrained")
    _scatter(axes[0], heldout, centers, "Held-out data")
    for ax, ((label, steps, eta), run) in zip(axes[1:], runs.items()):
        _scatter(ax, run.points, centers, f"{label} · {steps} · eta={eta:g}")
    return fig


def exploration_figure(run, centers):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), layout="constrained")
    _scatter(axes[0], run.points, centers, "Final samples")
    ax = axes[1]
    for trajectory in run.path.numpy().transpose(1, 0, 2):
        ax.plot(trajectory[:, 0], trajectory[:, 1], marker=".", alpha=0.68, linewidth=1.4)
    ax.set(xlim=(-3.4, 3.4), ylim=(-3.4, 3.4), aspect="equal", title="Eight reverse paths")
    ax.grid(alpha=0.2)
    return fig
