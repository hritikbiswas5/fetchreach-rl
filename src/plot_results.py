from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Okabe–Ito colorblind-safe palette & consistent styles across every figure
STYLES = {
    "SAC+HER (baseline)": dict(color="#0072B2", marker="o", linestyle="-", zorder=3),
    "SAC+HER (DR, σ=0.02)": dict(color="#D55E00", marker="s", linestyle="--", zorder=4),
    "Jacobian (DLS)": dict(color="#009E73", marker="^", linestyle=":", zorder=2),
}


def apply_paper_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#CCCCCC",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.color": "#E0E0E0",
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    fig.savefig(out_dir / f"{name}.pdf")  # Vector format for LaTeX / README links
    plt.close(fig)


def load_eval_curves(model_dir: Path, seeds: list[int]):
    timesteps = None
    successes, rewards = [], []
    for seed in seeds:
        npz_path = model_dir / f"seed_{seed}" / "evaluations.npz"
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        if timesteps is None:
            timesteps = data["timesteps"]
        successes.append(data["successes"].mean(axis=1))
        rewards.append(data["results"].mean(axis=1))
    s_arr, r_arr = np.asarray(successes), np.asarray(rewards)
    return (
        timesteps,
        (s_arr.mean(axis=0), s_arr.std(axis=0)),
        (r_arr.mean(axis=0), r_arr.std(axis=0)),
    )


def _controller_summary(condition: dict, controller_key: str) -> dict:
    controller = condition[controller_key]
    return controller["summary"] if "summary" in controller else controller


def extract_series(sweep: dict, factor: str, controller_key: str, metric: str):
    rows = [c for c in sweep["conditions"] if c["factor"] == factor]
    rows.sort(key=lambda r: r["magnitude"])
    mags = np.array([r["magnitude"] for r in rows], dtype=float)
    summaries = [_controller_summary(r, controller_key) for r in rows]
    means = np.array([s[metric]["mean"] for s in summaries], dtype=float)
    stds = np.array([s[metric]["std"] for s in summaries], dtype=float)
    ci95 = np.array([s[metric].get("ci95", stds[i]) for i, s in enumerate(summaries)], dtype=float)
    return mags, means, stds, ci95


def plot_learning_curves(out_dir: Path, seeds: list[int]) -> None:
    fig, (ax_s, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    for label, path in [
        ("SAC+HER (baseline)", Path("outputs/sac_her_baseline")),
        ("SAC+HER (DR, σ=0.02)", Path("outputs/sac_her_dr")),
    ]:
        ts, (s_mean, s_std), (r_mean, r_std) = load_eval_curves(path, seeds)
        if ts is None:
            continue
        st = STYLES[label]
        ts_k = ts / 1000.0  # Cleaner x-axis in thousands of steps

        ax_s.plot(ts_k, s_mean, label=label, **st)
        ax_s.fill_between(ts_k, np.clip(s_mean - s_std, 0, 1), np.clip(s_mean + s_std, 0, 1),
                          color=st["color"], alpha=0.18, linewidth=0)

        ax_r.plot(ts_k, r_mean, label=label, **st)
        ax_r.fill_between(ts_k, r_mean - r_std, r_mean + r_std,
                          color=st["color"], alpha=0.18, linewidth=0)

    ax_s.set_title("(a) Evaluation Success Rate")
    ax_s.set_xlabel("Environment Steps (×10³)")
    ax_s.set_ylabel("Success Rate")
    ax_s.set_ylim(-0.04, 1.06)
    ax_s.axhline(1.0, color="#999999", linestyle=":", linewidth=0.9, zorder=1)
    ax_s.grid(True)

    ax_r.set_title("(b) Mean Episode Return")
    ax_r.set_xlabel("Environment Steps (×10³)")
    ax_r.set_ylabel("Sparse Return (max = 0)")
    ax_r.grid(True)

    handles, labels = ax_s.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    fig.suptitle(f"FetchReach-v4 Training Dynamics ({len(seeds)} seeds, mean ± 1 std)", y=1.14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_learning_curves")


def plot_noise_focus(out_dir: Path, base: dict, dr: dict) -> None:
    """Hero 1x3 figure spotlighting target noise where controllers actually diverge."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    metrics = [
        ("success_rate", "Success Rate", "(a) Success Rate", (-0.04, 1.06)),
        ("time_to_reach", "Steps to Reach", "(b) Time to Reach", None),
        ("smoothness", "Mean Action Δ (lower = smoother)", "(c) Control Smoothness", None),
    ]

    for ax, (m_key, y_label, title, ylim) in zip(axes, metrics):
        for label, sweep, c_key in [
            ("SAC+HER (baseline)", base, "sac_her"),
            ("SAC+HER (DR, σ=0.02)", dr, "sac_her"),
            ("Jacobian (DLS)", base, "jacobian"),
        ]:
            mags, mean, _, ci95 = extract_series(sweep, "target_noise", c_key, m_key)
            st = STYLES[label]
            ax.plot(mags, mean, label=label, **st)
            ax.fill_between(mags, mean - ci95, mean + ci95, color=st["color"], alpha=0.16, linewidth=0)

        # Highlight DR training noise level
        ax.axvline(0.02, color="#D55E00", linestyle="--", linewidth=0.9, alpha=0.45, zorder=1)
        ax.set_title(title)
        ax.set_xlabel("Target Noise Std (m)")
        ax.set_ylabel(y_label)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3)
    fig.suptitle("Robustness Under Target Goal Noise (5 seeds × 100 episodes, mean ± 95% CI)", y=1.16, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_target_noise_robustness")


def plot_full_matrix(out_dir: Path, base: dict, dr: dict) -> None:
    """Comprehensive 3x3 grid: rows = metrics, cols = domain randomization factors."""
    factors = [
        ("friction", "Friction Scale (×)"),
        ("mass", "Mass Scale (×)"),
        ("target_noise", "Target Noise Std (m)"),
    ]
    metrics = [
        ("success_rate", "Success Rate", (-0.04, 1.06)),
        ("time_to_reach", "Time to Reach (steps)", None),
        ("smoothness", "Action Δ (lower = smoother)", None),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(12.2, 8.8), sharex="col")
    for r, (m_key, y_label, ylim) in enumerate(metrics):
        for c, (f_key, x_label) in enumerate(factors):
            ax = axes[r, c]
            for label, sweep, c_key in [
                ("SAC+HER (baseline)", base, "sac_her"),
                ("SAC+HER (DR, σ=0.02)", dr, "sac_her"),
                ("Jacobian (DLS)", base, "jacobian"),
            ]:
                mags, mean, _, ci95 = extract_series(sweep, f_key, c_key, m_key)
                st = STYLES[label]
                ax.plot(mags, mean, label=label, **st)
                ax.fill_between(mags, mean - ci95, mean + ci95, color=st["color"], alpha=0.14, linewidth=0)

            if r == 0:
                ax.set_title(x_label.split(" (")[0])
            if r == 2:
                ax.set_xlabel(x_label)
            if c == 0:
                ax.set_ylabel(y_label)
            if ylim:
                ax.set_ylim(*ylim)
            if f_key == "target_noise":
                ax.axvline(0.02, color="#D55E00", linestyle="--", linewidth=0.8, alpha=0.4, zorder=1)
            ax.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3)
    fig.suptitle("Complete Domain Randomization Sweep: SAC+HER vs. DR vs. Jacobian DLS", y=1.065, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_full_robustness_matrix")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-json", type=Path, default=Path("outputs/eval_sweep.json"))
    parser.add_argument("--dr-json", type=Path, default=Path("outputs/eval_sweep_dr.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/plots"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    apply_paper_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.base_json, "r", encoding="utf-8") as f:
        base = json.load(f)
    with open(args.dr_json, "r", encoding="utf-8") as f:
        dr = json.load(f)

    plot_learning_curves(args.out_dir, args.seeds)
    plot_noise_focus(args.out_dir, base, dr)
    plot_full_matrix(args.out_dir, base, dr)
    print(f"Saved publication figures (.png + .pdf) -> {args.out_dir}")


if __name__ == "__main__":
    main()