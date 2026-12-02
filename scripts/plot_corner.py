"""Corner plot of the nuisance and PNG parameters of a run, one colour per chain.

    .venv-run/bin/python scripts/plot_corner.py runs/<name> [--start 3000] [--truth f_NL=100] [-o corner.png]

Reads chains.npz, or checkpoint.npz while the run is still going (whichever has
more sweeps). Keeps sweeps >= --start (default: sampler.n_warmup of the run's
config.yaml). Chains are not pooled: separate modes stay visible.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml


def param_names(cfg: dict) -> list[str]:
    """Nuisance names in FieldModel order, from the run's config.yaml."""
    from miniflims.bias import BIAS_MODELS
    from miniflims.likelihood import LIKELIHOODS
    from miniflims.nonlocal_bias import term_specs

    gal = cfg["galaxies"]
    bias = BIAS_MODELS.get(gal["bias"]["model"])
    terms = (gal["bias"].get("non_local") or {}).get("terms") or ()
    lik = LIKELIHOODS.get(gal["likelihood"]["model"])
    return (["nbar"] + [s.name for s in bias.param_specs] + [s.name for s in term_specs(terms)]
            + [s.name for s in lik.param_specs])


def load(run: Path):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    src = {}
    for f in ("chains.npz", "checkpoint.npz"):
        if (run / f).exists():
            with np.load(run / f, allow_pickle=True) as z:
                if "trace/nuisance" in z:
                    src[f] = {k: z[k] for k in ("trace/nuisance", "trace/png", "truth/png", "param_names") if k in z}
    if not src:
        raise SystemExit(f"no chains.npz or checkpoint.npz with traces in {run}")
    name, d = max(src.items(), key=lambda kv: kv[1]["trace/nuisance"].shape[1])
    nu = d["trace/nuisance"][:, :, 0, :]  # (chains, sweeps, params), first catalogue
    names = [str(n) for n in d["param_names"]] if "param_names" in d else param_names(cfg)
    cols, labels = [nu], list(names)
    png_cfg = cfg.get("png") or {}
    if "trace/png" in d and png_cfg.get("enabled"):
        tp = d["trace/png"]
        pn = ["f_NL"] + [k for k in (png_cfg.get("params") or {}) if k != "f_NL" and tp.shape[-1] > 1]
        cols.append(tp)
        labels += pn[: tp.shape[-1]]
    x = np.concatenate(cols, axis=-1)
    truth = {}
    if "truth/png" in d and np.size(d["truth/png"]):
        truth["f_NL"] = float(np.ravel(d["truth/png"])[0])
    return cfg, name, x, labels, truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--start", type=int, default=None, help="first sweep kept [sampler.n_warmup]")
    ap.add_argument("--truth", nargs="*", default=[], help="name=value, e.g. f_NL=100")
    ap.add_argument("--max-points", type=int, default=3000, help="scatter points per chain")
    ap.add_argument("-o", "--out", default=None, help="[<run>/corner.png]")
    args = ap.parse_args()

    run = Path(args.run)
    cfg, src, x, labels, truth = load(run)
    truth.update({k: float(v) for k, v in (t.split("=") for t in args.truth)})
    start = args.start if args.start is not None else int(cfg["sampler"]["n_warmup"])
    n_sw = x.shape[1]
    if start >= n_sw:
        raise SystemExit(f"{src} has {n_sw} sweeps, none after --start {start}")
    x = x[:, start:]
    keep = [i for i in range(x.shape[-1]) if np.ptp(x[..., i]) > 0]  # drop fixed parameters
    x, labels = x[..., keep], [labels[i] for i in keep]

    from miniflims.plotting import INK, MUTED, SERIES, _mpl

    plt, _, _ = _mpl()
    p = len(labels)
    fig, axes = plt.subplots(p, p, figsize=(1.9 * p + 1, 1.9 * p + 1), squeeze=False)
    rng = np.random.default_rng(0)
    lims = [(np.min(x[..., i]), np.max(x[..., i])) for i in range(p)]
    lims = [(a - 0.03 * (b - a), b + 0.03 * (b - a)) for a, b in lims]
    for i in range(p):
        for j in range(p):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            for c in range(x.shape[0]):
                col = SERIES[c % len(SERIES)]
                if i == j:
                    ax.hist(x[c, :, i], bins=40, range=lims[i], histtype="step", color=col, lw=1.3, density=True)
                else:
                    idx = rng.choice(x.shape[1], min(args.max_points, x.shape[1]), replace=False)
                    ax.scatter(x[c, idx, j], x[c, idx, i], s=2, color=col, alpha=0.3, lw=0, rasterized=True)
            for k, ln in ((j, ax.axvline), (i, None if i == j else ax.axhline)):
                if ln is not None and labels[k] in truth:
                    ln(truth[labels[k]], color=INK, ls=(0, (4, 3)), lw=0.9)
            ax.set_xlim(lims[j])
            if i != j:
                ax.set_ylim(lims[i])
            else:
                ax.set_yticks([])
            if i == p - 1:
                ax.set_xlabel(labels[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i])
            elif j > 0:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7)
            for t in ax.get_xticklabels():
                t.set_rotation(45)
    stats = "   ".join(
        f"{labels[i]}: " + " / ".join(f"{np.mean(x[c, :, i]):.4g}" for c in range(x.shape[0])) for i in range(p))
    handles = [plt.Line2D([], [], color=SERIES[c % len(SERIES)], lw=2, label=f"chain {c + 1}") for c in range(x.shape[0])]
    if truth:
        handles.append(plt.Line2D([], [], color=INK, ls=(0, (4, 3)), label="truth"))
    fig.legend(handles=handles, loc="upper right", fontsize=10, frameon=False)
    fig.suptitle(f"{run.name}: sweeps {start}-{n_sw} of {src} ({x.shape[1]} per chain)", x=0.01, ha="left",
                 fontweight="bold")
    fig.text(0.01, 0.005, "chain means  " + stats, fontsize=7, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out = Path(args.out) if args.out else run / "corner.png"
    fig.savefig(out, dpi=110)
    print(f"{out}: {len(labels)} parameters, {x.shape[0]} chains x {x.shape[1]} sweeps (from {src}, start {start})")


if __name__ == "__main__":
    main()
