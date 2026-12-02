"""White-noise diagnostics of several runs on the same grid, against Gaussian white noise.

    .venv-run/bin/python scripts/plot_white_noise.py LABEL=runs/<a> LABEL=runs/<b> ... [-o figures/wn.png]

Per run (last checkpoint, every chain): the binned white-noise power ratio P_i / P_mean
(the statistic of the lambda_ps prior), the binned white-noise bispectrum in units of its
Gaussian scatter (the lambda_bs statistic; 8 |k| bins up to Nyquist), averaged per
largest-k bin, the one-point skewness and kurtosis, and f_NL against the mean bispectrum.
Grey bands: 16-84 % of Gaussian white noise. Statistics need the same grid in every run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from miniflims.checkpoint import load_checkpoint
from miniflims.config import load_config
from miniflims.data import load_dataset
from miniflims.diagnostics import gaussianity_moments
from miniflims.model import FieldModel
from miniflims.pipeline import set_precision


def stats(m, x):
    bs = m._bs
    z = np.asarray((m._white_noise_bispectrum_raw(x) - bs["mean"]) / bs["scale"])
    lmax = np.asarray(bs["idx"])[:, 2]
    g = gaussianity_moments(np.asarray(x))
    return dict(ratio=np.asarray(m.white_noise_power_ratio(x)), z=z, chi2=float(np.sum(z**2)), zmean=float(z.mean()),
                zl=np.array([z[lmax == l].mean() for l in range(bs["n_bins"])]), skew=g["skewness"], kurt=g["kurtosis"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="LABEL=run_dir")
    ap.add_argument("-o", "--out", default="figures/white_noise.png")
    ap.add_argument("--n-gauss", type=int, default=64, help="Gaussian reference fields")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    runs = [r.split("=", 1) for r in args.runs]
    cfg0 = load_config(Path(runs[0][1]) / "config.yaml", {"prior": {"bispectrum": {"lambda_bs": 1.0, "n_bins": 8, "n_mc": 256}}})
    set_precision(cfg0.precision)
    d = load_dataset(cfg0)
    m = FieldModel(cfg0, d.response, d.counts)
    n = cfg0.grid.n_grid
    rng = np.random.default_rng(1)
    ref = [stats(m, jnp.asarray(rng.standard_normal((n,) * 3))) for _ in range(args.n_gauss)]
    res = []
    for label, path in runs:
        ck, meta = load_checkpoint(path)
        for c in range(ck.state["field"].shape[0]):
            s = stats(m, jnp.asarray(ck.state["field"][c]))
            s.update(label=label, chain=c, sweep=meta["iteration"],
                     f_nl=float(np.ravel(ck.state["png"][c])[0]) if "png" in ck.state else np.nan)
            res.append(s)
            print(f"{label:26s} ch{c} sweep {meta['iteration']:5d} f_NL {s['f_nl']:7.0f}  var(x) skew {s['skew']:+.4f} "
                  f"kurt {s['kurt']:+.4f}  P ratio {s['ratio'].min():.3f}..{s['ratio'].max():.3f}  B chi2 {s['chi2']:7.0f} "
                  f"mean z {s['zmean']:+.2f}")

    from miniflims.plotting import GRID, INK, MUTED, SERIES, _mpl

    plt, _, _ = _mpl()
    labels = list(dict.fromkeys(r["label"] for r in res))
    col = {l: SERIES[i % len(SERIES)] for i, l in enumerate(labels)}
    mk = {l: "osD^v<>p"[i % 8] for i, l in enumerate(labels)}
    pe = np.linspace(0.0, float(np.max(np.asarray(m.grid.kmag()))), m._ps["n_bins"] + 1)  # as FieldModel._setup_ps_prior
    kc = 0.5 * (pe[1:] + pe[:-1])
    edges = m._bs["edges"]
    kb = 0.5 * (edges[1:] + edges[:-1])

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    # A: power ratio
    a = ax[0, 0]
    rr = np.array([r["ratio"] for r in ref])
    a.fill_between(kc, *np.percentile(rr, [16, 84], 0), color=GRID, lw=0, label="Gaussian white noise, 68 %")
    for l in labels:
        y = np.mean([r["ratio"] for r in res if r["label"] == l], 0)
        a.plot(kc, y, color=col[l], marker=mk[l], ms=5, lw=2, label=l)
    a.axhline(1, color=INK, lw=0.8)
    a.set(title="Power ratio P_i / P̄ (λ_ps statistic), mean over chains", xlabel="|k| bin centre (h/Mpc; bins run to √3 k_Nyq)",
          ylabel="P_i / P̄")
    a.legend(fontsize=8, loc="best")
    # B: bispectrum by largest k
    a = ax[0, 1]
    zz = np.array([r["zl"] for r in ref])
    a.fill_between(kb, *np.percentile(zz, [16, 84], 0), color=GRID, lw=0)
    for l in labels:
        y = np.mean([r["zl"] for r in res if r["label"] == l], 0)
        a.plot(kb, y, color=col[l], marker=mk[l], ms=6, lw=2, label=l)
    a.axhline(0, color=INK, lw=0.8)
    a.set(title="White-noise bispectrum (λ_bs statistic): mean (B − ⟨B⟩_G)/σ_G per triangle,\nby the bin of the largest k",
          xlabel="largest k of the triangle (h/Mpc)", ylabel="mean z")
    a.legend(fontsize=8, loc="lower right")
    # C: f_NL against mean bispectrum
    a = ax[1, 0]
    zm = np.array([r["zmean"] for r in ref])
    a.axvspan(*np.percentile(zm, [16, 84]), color=GRID, lw=0)
    for l in labels:
        sel = [r for r in res if r["label"] == l and np.isfinite(r["f_nl"])]
        if not sel:
            continue
        a.scatter([r["zmean"] for r in sel], [r["f_nl"] for r in sel], s=60, color=col[l], marker=mk[l], zorder=3,
                  edgecolor="white", lw=1.5)
        a.annotate(l, (np.mean([r["zmean"] for r in sel]), np.mean([r["f_nl"] for r in sel])), xytext=(8, 6 if labels.index(l) % 2 == 0 else -14),
                   textcoords="offset points", fontsize=8, color=INK)
    a.axhline(0, color=INK, lw=0.8, ls=(0, (4, 3)))
    a.set(title="f_NL against the white-noise bispectrum (one point per chain)", xlabel="mean z over all 98 triangles",
          ylabel="f_NL (last checkpoint)")
    # D: one-point moments
    a = ax[1, 1]
    sk, ku = np.array([r["skew"] for r in ref]), np.array([r["kurt"] for r in ref])
    a.axvspan(*np.percentile(sk, [16, 84]), color=GRID, lw=0)
    a.axhspan(*np.percentile(ku, [16, 84]), color=GRID, lw=0)
    for l in labels:
        sel = [r for r in res if r["label"] == l]
        a.scatter([r["skew"] for r in sel], [r["kurt"] for r in sel], s=60, color=col[l], marker=mk[l], zorder=3,
                  edgecolor="white", lw=1.5, label=l)
    a.axvline(0, color=INK, lw=0.8)
    a.axhline(0, color=INK, lw=0.8)
    a.set(title="One-point moments of the white noise", xlabel="skewness", ylabel="excess kurtosis")
    a.legend(fontsize=8, loc="best")
    sweeps = ", ".join(f"{l} {next(r['sweep'] for r in res if r['label'] == l)}" for l in labels)
    fig.suptitle(args.title or "White-noise diagnostics", x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.005, f"Last checkpoint of each run (sweep: {sweeps}). Grey: Gaussian white noise, {args.n_gauss} fields.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
