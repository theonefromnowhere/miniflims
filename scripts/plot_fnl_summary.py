"""Inferred against true f_NL for a set of runs on simulation mocks.

    .venv-run/bin/python scripts/plot_fnl_summary.py runs/abacus_*_m13_64_pl runs/abacus_*_m13_64_borg \
        [-o figures/fnl_summary.png] [--title "..."]

Per run: f_NL after warm-up (chains.npz, or checkpoint.npz while running: whichever
has more sweeps), the true f_NL from the data file (truth_png), the bias model (plus
lambda_bs if the white-noise bispectrum prior is on) and the simulation label (cNNN) from its config.yaml. Left: posterior mean +- std
against the truth, one colour and marker per bias model. Right: the posteriors,
one panel per simulation, truth dashed.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import yaml

from miniflims.watch import _file_png_truth

MODEL_LABEL = {"power_law": "power law", "truncated_power_law": "BORG (Neyrinck+14)", "stdp": "stdp (Manticore)",
               "broken_power_law": "broken power law"}


def label(model: str) -> str:
    base, _, bs = model.partition("|lambda_bs=")
    fixed = base.endswith("|fixed")
    base = base.removesuffix("|fixed")
    return MODEL_LABEL.get(base, base) + (", shape fixed (oracle)" if fixed else "") + (f" + λ_bs {bs}" if bs else "")


def load(run: Path) -> dict:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    best = None
    for f in ("chains.npz", "checkpoint.npz"):
        if (run / f).exists():
            with np.load(run / f) as z:
                if "trace/png" in z and (best is None or z["trace/png"].shape[1] > best.shape[1]):
                    best = z["trace/png"][:, :, 0]
    if best is None:
        raise SystemExit(f"{run}: no f_NL trace")
    nw = int(cfg["sampler"]["n_warmup"])
    total = int(cfg["sampler"]["n_warmup"]) + int(cfg["sampler"]["n_samples"])
    path = str(cfg["data"].get("path") or "")
    sim = re.search(r"c\d{3}", path)
    model = cfg["galaxies"]["bias"]["model"]
    lbs = float(((cfg.get("prior") or {}).get("bispectrum") or {}).get("lambda_bs") or 0)
    bpar = cfg["galaxies"]["bias"].get("params") or {}
    if bpar and all((v or {}).get("sample") is False for v in bpar.values()):  # shape fixed: a separate series
        model = f"{model}|fixed"
    if lbs:  # white-noise bispectrum prior on: a separate series
        model = f"{model}|lambda_bs={lbs:g}"
    return dict(run=run.name, model=model, sim=sim.group(0) if sim else run.name,
                truth=_file_png_truth(cfg).get("f_NL"), f=best[:, nw:], done=best.shape[1] >= total,
                sweeps=best.shape[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", default="figures/fnl_summary.png")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    rs = [load(Path(r)) for r in args.runs]
    rs = [r for r in rs if r["truth"] is not None and r["f"].shape[1] > 0]
    models = list(dict.fromkeys(r["model"] for r in rs))
    sims = sorted(dict.fromkeys(r["sim"] for r in rs), key=lambda s: next(r["truth"] for r in rs if r["sim"] == s))

    from miniflims.plotting import INK, MUTED, SERIES, _mpl

    plt, _, _ = _mpl()
    markers = ["o", "s", "D", "^"]
    fig = plt.figure(figsize=(13, 2.6 * max(len(sims), 2) + 0.8))
    gs = fig.add_gridspec(len(sims), 2, width_ratios=(1.15, 1), wspace=0.28, hspace=0.38)
    ax = fig.add_subplot(gs[:, 0])
    truths = np.array([r["truth"] for r in rs])
    lo, hi = truths.min() - 40, truths.max() + 25
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1.0, ls=(0, (4, 3)), label="truth (y = x)")
    pl = [r for r in rs if r["model"] == models[0]]
    off = np.mean([r["f"].mean() - r["truth"] for r in pl])
    ax.plot([lo, hi], [lo + off, hi + off], color=MUTED, lw=1.0, ls=(0, (1, 2)),
            label=f"truth {off:+.0f} (mean offset, {label(models[0])})")
    for i, m in enumerate(models):
        sel = [r for r in rs if r["model"] == m]
        dx = (i - (len(models) - 1) / 2) * 3.0
        for r in sel:
            mu, sd = r["f"].mean(), r["f"].std()
            ax.errorbar(r["truth"] + dx, mu, sd, fmt=markers[i % len(markers)], ms=8, color=SERIES[i], elinewidth=2,
                        capsize=0, mfc=SERIES[i] if r["done"] else "white", mew=2,
                        label=label(m) if r is sel[0] else None, zorder=3)
            ax.annotate(f"{mu:.0f} ± {sd:.0f}" + ("" if r["done"] else "*"), (r["truth"] + dx, mu),
                        xytext=(14 if dx >= 0 else -14, 0), textcoords="offset points", fontsize=8, color=INK,
                        ha="left" if dx >= 0 else "right", va="center")
    ticks = sorted(set(truths.tolist()))
    ax.set_xticks(ticks, [f"{t:g}\n" + ", ".join(s for s in sims if next(r["truth"] for r in rs if r["sim"] == s) == t)
                          for t in ticks])
    ax.set(xlim=(lo, hi), xlabel="true f_NL (simulation)", ylabel="inferred f_NL (mean ± std after warm-up)",
           title="Inferred against true f_NL")
    ax.legend(loc="center left", fontsize=8)

    allf = np.concatenate([r["f"].ravel() for r in rs] + [truths])
    pad = 0.03 * (allf.max() - allf.min())
    rng = (allf.min() - pad, max(allf.max(), truths.max()) + pad)
    for j, s in enumerate(sims):
        a = fig.add_subplot(gs[j, 1])
        t = next(r["truth"] for r in rs if r["sim"] == s)
        for i, m in enumerate(models):
            for r in (r for r in rs if r["sim"] == s and r["model"] == m):
                a.hist(r["f"].ravel(), bins=60, range=rng, density=True, histtype="step", lw=2, color=SERIES[i],
                       ls="-" if r["done"] else (0, (3, 2)))
        a.axvline(t, color=INK, lw=1.0, ls=(0, (4, 3)))
        a.set_title(f"{s}: true f_NL = {t:g}", loc="left", fontsize=9)
        a.set_yticks([])
        a.set_xlim(rng)
        if j < len(sims) - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel("f_NL")
        if j == 0:
            a.set_title("posterior after warm-up", loc="right", fontsize=9, color=MUTED)
    running = [r for r in rs if not r["done"]]
    note = ("  * still running (open marker, dashed): " + ", ".join(f"{r['run']} at sweep {r['sweeps']}" for r in running)
            if running else "")
    fig.suptitle(args.title or "f_NL recovery on simulation mocks", x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.005, note, fontsize=8, color=MUTED)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    for r in rs:
        print(f"{r['run']:28s} {r['sim']} truth {r['truth']:6g}  f_NL {r['f'].mean():7.1f} ± {r['f'].std():5.1f}"
              f"  ({'done' if r['done'] else 'running, sweep ' + str(r['sweeps'])})")
    print(out)


if __name__ == "__main__":
    main()
