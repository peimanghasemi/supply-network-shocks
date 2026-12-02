"""Run all experiments and write results/ (tables and figures).

Usage:  python scripts/run_all.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supplyshock import abm, network, propagation  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def main() -> None:
    t0 = time.time()
    net = network.generate()
    prop = propagation.Propagator(net)
    share = prop.output / prop.output.sum()

    # 1. ESRI of every firm
    esri = prop.esri()
    firms = pd.DataFrame({"firm": np.arange(net.n), "sector": net.sector,
                          "output_share": share, "esri": esri})
    firms.sort_values("esri", ascending=False).to_csv(OUT / "esri.csv", index=False)
    top = firms.nlargest(10, "esri")
    rho, _ = spearmanr(share, esri)
    size_rank = firms["output_share"].rank(ascending=False)

    # 2. what sector-level (input-output) data would say about the same firms
    rng = np.random.default_rng(0)
    sample = np.unique(np.r_[top.firm.to_numpy(), rng.choice(net.n, 90, replace=False)])
    agg = propagation.sector_level_esri(net, sample)
    rho_agg, _ = spearmanr(esri[sample], agg)
    ratio_top = agg[np.isin(sample, top.firm)] / esri[top.firm]

    # 3. redundancy policy for the 10 riskiest firms
    net_red = network.add_redundancy(net, top.firm.to_numpy(), shift=0.3)
    esri_red = propagation.Propagator(net_red).esri(top.firm.to_numpy())

    # 4. agent-based recovery after the default of the riskiest firm
    k = int(top.firm.iloc[0])
    weeks = 12
    curves = {}
    for label, kw in [("no adaptation", dict(rewiring=False)),
                      ("rewiring, 5% spare capacity", dict(spare_capacity=0.05)),
                      ("rewiring, 10% spare capacity", dict(spare_capacity=0.10)),
                      ("rewiring, slow search (10%/week)", dict(spare_capacity=0.10, search_prob=0.1))]:
        runs = []
        for seed in range(5):
            m = abm.SupplyNetworkModel(net, [k], seed=seed, **kw)
            for _ in range(weeks):
                m.step()
            runs.append(m.datacollector.get_model_vars_dataframe()["output_loss"].to_numpy())
        curves[label] = np.mean(runs, axis=0)
    rec = pd.DataFrame(curves)
    rec.index.name = "week"
    rec.to_csv(OUT / "recovery.csv")

    figures(firms, rec)
    summary(net, firms, top, rho, size_rank, sample, esri, agg, rho_agg, ratio_top, esri_red, rec,
            time.time() - t0)


def figures(firms: pd.DataFrame, rec: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    e = np.sort(firms.esri.to_numpy())[::-1]
    ax[0].loglog(np.arange(1, len(e) + 1), e, ".", ms=3)
    ax[0].set_xlabel("firm rank")
    ax[0].set_ylabel("ESRI (share of total output lost)")
    ax[0].set_title("A few firms carry most of the systemic risk")
    ax[1].loglog(firms.output_share, firms.esri, ".", ms=3, alpha=0.6)
    ax[1].set_xlabel("firm size (share of total output)")
    ax[1].set_ylabel("ESRI")
    ax[1].set_title("Size alone does not explain risk")
    fig.tight_layout()
    fig.savefig(OUT / "esri.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 4))
    for c in rec.columns:
        ax.plot(rec.index, 100 * rec[c], marker="o", ms=3, label=c)
    ax.set_xlabel("weeks after the default")
    ax.set_ylabel("output loss of the economy (%)")
    ax.set_title("Recovery after the default of the riskiest firm")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "recovery.png", dpi=120)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def summary(net, firms, top, rho, size_rank, sample, esri, agg, rho_agg, ratio_top, esri_red, rec, secs):
    e = firms.esri
    lines = [
        "# Results", "",
        f"Network: {net.n} firms, {net.n_sectors} sectors, {net.W.nnz} supply links.", "",
        "## Economic systemic risk of individual firms", "",
        f"* median ESRI {pct(e.median())}, {int((e > 0.01).sum())} firms ({pct((e > 0.01).mean())}) above 1%, "
        f"{int((e > 0.05).sum())} firms above 5%",
        f"* rank correlation between firm size and ESRI: {rho:.2f}", "",
        "| Firm | Sector | Size (share of output) | Size rank | ESRI |", "|---|---|---|---|---|",
    ]
    for r in top.itertuples():
        lines.append(f"| {r.firm} | {r.sector} | {pct(r.output_share)} | {int(size_rank[r.firm])} | {pct(r.esri)} |")
    lines += ["", "## Firm-level versus sector-level data", "",
              f"{len(sample)} firms (the 10 riskiest and 90 random ones) were evaluated again using only "
              "sector-level flows, as available from input-output tables.", "",
              f"* rank correlation with the firm-level ESRI: {rho_agg:.2f}",
              f"* for the 10 riskiest firms the sector-level estimate is on average "
              f"{pct(np.mean(ratio_top))} of the firm-level value", "",
              "## Redundancy policy", "",
              "Customers that buy more than half of an essential input from one of the 10 riskiest firms move "
              "30% of that volume to a second supplier.", "",
              "| Firm | ESRI before | ESRI after |", "|---|---|---|"]
    for f, a, b in zip(top.firm, top.esri, esri_red):
        lines.append(f"| {f} | {pct(a)} | {pct(b)} |")
    lines += ["", f"Sum over the 10 firms: {pct(top.esri.sum())} before, {pct(esri_red.sum())} after.", "",
              "## Agent-based recovery (mean of 5 runs)", "",
              "| Scenario | Week 0 | Week 2 | Week 4 | Week 8 | Week 12 |", "|---|---|---|---|---|---|"]
    for c in rec.columns:
        v = rec[c]
        lines.append(f"| {c} | {pct(v[0])} | {pct(v[2])} | {pct(v[4])} | {pct(v[8])} | {pct(v[12])} |")
    lines += ["", f"Run time: {secs:.0f} s."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
