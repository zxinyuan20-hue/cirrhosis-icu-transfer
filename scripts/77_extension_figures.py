"""Render v1.6 workload and hospital figures from aggregate extension outputs."""

from pathlib import Path
import io
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs/analysis/extension_v16"
P = ROOT / "outputs/publication/extension_v16_figures"
P.mkdir(exist_ok=True, parents=True)
colors = ["#4e677a", "#97734c", "#7b6578"]
keys = ["B15", "C", "B6"]
names = ["Full (15)", "Compact (8)", "Bedside (6)"]
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "text.color": "#303d40",
        "axes.labelcolor": "#303d40",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#9da9a3",
        "legend.frameon": False,
    }
)


def save(fig, name):
    fig.savefig(P / (name + ".pdf"))
    fig.savefig(P / (name + ".svg"))
    fig.savefig(P / (name + ".png"), dpi=300)
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=600)
    b.seek(0)
    with Image.open(b) as im:
        im.convert("RGB").save(
            P / (name + ".tiff"), dpi=(600, 600), compression="tiff_lzw"
        )
    plt.close(fig)


def workload():
    df = pd.read_csv(D / "yield.csv")
    rule = ["Pooled", "Within hospital"]
    titles = ["A   Pooled ranking", "B   Ranking within each hospital"]
    for curve in [False, True]:
        fig, axes = plt.subplots(
            1, 2, figsize=(8.65, 5.6 if not curve else 4.35), sharey=True
        )
        fig.subplots_adjust(
            left=0.093,
            right=0.985,
            top=0.77 if not curve else 0.78,
            bottom=0.49 if not curve else 0.21,
            wspace=0.19,
        )
        fig.text(
            0.028,
            0.955,
            "eICU  ·  3,198 transfers  ·  196 subsequent deaths  ·  170 hospitals",
            weight="bold",
            fontsize=11,
        )
        for ax, method, title in zip(axes, rule, titles):
            for k, (model, color) in enumerate(zip(keys, colors)):
                s = df[(df.model == model) & (df.rule == method)]
                m = s[s.quota.isin([0.1, 0.2, 0.3])]
                if curve:
                    ax.step(
                        100 * s.quota,
                        s.deaths,
                        where="post",
                        lw=1.45,
                        ls=["-", "--", "-."][k],
                        color=color,
                    )
                else:
                    ax.plot(
                        100 * m.quota,
                        100 * m.deaths / 196,
                        marker=["o", "s", "^"][k],
                        color=color,
                        ls=["-", "--", "-."][k],
                    )
            ax.set_title(title, loc="left", weight="bold", fontsize=10, pad=8)
            ax.grid(axis="y", color="#e2e5e2", lw=0.5)
            if curve:
                ax.axvline(20, ls=":", lw=0.9, color="#626e67")
                ax.set(xlim=(0, 30.4), ylim=(0, 155), xlabel="Nominal review quota (%)")
            else:
                ax.set(xlim=(8, 32), ylim=(0, 82))
                ax.set_xticks(
                    [10, 20, 30],
                    [
                        f"{int(100 * t)}%\n{int(v)} slots"
                        for t, v in zip(m.quota, m.reviewed)
                    ],
                )
        axes[0].set_ylabel(
            "Cumulative deaths identified (n)" if curve else "Deaths identified (%)"
        )
        fig.legend(
            [Line2D([], [], ls=l, color=c) for l, c in zip(["-", "--", "-."], colors)],
            names,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.924),
            ncol=3,
        )
        if curve:
            fig.text(
                0.028,
                0.048,
                "At 20%: 639 pooled reviews or 570 within-hospital reviews. The within-hospital quota rounds down at each site.",
                fontsize=8,
            )
        else:
            for j, method in enumerate(rule):
                x = 0.036 + j * 0.49
                cols = np.array([0, 0.155, 0.235, 0.314, 0.396]) + x
                fig.text(
                    x,
                    0.367,
                    method + "  ·  20% nominal quota",
                    weight="bold",
                    fontsize=9.5,
                )
                for xx, h in zip(cols, ["Model", "Found", "Missed", "PPV", "NNR"]):
                    fig.text(
                        xx, 0.307, h, weight="bold", ha="left" if xx == x else "center"
                    )
                for k, model in enumerate(keys):
                    r = df.query("model==@model and rule==@method and quota==0.2").iloc[
                        0
                    ]
                    for col, (xx, val) in enumerate(
                        zip(
                            cols,
                            [
                                names[k],
                                int(r.deaths),
                                196 - int(r.deaths),
                                f"{100 * r.deaths / r.reviewed:.1f}%",
                                f"{r.reviewed / r.deaths:.1f}",
                            ],
                        )
                    ):
                        fig.text(
                            xx,
                            0.25 - k * 0.055,
                            str(val),
                            ha="center" if col else "left",
                            color=colors[k] if not col else "#303d40",
                        )
            fig.text(
                0.035,
                0.065,
                "PPV: deaths identified per 100 reviews. NNR: reviews per death identified. At 20%, 39 hospitals received zero slots.",
                fontsize=8,
            )
        save(fig, "Figure S9" if curve else "Figure 5")


def hospital():
    h = pd.read_csv(D / "hospitals.csv")
    s = h[h.kind == "Hospital"].reset_index(drop=True)
    overall = h.iloc[-1]
    small = h.iloc[-2]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(left=0.095, right=0.965, bottom=0.23, top=0.84)
    ax.axhline(1, ls="--", color="#967059", lw=1.15, label="Perfect agreement (1.00)")
    ax.axhline(
        overall.oe, color="#506d64", lw=1.3, label=f"Overall O:E ({overall.oe:.2f})"
    )
    xx = np.arange(1, len(s) + 1)
    ax.vlines(xx, s.lo, s.hi, color="#aaaeb1", lw=0.8)
    ax.scatter(xx, s.oe, color="#546b78", s=12, zorder=3)
    ax.set_yscale("symlog", linthresh=1)
    levels = [0, 0.5, 1, 2, 4, 8, 16, 32]
    ax.set_yticks(
        [x for x in levels if x <= s.hi.max() * 1.1],
        [str(x) for x in levels if x <= s.hi.max() * 1.1],
    )
    ax.set_ylim(-0.04, s.hi.max() * 1.13)
    ax.set(
        xlabel="Hospitals ordered by increasing transfer count",
        ylabel="Observed / expected deaths",
    )
    ax.grid(axis="y", alpha=0.18)
    fig.text(
        0.035,
        0.945,
        "Hospital-level calibration of the full model in eICU",
        fontsize=13,
        weight="bold",
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.text(
        0.035,
        0.084,
        f"{len(s)} hospitals with ≥10 transfers shown individually. Smaller hospitals pooled: {int(small.n)} transfers, {int(small.observed)} deaths, O:E {small.oe:.2f} (95% CI {small.lo:.2f}–{small.hi:.2f}).",
        fontsize=8,
    )
    fig.text(
        0.035,
        0.038,
        "Bars are exact Poisson intervals conditional on expected deaths. The scale is linear up to 1 and logarithmic above 1.",
        fontsize=8,
    )
    save(fig, "Figure S10")


if __name__ == "__main__":
    workload()
    hospital()
