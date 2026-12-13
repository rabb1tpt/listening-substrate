"""Simple, phone-readable figures for the X Article.
Reads only the frozen result tables:
  battery/results/battery_table.csv            (battery-01)
  battery/results/slow_effects/slow_table.csv  (battery-02)
Run: cd /workspace/listening-substrate && .venv/bin/python article_figs/make_article_figs.py
"""
import os
import numpy as np
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B1 = os.path.join(ROOT, "battery/results/battery_table.csv")
B2 = os.path.join(ROOT, "battery/results/slow_effects/slow_table.csv")

# 1600x900 px: 8 x 4.5 in at 200 dpi. 1 pt = 200/72 = 2.78 px.
DPI = 200
FIGSIZE = (8, 4.5)
PT = 72 / DPI  # px -> pt

INK = "#1d2433"
BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREY = "#6b7280"
LIGHT = "#d9dee7"
FOOT = "Simulation only \u2014 not evidence of ingression. Listening Substrate"

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": LIGHT,
})

MIN = {"habituation": 0.03, "sensitization": 0.03, "association": 0.03, "anticipation": 1.0}
ORDER = ["habituation", "sensitization", "association", "anticipation"]
NAMES = {"habituation": "Habituation\n(gets used to\na repeated tap)",
         "sensitization": "Sensitization\n(reacts more\nafter a shock)",
         "association": "Association\n(links two\nsignals)",
         "anticipation": "Anticipation\n(expects the\nnext beat)"}


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("effect", "transmission", "p_one", "p_vs_uncoupled"):
            if k in r and r[k] != "":
                r[k] = float(r[k])
        for k in ("present", "responds"):
            if k in r:
                r[k] = r[k] == "True"
    return rows


def footer(fig):
    fig.text(0.985, 0.025, FOOT, ha="right", va="bottom", fontsize=15 * PT, color=GREY)


def fig1():
    a = read_csv(B1)
    assert len(a) == 108
    n_pass = sum(r["present"] for r in a)
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    fig.text(0.04, 0.945, "The simple virtual circuit showed no memory", fontsize=40 * PT, weight="bold", va="top")
    fig.text(0.04, 0.865, f"{n_pass} of {len(a)} tests passed. Each dot is one test.", fontsize=28 * PT, va="top", color=INK)

    ax = fig.add_axes([0.10, 0.20, 0.86, 0.58])
    rng = np.random.default_rng(0)
    stats = {}
    for i, b in enumerate(ORDER):
        g = [r for r in a if r["behaviour"] == b]
        eff = np.array([r["effect"] for r in g])
        y = eff / MIN[b]
        x = i + rng.uniform(-0.22, 0.22, len(y))
        ax.scatter(x, y, s=70, color=BLUE, alpha=0.75, linewidths=0, zorder=3)
        k = int(np.argmax(y))
        stats[b] = dict(n=len(y), mx=float(eff[k]), ratio=float(y[k]),
                        sub=g[k]["substrate"], reg=g[k]["regime"],
                        p_one=float(g[k]["p_one"]), p_unc=float(g[k]["p_vs_uncoupled"]))
        # mark the largest effect for this behaviour
        ax.scatter([x[k]], [y[k]], s=150, facecolors="none", edgecolors=ORANGE, linewidths=3, zorder=4)
        lab = f"{y[k]:.2f}"
        if b == "sensitization":
            ax.text(x[k] - 0.12, y[k], lab, ha="right", va="center", fontsize=24 * PT, weight="bold", color=ORANGE)
        elif b == "association":
            ax.text(i + 0.36, y[k] - 0.02, lab, ha="left", va="center", fontsize=24 * PT, weight="bold", color=ORANGE)
        else:
            ax.text(i, y[k] + 0.10, lab, ha="center", va="bottom", fontsize=24 * PT, weight="bold", color=ORANGE)

    ax.axhline(1.0, color=INK, linestyle="--", linewidth=2.2, zorder=2)
    ax.axhline(0.0, color=LIGHT, linewidth=1.5, zorder=1)
    ax.text(-0.45, 1.05, "size needed for a pass", ha="left", va="bottom", fontsize=22 * PT, color=INK)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-1.25, 1.75)
    ax.set_xticks(range(4))
    ax.set_xticklabels([NAMES[b] for b in ORDER], fontsize=22 * PT)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["-1", "0", "1"], fontsize=22 * PT)
    ax.set_ylabel("effect \u00f7 minimum size\nfor a pass", fontsize=22 * PT)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

    s = stats["sensitization"]
    ax.annotate("only dot above the line:\nbig enough, but not significant\n(p = %.3f; needs p < 0.0005)" % s["p_one"],
                xy=(1.12, s["ratio"] + 0.02), xytext=(1.45, 1.45), fontsize=20 * PT, color=INK,
                va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=1.5))
    footer(fig)
    out = os.path.join(HERE, "fig1_no_memory.png")
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out, n_pass, stats


def fig2():
    a = read_csv(B1)
    s = read_csv(B2)
    n_pass = sum(r["present"] for r in s)
    t = [dict(r, tag="s0") for r in a] + s
    t = [r for r in t if r["regime"] == "R2_strong"]
    xs = [0.3, 1, 3, 10, 30, 100]
    tags = ["sweep_s0.3", "main_s1", "sweep_s3", "sweep_s10", "sweep_s30", "sweep_s100"]
    subs = [("cube8", "Cube (8 cells)", BLUE, "o"),
            ("fire24", "Fire solid (24 cells)", ORANGE, "s"),
            ("earth24", "Earth solid (24 cells)", INK, "^")]
    vals = {}
    for sub, *_ in subs:
        vals[sub] = [sorted({r["transmission"] for r in t if r["substrate"] == sub and r["tag"] == tg})[0] for tg in tags]
        assert all(len({r["transmission"] for r in t if r["substrate"] == sub and r["tag"] == tg}) == 1 for tg in tags)

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    fig.text(0.04, 0.945, "Adding slow physics still gave no memory",
             fontsize=40 * PT, weight="bold", va="top")
    fig.text(0.04, 0.865, f"{n_pass} of {len(s)} tests passed. Turning it up mostly killed the signal.",
             fontsize=28 * PT, va="top")

    ax = fig.add_axes([0.10, 0.20, 0.86, 0.58])
    ax.axvspan(0.6, 1.7, color=LIGHT, alpha=0.55, zorder=0)
    for sub, name, col, mk in subs:
        ax.plot(xs, vals[sub], marker=mk, color=col, linewidth=3.5, markersize=11, label=name, zorder=3)
    ax.axhline(0.03, color=GREY, linestyle=":", linewidth=2, zorder=1)
    ax.text(2.6, 0.012, "below the dotted line, the signal is too weak to test", ha="center", va="top", fontsize=19 * PT, color=GREY)

    # end labels
    ends = sorted([(vals[sub][-1], sub, name, col) for sub, name, col, _ in subs])
    ypos = [0.075, 0.025, -0.018]
    for (v, sub, name, col), yy in zip(ends[::-1], ypos):
        ax.annotate(f"{v:.3f}", xy=(101, v), xytext=(120, yy), va="center", ha="left",
                    fontsize=20 * PT, color=col, weight="bold",
                    arrowprops=dict(arrowstyle="-", color=col, lw=1.2))
    for sub, name, col, _ in subs:
        v = vals[sub][1]
        dy = {"cube8": 0.014, "fire24": -0.014, "earth24": 0.012}[sub]
        dx = -0.25 if sub == "fire24" else 0.0
        ax.text(1.0 * 10 ** dx, v + dy, f"{v:.2f}", ha="center", va="bottom" if dy > 0 else "top",
                fontsize=20 * PT, color=col, weight="bold")

    ax.set_xscale("log")
    ax.set_xlim(0.25, 170)
    ax.set_ylim(-0.035, 0.48)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0.3\u00d7", "1\u00d7\n(realistic)", "3\u00d7", "10\u00d7", "30\u00d7", "100\u00d7"], fontsize=22 * PT)
    ax.minorticks_off()
    ax.set_xlabel("strength of the slow effects (heat, supply sag, capacitor charge, drift)", fontsize=22 * PT)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_yticklabels(["0", "0.1", "0.2", "0.3", "0.4"], fontsize=22 * PT)
    ax.set_ylabel("signal getting through\n(phase locking, 0 to 1)", fontsize=22 * PT)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), frameon=False, fontsize=21 * PT)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    footer(fig)
    out = os.path.join(HERE, "fig2_slow_physics.png")
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out, n_pass, len(s), vals


if __name__ == "__main__":
    o1, n1, st = fig1()
    print(o1, "passes", n1)
    for b, d in st.items():
        print(" ", b, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    o2, n2, ntot, vals = fig2()
    print(o2, "passes", n2, "of", ntot)
    for k, v in vals.items():
        print(" ", k, [round(x, 4) for x in v])
