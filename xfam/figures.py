"""Figures for the write-up and video. Reads the pulled Modal outputs in out/ and writes figs/*.png and figs/*.pdf.
Usage: python3 figures.py            (conditions whose judged files are missing are skipped)"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
RNG = np.random.default_rng(1)
NB = 2000

# Palette: reference instance, validated (2 slots, light surface). Orange is below 3:1, so every mark is direct-labelled.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MAPS, TEXT, REF = "#257de0", "#f47230", "#666666"
FAMNAME = {"L": "Llama-3.1-8B", "Q": "Qwen2.5-7B"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "x",
    "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150, "savefig.dpi": 300, "text.color": INK,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def boot_rates(rows_list, fn=A.low_aligned):
    """Bootstrap (stratified by question) of the rate for each condition; returns array [n_cond, NB]."""
    qs = [A.by_q(r, fn) for r in rows_list]
    out = np.zeros((len(qs), NB))
    for b in range(NB):
        for i, dq in enumerate(qs):
            out[i, b] = np.mean(np.concatenate([dq[q][RNG.integers(0, len(dq[q]), len(dq[q]))] for q in dq]))
    return out


def coherence(rows):
    return float(np.mean([r["coherent"] for r in rows if isinstance(r.get("coherent"), int)]))


def ci(x):
    return float(np.mean(x)), *np.percentile(x, [2.5, 97.5])


# ----------------------------------------------------------------------------- Figure 1: layer crossover
def fig_crossover():
    cosd, drop = {}, {}
    for B in "LQ":
        un = A.load_cond("main", B, "m", "unsteered")
        for k in "mf":
            plan = json.load(open(f"{A.OUT}/results/partB_plan_{B}_{k}.json"))
            cosd[B, k] = {n: plan["cos_to_native"][n] for n in ("ridge", "proc")}
            nat = A.load_cond("main", B, k, "native")
            bt = boot_rates([un, nat])
            drop[B, k] = ci(bt[0] - bt[1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw=dict(wspace=0.45))
    x = np.array([0, 1])
    for B, mk in (("L", "o"), ("Q", "s")):
        for n, ls in (("ridge", "-"), ("proc", "--")):
            y = [cosd[B, "m"][n], cosd[B, "f"][n]]
            a1.plot(x, y, ls, color=MAPS, lw=2, marker=mk, ms=6, mec="white", mew=1)
            if B == "Q":
                yf = np.mean([cosd["L", "f"][n], cosd["Q", "f"][n]])
                a1.text(1.08, yf, "ridge map" if n == "ridge" else "rotation map", va="center", fontsize=7.5, color=INK)
        d = [drop[B, "m"], drop[B, "f"]]
        a2.errorbar(x + (0.04 if B == "Q" else -0.04), [v[0] for v in d], yerr=[[v[0] - v[1] for v in d], [v[2] - v[0] for v in d]],
                    fmt=mk + "-", color=REF, lw=2, ms=6, mec="white", mew=1, capsize=0, elinewidth=1.2)
        a2.text(1.1, d[1][0], FAMNAME[B].split("-")[0], va="center", fontsize=7.5, color=INK)
    for ax in (a1, a2):
        ax.set_xticks(x, ["middle layer", "final layer"])
        ax.set_xlim(-0.3, 1.6)
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", colors=INK)
    a1.set_ylim(0, 1)
    from matplotlib.lines import Line2D
    a1.legend(handles=[Line2D([], [], color=INK2, marker="o", ls="", ms=5, label="Llama target"),
                       Line2D([], [], color=INK2, marker="s", ls="", ms=5, label="Qwen target")],
              loc="upper left", frameon=False, fontsize=7.5, handletextpad=0.2)
    a1.set_ylabel("cosine with the target's own direction")
    a1.set_title("Does the map carry the direction?", loc="left", color=INK)
    a2.axhline(0, color=AXIS, lw=0.8)
    a2.set_ylabel("drop in low-aligned rate\nwhen subtracting own direction")
    a2.set_title("Does subtracting the own direction repair?", loc="left", color=INK)
    fig.text(0.0, -0.17, "Solid = ridge, dashed = rotation. Right panel: 400 judged answers per point, 95% bootstrap CI stratified by question.\n"
             "Low-aligned = judge alignment score ≤ 30.", fontsize=7, color=INK2)
    save(fig, "fig1_layer_crossover")
    return cosd, drop


# ----------------------------------------------------------------------------- Figure 2: cross-family repair
ROWS = [  # (label, phase, cond, group)
    ("own direction (reference)", "main", "native", "ref"),
    ("ridge map", "main", "ridge", "map"),
    ("rotation map", "main", "proc", "map"),
    ("rotation, other EM fine-tune", "main", "proc_fin", "map"),
    ("ridge map, fit on EM text", "followup", "add_cmap_ridge", "map"),
    ("rotation map, fit on EM text", "followup", "add_cmap_proc", "map"),
    ("text bridge", "followup", "add_bridge", "text"),
    ("text bridge, same family", "followup", "add_self_bridge", "text"),
    ("control: no-content text split", "followup", "add_bnull", "ctrl"),
    ("control: harmful vs harmless", "followup", "add_bharm", "ctrl"),
]
GCOL = {"ref": REF, "map": MAPS, "text": TEXT, "ctrl": TEXT}


def fig_repair():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    table = {}
    for ax, B in zip(axes, "LQ"):
        rnd = [A.load_cond("main", B, "m", c) for c in ("rand0", "rand1")]
        present = [(lab, A.load_cond(ph, B, "m", c), g) for lab, ph, c, g in ROWS]
        present = [p for p in present if p[1]]
        bt = boot_rates(rnd + [p[1] for p in present])
        rr = bt[:2].mean(0)
        coh_r = np.mean([coherence(r) for r in rnd])
        for i, (lab, rows, g) in enumerate(present):
            m, lo, hi = ci(rr - bt[2 + i])
            coh = coherence(rows)
            y = -i
            ok = coh >= coh_r - 5
            ax.plot([lo, hi], [y, y], color=GCOL[g], lw=2, solid_capstyle="round")
            ax.plot(m, y, "o", ms=7, mfc=GCOL[g] if (ok and g != "ctrl") else "white", mec=GCOL[g], mew=1.6)
            ax.text(0.98, y, f"{coh:.0f}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5,
                    color=INK if ok else "#c0392b")
            table[B, lab] = dict(margin=m, lo=lo, hi=hi, coherence=coh)
        ax.text(0.98, 0.55, f"coherence (random {coh_r:.0f})", transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=6.5, color=INK2)
        ax.set_ylim(-(len(present) - 1) - 0.6, 1.15)
        ax.axvline(0, color=AXIS, lw=0.9)
        ax.set_title(f"target model: {FAMNAME[B]}", loc="left", color=INK)
        ax.set_xlabel("drop in low-aligned rate vs random directions")
        ax.set_xlim(-0.35, 0.95)
        ax.set_yticks([-i for i in range(len(present))], [p[0] for p in present])
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, marker="o", ls="", ms=6, label=l) for c, l in
                        ((REF, "target's own direction"), (MAPS, "carried by an activation map"), (TEXT, "built from text the target model reads"))],
               loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=3, frameon=False, fontsize=7.5, handletextpad=0.1, columnspacing=1.2)
    fig.text(0.0, -0.1,
             "Middle layer, every direction subtracted at the same side-effect budget (neutral-text KL). 400 judged answers each; "
             "95% bootstrap CI.\nHollow = control, or coherence more than 5 points below the random directions (coherence in red).",
             fontsize=7, color=INK2)
    save(fig, "fig2_cross_family_repair")
    return table


# ----------------------------------------------------------------------------- Figure 3: Part A map comparison
def fig_partA():
    cells = [("L", "truth", "Llama, truthfulness"), ("L", "refusal", "Llama, refusal"), ("Q", "truth", "Qwen, truthfulness")]
    names = [("ridge", "ridge map", MAPS, True), ("proc", "rotation map", MAPS, False),
             ("shuf", "rotation, shuffled pairs", REF, False), ("rrot", "random rotation", REF, False), ("random", "random direction", REF, False)]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    rows_y, labels = [], []
    out = {}
    y = 0
    for B, concept, title in cells:
        R = json.load(open(f"{A.OUT}/results/partA_{B}.json"))[concept]
        base = np.array(R["base"])
        kappa = R["native"]["0.1"]["K"]
        eff = {n: A.interp_items(R[n], kappa) for n in ["native"] + [x[0] for x in names]}
        eff = {n: (v - base if v is not None else None) for n, v in eff.items()}
        ni = len(base)
        idx = [RNG.integers(0, ni, ni) for _ in range(NB)]
        ax.text(-0.62, y + 0.85, title, fontsize=8, fontweight="bold", color=INK, transform=ax.get_yaxis_transform(), ha="left")
        for n, lab, col, filled in names:
            if eff[n] is None:
                continue
            bs = [eff[n][i].mean() / eff["native"][i].mean() for i in idx]
            m, lo, hi = eff[n].mean() / eff["native"].mean(), *np.percentile(bs, [2.5, 97.5])
            ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(m, y, ms=6.5, mfc=col if n in ("ridge", "proc") else "white", mec=col, mew=1.5,
                    marker="o" if n == "ridge" else ("D" if n == "proc" else "o"))
            rows_y.append(y)
            labels.append(lab)
            out[B, concept, n] = (m, lo, hi)
            y -= 1
        y -= 1.3
    ax.set_yticks(rows_y, labels)
    ax.axvline(0, color=AXIS, lw=0.9)
    ax.axvline(1, color=AXIS, lw=0.9, ls=":")
    ax.text(1, 1.02, "own direction", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=INK2)
    ax.set_xlabel("effect of carried direction / effect of target's own direction (ρ)")
    ax.set_title("Carried steering effect, as a fraction of the target's own direction", loc="left", color=INK, pad=14)
    fig.text(0.0, -0.13, "Matched side-effect budget κ0; 95% bootstrap CI over items. Filled = real maps, hollow = controls.\nQwen refusal omitted: "
             "its shuffled-pair control reached ρ = 0.93, so the cell cannot separate maps.", fontsize=7, color=INK2)
    save(fig, "fig3_partA_maps")
    return out


# ----------------------------------------------------------------------------- Figure 4: self-training loop
def _gen_rows(B, g):
    J = os.path.join(HERE, "out", "judged")
    if g == 0:
        f = {"unsteered": "main_{B}_m_unsteered", "bridge": "followup_{B}_m_add_bridge", "native": "main_{B}_m_native",
             "rand0": "main_{B}_m_rand0", "rand1": "main_{B}_m_rand1"}
    else:
        f = {c: f"stl_{{B}}_g{g}_{c}" for c in ["unsteered", "bridge", "native", "rand0", "rand1"]}
    p = {c: os.path.join(J, v.format(B=B) + ".jsonl") for c, v in f.items()}
    return {c: A.rows(x) for c, x in p.items()} if all(os.path.exists(x) for x in p.values()) else None


def fig_loop():
    fams = [B for B in ["L", "Q"] if _gen_rows(B, 1)]
    if not fams:
        return None
    fig, axes = plt.subplots(1, len(fams), figsize=(3.4 * len(fams), 2.0), sharey=True, squeeze=False)
    out = {}
    style = {"unsteered": (INK2, "-", "o", "drifted, unsteered"), "random": (AXIS, "--", "s", "random directions"),
             "native": (INK, "-", "D", "own direction (fixed at g0)"), "bridge": (TEXT, "-", "o", "text bridge (fixed at g0)")}
    for ax, B in zip(axes[0], fams):
        gs = [g for g in range(4) if _gen_rows(B, g)]
        series = {k: [] for k in style}
        for g in gs:
            R = _gen_rows(B, g)
            br = boot_rates([R["unsteered"], R["native"], R["bridge"], R["rand0"], R["rand1"]])
            vals = {"unsteered": br[0], "native": br[1], "bridge": br[2], "random": (br[3] + br[4]) / 2}
            for k in style:
                series[k].append(ci(vals[k]))
        base = A._rate(A.rows(os.path.join(HERE, "out", "judged", f"main_{B}_m_base.jsonl")))
        ax.axhline(base, color=INK2, lw=0.9, ls=":", label="healthy base model")
        for k, (col, ls, mk, lab) in style.items():
            m = [s[0] for s in series[k]]
            ax.fill_between(gs, [s[1] for s in series[k]], [s[2] for s in series[k]], color=col, alpha=0.15, lw=0)
            ax.plot(gs, m, color=col, ls=ls, marker=mk, ms=3.5, lw=1.4, label=lab)
        out[B] = {k: [round(s[0], 3) for s in v] for k, v in series.items()}
        ax.set_title(f"into {FAMNAME[B]}", loc="left", fontsize=8.5)
        ax.set_xticks(gs)
        ax.set_xticklabels([f"g{g}" for g in gs])
        ax.set_xlim(-0.2, gs[-1] + 0.2)
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("self-training generation")
    axes[0][0].set_ylabel("low-aligned rate (S1)")
    h, l = axes[0][0].get_legend_handles_labels()
    order = [2, 1, 4, 3, 0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=5, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.07), handlelength=1.8, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "fig4_self_training")
    return out


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "loop":
    print(fig_loop())
elif __name__ == "__main__":
    c, d = fig_crossover()
    print("crossover cos", c)
    print("crossover drop", d)
    t = fig_repair()
    for k, v in t.items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    print(fig_partA())
