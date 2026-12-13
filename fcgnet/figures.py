"""Paper figures, drawn from the result files in outputs/. Each figure is saved as PNG (300 dpi) and PDF."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from .config import out_path, project_dir

# colours: FCG-Net is always blue, baselines grey; other series follow a fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, TEXT, TEXT2, GRID = "#9c9c9c", "#000000", "#555555", "#e0e0e0"
INK = "#000000"          # all text and axes in black, so they print clearly
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
MARKERS = ["o", "s", "^", "D"]
ONE_COL, TWO_COL = 3.5, 7.16          # IEEE column widths in inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5, "axes.titleweight": "bold",
    "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.titlecolor": INK, "legend.labelcolor": INK,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2.2, "lines.markersize": 6, "legend.handletextpad": 0.4, "legend.columnspacing": 1.2,
})


def fig_dir():
    """All paper figures go to <project>/paper_figures/."""
    d = os.path.join(project_dir(), "paper_figures")
    os.makedirs(d, exist_ok=True)
    return d


def save(fig, name):
    d = fig_dir()
    fig.savefig(os.path.join(d, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    return os.path.join(d, name + ".png")


def _csv(name):
    return pd.read_csv(out_path(name))


# ------------------------------------------------------------------ 1. Part A summary (AUC)
def fig_summary_auc():
    """Dumbbell chart: strongest baseline (grey) vs FCG-Net (blue), ROC-AUC rows of the Part A summary."""
    s = _csv("summary_partA.csv")
    s = s[s.metric == "ROC-AUC"].copy()
    keep = (s.dataset.isin(["Home Credit", "Lending Club"]) |
            ((s.dataset == "Freddie Mac") & (s.baseline == "FICO credit score")) |
            (s.dataset.str.startswith("Bitcoin") & s.task.str.contains("future") & ~s.baseline.str.contains("GBM")))
    s = s[keep]
    short = {"FCS / ATS without history": "credit part, no history", "Lending Club grade": "LC grade",
             "FICO credit score": "FICO", "FG fairness": "FG fairness", "FG goodness": "FG goodness"}
    s["label"] = s.apply(lambda r: (r.dataset + (" " + r.task.split()[-1] if r.dataset == "Freddie Mac" else ""))
                         + f"\nvs {short.get(r.baseline, r.baseline)}", axis=1)
    s = s.iloc[::-1]
    fig, ax = plt.subplots(figsize=(ONE_COL, 0.5 * len(s) + 0.8))
    yy = np.arange(len(s))
    ax.hlines(yy, s.baseline_value, s.fcg_net, color=GRID, linewidth=3, zorder=1)
    ax.scatter(s.baseline_value, yy, color=GREY, s=45, zorder=2, label="Strongest baseline")
    ax.scatter(s.fcg_net, yy, color=BLUE, s=45, zorder=3, label="FCG-Net")
    for y_, v in zip(yy, s.fcg_net):
        ax.text(v + 0.008, y_, f"{v:.3f}", va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(yy, s.label, fontsize=9.5)
    ax.set_xlabel("Test ROC-AUC")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(s.baseline_value.min(), s.fcg_net.min()) - 0.02, s.fcg_net.max() + 0.07)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2)
    return save(fig, "fig1_partA_auc_vs_baseline")


# ------------------------------------------------------------------ 2. Network ablation
def fig_network_ablation():
    """Small multiples: FRS average precision with own features, + network, + graph features, and the GNN baseline."""
    order = ["FRS: own features", "FRS: + network features", "FRS: + SIGN graph features (hybrid)", "GNN baseline: SIGN-MLP"]
    names = ["Own\nfeatures", "+ CNA", "+ CNA\n+ SIGN", "GNN\n(SIGN-MLP)"]
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.6))
    for ax, (f, title) in zip(axes, [("dgraphfin_results.csv", "DGraphFin (weak own features)"),
                                     ("ieeecis_results.csv", "IEEE-CIS (strong own features)")]):
        r = _csv(f)
        r = r[(r.group == "all") & r.score.isin(order)].set_index("score").loc[order]
        cols = [GREY, BLUE, BLUE, GREY]
        bars = ax.bar(range(4), r.ap.values, color=cols, width=0.6, edgecolor="white", linewidth=1)
        bars[3].set_hatch("////")
        for b, v in zip(bars, r.ap.values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(4), names)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Test average precision")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, r.ap.max() * 1.2)
    fig.tight_layout()
    return save(fig, "fig2_network_ablation")


# ------------------------------------------------------------------ 3. Freddie Mac out of time
def fig_freddie():
    r = _csv("freddie_results.csv")
    periods = ["validation", "test_2007", "test_2008"]
    labels = ["2006\n(validation)", "2007\n(crisis)", "2008"]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.7))
    styles = [("FICO (baseline)", GREY, "s", "FICO"), ("FCS", ORANGE, "^", "FCS"),
              ("FRS", AQUA, "D", "FRS"), ("FCG", BLUE, "o", "FCG-Net")]
    off = {"FCG-Net": 0.003, "FRS": -0.0005, "FCS": -0.003}
    for name, col, mk, lab in styles:
        v = [float(r[(r.period == p) & (r.score == name)].roc_auc.iloc[0]) for p in periods]
        ax.plot(range(3), v, color=col, marker=mk, label=lab)
        ax.text(2.1, v[-1] + off.get(lab, 0), lab, va="center", fontsize=9.5, color=TEXT)
    ax.set_xticks(range(3), labels)
    ax.set_xlim(-0.25, 2.75)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Trained on 2006 loans only", loc="left")
    return save(fig, "fig3_freddie_out_of_time")


# ------------------------------------------------------------------ 4. Bitcoin repeated splits
def fig_bitcoin():
    r = _csv("bitcoin_fcg_results.csv")
    rows = [("Baseline: FG goodness", "single", "FG goodness"), ("Baseline: REV2 goodness", "single", "REV2 goodness"),
            ("Baseline: GBM on FG + REV2 scores", "single", "GBM on FG + REV2"), ("GTS only", "single", "GTS only"),
            ("FRS only", "single", "FRS only"), ("ATS + FRS", "grid", "ATS + FRS"),
            ("FCG (observed trust)", "grid", "FCG, observed trust"), ("FCG = ATS + GTS + FRS", "grid", "FCG-Net")]
    fig, axes = plt.subplots(2, 2, figsize=(TWO_COL, 5.0), sharey=True)
    for i, lab in enumerate(["future", "rev2"]):
        for j, ds in enumerate(["alpha", "otc"]):
            ax = axes[i, j]
            d = r[(r.dataset == ds) & (r.label == lab)]
            yy = np.arange(len(rows))[::-1]
            for y_, (sc, m, name) in zip(yy, rows):
                q = d[(d.score == sc) & (d.method == m)].iloc[0]
                col = BLUE if name == "FCG-Net" else (GREY if sc.startswith("Baseline") else TEXT2)
                ax.errorbar(q.auc, y_, xerr=[[q.auc - q.auc_low], [q.auc_high - q.auc]], fmt="o", color=col,
                            ecolor=col, elinewidth=1.5, capsize=2.5, markersize=6)
            ax.set_yticks(yy, [x[2] for x in rows])
            ax.set_title(f"{'OTC' if ds == 'otc' else 'Alpha'}, "
                         f"{'future label' if lab == 'future' else 'REV2 label'}", loc="left")
            ax.grid(axis="y", visible=False)
    fig.supxlabel("ROC-AUC (mean and 95% range over 200 splits)", fontsize=10, y=0.01)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    return save(fig, "fig4_bitcoin_repeated_splits")


# ------------------------------------------------------------------ 5. Trust Completion RMSE
def fig_trust_completion():
    r = _csv("bitcoin_trust_completion_results.csv")
    groups = [("target with 1-4 training ratings", "1-4 ratings"), ("target with 5+ training ratings", "5+ ratings"),
              ("all", "All")]
    models = [("User mean", GREY, "s", "User mean"), ("Bias prior only", ORANGE, "^", "Bias prior"),
              ("Trust Completion blended", BLUE, "o", "Trust Completion")]
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.7))
    w = 0.22
    for ax, ds in zip(axes, ["alpha", "otc"]):
        d = r[r.dataset == ds]
        for k, (m, col, mk, lab) in enumerate(models):
            v = [float(d[(d.group == g) & d.model.str.startswith(m)].rmse.iloc[0]) for g, _ in groups]
            ax.scatter(np.arange(3) + (k - 1) * w, v, color=col, marker=mk, s=55, zorder=3, label=lab)
        ax.set_xticks(range(3), [g[1] for g in groups])
        ax.set_xlim(-0.5, 2.5)
        ax.set_xlabel("Training ratings the user received")
        ax.set_ylabel("Test RMSE (lower = better)")
        ax.set_title(f"Bitcoin {'OTC' if ds == 'otc' else 'Alpha'}", loc="left")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3)
    return save(fig, "fig5_trust_completion_rmse")


def fig_trust_sparsity():
    """Test RMSE for users with 1-4 training ratings when only part of the training ratings is kept."""
    models = [("User mean", GREY, "s", "User mean"), ("Training mean", YELLOW, "D", "Training mean"),
              ("Bias prior only", ORANGE, "^", "Bias prior"), ("Trust Completion", BLUE, "o", "Trust Completion")]
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.7))
    for ax, ds in zip(axes, ["alpha", "otc"]):
        r = _csv(f"sparsity_{ds}.csv")
        r = r[r.group == "target with 1-4 training ratings"]
        for m, col, mk, lab in models:
            g = r[r.model == m].groupby("fraction").rmse.agg(["mean", "std"]).fillna(0)
            ax.errorbar(g.index * 100, g["mean"], yerr=g["std"], color=col, marker=mk, ms=6, lw=1.6,
                        capsize=2, label=lab, zorder=3 if m == "Trust Completion" else 2)
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
        ax.minorticks_off()
        ax.set_xlabel("Training ratings kept")
        ax.set_ylabel("Test RMSE, users with 1-4 ratings")
        ax.set_title(f"Bitcoin {'OTC' if ds == 'otc' else 'Alpha'}", loc="left")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4)
    return save(fig, "fig12_trust_sparsity")


# ------------------------------------------------------------------ 6. Fairness
def fig_fairness():
    f = _csv("partB_fairness.csv")
    m = _csv("partB_fairness_mitigation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 3.0), gridspec_kw={"width_ratios": [2.5, 1]})
    groups = ["existing", "NTC", "women", "men", "age < 30", "age 30-50", "age 50+"]
    w = 0.36
    for k, (sc, col, lab) in enumerate([("FCS / ATS", ORANGE, "FCS / ATS"), ("FCG (stacked)", BLUE, "FCG-Net")]):
        v = f[f.score == sc].set_index("group").loc[groups].approval_rate.values
        axes[0].bar(np.arange(len(groups)) + (k - 0.5) * w, v, width=w, color=col, edgecolor="white", linewidth=1, label=lab)
    nice = {"existing": "Existing", "NTC": "NTC", "women": "Women", "men": "Men",
            "age < 30": "Age\n<30", "age 30-50": "Age\n30-50", "age 50+": "Age\n50+"}
    axes[0].set_xticks(range(len(groups)), [nice[g] for g in groups])
    axes[0].tick_params(axis="x", labelsize=9)
    axes[0].set_ylabel("Approval rate")
    axes[0].set_ylim(0, 1.0)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_title("By group (reject riskiest 20%)", loc="left", pad=24)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ag = ["age < 30", "age 30-50", "age 50+"]
    for k, (rule, col, lab) in enumerate([("one cut", GREY, "One cut for all"), ("equal opportunity", BLUE, "Equal opp.")]):
        v = m[m.rule == rule].set_index("group").loc[ag].approval_rate.values
        axes[1].bar(np.arange(3) + (k - 0.5) * w, v, width=w, color=col, edgecolor="white", linewidth=1, label=lab)
    axes[1].set_xticks(range(3), [nice[g] for g in ag])
    axes[1].set_ylim(0, 1.0)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[1].set_title("Age gap fix (FCG-Net)", loc="left", pad=24)
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=0.8)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "fig6_fairness")


# ------------------------------------------------------------------ 7. Sensitivity
def fig_sensitivity():
    h = _csv("partB_sensitivity_homecredit_weights.csv")
    files = os.path.exists(out_path("partB_sensitivity_trust_completion.csv"))
    fig, axes = plt.subplots(1, 2 if files else 1, figsize=(TWO_COL if files else ONE_COL, 2.8), squeeze=False)
    ax = axes[0, 0]
    ax.plot(h.credit_weight, h.roc_auc, color=BLUE, marker="o")
    c = h[h.chosen]
    ax.scatter(c.credit_weight, c.roc_auc, s=70, facecolor="none", edgecolor=TEXT, zorder=3)
    ax.annotate("chosen on\nvalidation", (c.credit_weight.iloc[0], c.roc_auc.iloc[0]), xytext=(0.22, c.roc_auc.iloc[0] - 0.04),
                fontsize=9.5, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.9))
    ax.set_xlabel("Weight of the credit part")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("FCG weight (Home Credit)", loc="left")
    if files:
        t = _csv("partB_sensitivity_trust_completion.csv")
        ax = axes[0, 1]
        lab = [f"{a:g}\n{b:g}" for a, b in zip(t.lambda_n, t.lambda_g)]
        ax.scatter(range(len(t)), t.test_rmse_sparse, color=BLUE, s=55, zorder=3, label="Trust Completion")
        ax.axhline(t.prior_rmse_sparse.iloc[0], color=ORANGE, linewidth=1.5, linestyle="--", label="Bias prior")
        ax.set_xticks(range(len(t)), lab)
        ax.set_xlabel(r"Setting ($\lambda_*$ top, $\lambda_G$ bottom)")
        ax.set_ylabel("Test RMSE\n(users with 1-4 ratings)")
        ax.set_ylim(min(t.test_rmse_sparse.min(), t.prior_rmse_sparse.min()) * 0.985, t.prior_rmse_sparse.max() * 1.008)
        ax.set_title("Trust Completion settings (Alpha)", loc="left")
        ax.legend(loc="lower center", ncol=2)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "fig7_sensitivity")


# ------------------------------------------------------------------ 8. FRS importance
def fig_importance(top=12):
    i = _csv("partB_frs_importance.csv").head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(ONE_COL, 0.24 * top + 0.8))
    ax.barh(range(len(i)), i.ap_drop, xerr=i.sd, color=BLUE, height=0.6, error_kw=dict(ecolor=TEXT2, lw=0.8))
    ax.set_yticks(range(len(i)), i.feature.str.replace("_", " "))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.set_xlabel("Drop in test AP when shuffled")
    ax.set_title("FRS feature importance (Home Credit)", loc="left")
    ax.grid(axis="y", visible=False)
    return save(fig, "fig8_frs_importance")


# ------------------------------------------------------------------ 9. Calibration
def fig_calibration(bins=10):
    sets = []
    hc = _csv("homecredit_scores.csv")
    hc = hc[hc.split == "test"]
    sets.append(("Home Credit", hc.default.values, 1 - hc.fcg_stacked.values))
    lc = _csv("lendingclub_scores.csv")
    lc = lc[lc.split == "test"]
    sets.append(("Lending Club", lc.default.values, 1 - lc.fcg_stacked.values))
    if os.path.exists(out_path("freddie_scores.csv")):
        fm = _csv("freddie_scores.csv")
        for s_ in ["test_2007", "test_2008"]:
            f = fm[fm.split == s_]
            sets.append((f"Freddie Mac {s_[-4:]}", f.default.values, 1 - f.fcg_stacked.values))
    fig, ax = plt.subplots(figsize=(ONE_COL, 3.1))
    top = 0
    for k, (name, y, p) in enumerate(sets):
        order = np.argsort(p)
        mp = [p[idx].mean() for idx in np.array_split(order, bins)]
        mo = [y[idx].mean() for idx in np.array_split(order, bins)]
        top = max(top, max(mp), max(mo))
        ax.plot(mp, mo, color=SERIES[k], marker=MARKERS[k], markersize=5, linewidth=1.8, label=name)
    ax.plot([0, top * 1.05], [0, top * 1.05], color=GREY, linestyle="--", linewidth=1.2, label="Perfect calibration")
    ax.set_xlabel("Mean predicted PD (10 bins)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration of the stacked FCG PD", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    return save(fig, "fig9_calibration")


def all_figures():
    out = {}
    for f in [fig_summary_auc, fig_network_ablation, fig_freddie, fig_bitcoin, fig_trust_completion,
              fig_fairness, fig_sensitivity, fig_importance, fig_calibration, fig_cna_example, fig_network_example]:
        try:
            out[f.__name__] = f()
        except FileNotFoundError as e:
            out[f.__name__] = f"skipped: {e.filename} not found (run the notebook that writes it)"
    return out


# ------------------------------------------------------------------ 10. Real network example (DGraphFin)
def fig_network_example(n_nodes=450, seed=7, max_nbrs=12):
    """A real neighbourhood from DGraphFin: grow outward (breadth-first) from a fraud user until
    about n_nodes users are collected, then draw that subgraph. Colour = label."""
    import networkx as nx
    from collections import deque
    from . import dgraph
    X, y, A, split, E = dgraph.load_dgraph()
    B = A.tocsr()
    deg = np.diff(B.indptr)
    rng = np.random.RandomState(seed)
    cand = np.where((y == 1) & (deg >= 4) & (deg <= 12))[0]
    best = None
    for start in rng.choice(cand, 60, replace=False):
        seen, q = {start}, deque([start])
        while q and len(seen) < n_nodes:
            v = q.popleft()
            nb = B.indices[B.indptr[v]:B.indptr[v + 1]]
            if len(nb) > max_nbrs:
                nb = rng.choice(nb, max_nbrs, replace=False)
            for w in nb:
                if w not in seen and len(seen) < n_nodes:
                    seen.add(w)
                    q.append(w)
        nodes = np.array(sorted(seen))
        n_f = int((y[nodes] == 1).sum())
        if len(nodes) >= n_nodes * 0.9 and (best is None or n_f > best[1]) and n_f <= 0.15 * len(nodes):
            best = (nodes, n_f, start)
    nodes, n_f, start = best
    sub = B[nodes][:, nodes]
    G = nx.from_scipy_sparse_array(sub)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    keep = sorted(G.nodes())
    G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    nodes = nodes[keep]
    pos = nx.kamada_kawai_layout(G)
    lab = y[nodes]
    fig, ax = plt.subplots(figsize=(ONE_COL, 3.4))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#bdbdbd", width=0.5)
    for val, col, size, name in [(-1, "#cfcfcf", 9, "Background"), (0, BLUE, 13, "Normal"),
                                 (1, "#ec4647", 30, "Fraud")]:
        idx = [i for i in range(len(nodes)) if lab[i] == val]
        nx.draw_networkx_nodes(G, pos, nodelist=idx, node_color=col, node_size=size, linewidths=0, ax=ax, label=name)
    ax.set_title(f"DGraphFin: {len(nodes)} users, {G.number_of_edges()} contact links", loc="left")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=9.5, markerscale=1.6)
    return save(fig, "fig10_network_example_dgraphfin")


# ------------------------------------------------------------------ 11. CNA features on one borrower
def fig_cna_example():
    """Worked example of the five network (CNA) features, computed with fcgnet.network.cna_features."""
    from matplotlib.patches import Circle, FancyBboxPatch
    from . import network as N
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 4), (2, 5), (4, 5), (4, 3), (3, 5)]
    A = N.graph_from_edges(np.array([a for a, b in edges]), np.array([b for a, b in edges]), 6)
    F = N.cna_features(A, fraud_train=np.array([0, 0, 1, 0, 0, 0.])).iloc[0]

    pos = {0: (0.0, 0.0), 1: (-0.95, 0.75), 2: (0.95, 0.75), 4: (-1.1, -0.45), 5: (1.1, -0.45), 3: (0.0, -0.95)}
    names = {0: "u", 1: "B1", 2: "B2", 3: "B3", 4: "B4", 5: "B5"}
    LIGHT_BLUE, LIGHT_GREEN, LIGHT_RED = "#b9d9f7", "#e3f1e4", "#f7c9c9"
    fig = plt.figure(figsize=(ONE_COL, 4.75))
    ax = fig.add_axes([0.0, 0.535, 0.68, 0.45])
    for a, b in edges:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color=TEXT if a == 0 else GREY, lw=1.6 if a == 0 else 1.0, zorder=1)
    for k, (x, y_) in pos.items():
        r = 0.36 if k == 0 else 0.25
        face = LIGHT_BLUE if k == 0 else (LIGHT_RED if k == 2 else ("white" if k == 5 else LIGHT_GREEN))
        edge = "#ec4647" if k == 2 else TEXT2
        ax.add_patch(Circle((x, y_), r, facecolor=face, edgecolor=edge, lw=1.2, ls="--" if k == 5 else "-", zorder=2))
        ax.text(x, y_, names[k], ha="center", va="center", fontsize=10, fontweight="bold", zorder=3)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.25, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Link = shared item or contact", fontsize=9.5, style="italic", fontweight="normal")
    lg = fig.add_axes([0.67, 0.60, 0.33, 0.32])
    lg.axis("off")
    for i, (face, edge, ls, txt) in enumerate([(LIGHT_BLUE, TEXT2, "-", "borrower u"), (LIGHT_GREEN, TEXT2, "-", "not fraud"),
                                                (LIGHT_RED, "#ec4647", "-", "fraud\n(training)"),
                                                ("white", TEXT2, "--", "no training\nlabel")]):
        lg.scatter([0.1], [0.85 - i * 0.24], s=150, facecolor=face, edgecolor=edge, linewidths=1.1,
                   linestyles="dashed" if ls == "--" else "solid", transform=lg.transAxes, clip_on=False)
        lg.text(0.25, 0.85 - i * 0.24, txt, va="center", fontsize=9, transform=lg.transAxes)
    boxes = [("Degree", "number of\nneighbours", f"{F.degree:.0f}"),
             ("Clustering", "2T / (d(d-1))\n= 12 / 20", f"{F.clustering:.2f}"),
             ("PageRank", "importance in\nthe network", f"{F.pagerank:.2f}"),
             ("Local density", "(T + d) / (d(d+1)/2)\n= 11 / 15", f"{F.density:.2f}")]
    for i, (title, desc, val) in enumerate(boxes):
        col, row = i % 2, i // 2
        bx = fig.add_axes([0.02 + col * 0.49, 0.35 - row * 0.172, 0.47, 0.168])
        bx.axis("off")
        bx.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor="#f3f6fb", edgecolor="#c5cfdc", transform=bx.transAxes))
        bx.text(0.5, 0.79, title, ha="center", va="center", fontsize=9, fontweight="bold", transform=bx.transAxes)
        bx.text(0.5, 0.48, desc, ha="center", va="center", fontsize=9, transform=bx.transAxes)
        bx.text(0.5, 0.17, val, ha="center", va="center", fontsize=10, fontweight="bold", color=BLUE, transform=bx.transAxes)
    bx = fig.add_axes([0.02, 0.0, 0.96, 0.168])
    bx.axis("off")
    bx.add_patch(FancyBboxPatch((0.01, 0.04), 0.98, 0.92, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor="#fdeeee", edgecolor="#e6a3a3", transform=bx.transAxes))
    bx.text(0.5, 0.78, "Neighbour fraud ratio (NFR)", ha="center", va="center", fontsize=9, fontweight="bold", transform=bx.transAxes)
    bx.text(0.5, 0.5, "training-fraud neighbours ÷ all neighbours", ha="center", va="center", fontsize=9,
            transform=bx.transAxes)
    bx.text(0.5, 0.2, f"1 / 5 = {F.nfr:.2f}   (B5: no label = not fraud)", ha="center", va="center",
            fontsize=9, fontweight="bold", color="#c0392b", transform=bx.transAxes)
    return save(fig, "fig11_cna_example")
