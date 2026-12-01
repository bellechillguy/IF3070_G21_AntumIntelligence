from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# palet (kategori: biru = legitimate / kelas 0, oranye = phishing / kelas 1)
COLOR_CLASS0 = "#257de0"
COLOR_CLASS1 = "#f47230"
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e5e5e5"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _codes(a: np.ndarray) -> np.ndarray:
    """Ubah nilai diskret (boleh NaN) menjadi kode integer 0..K-1; NaN jadi kategori sendiri."""
    a = np.asarray(a, dtype=float)
    a = np.where(np.isnan(a), np.nanmax(a) + 1 if np.any(~np.isnan(a)) else 0, a)
    _, inv = np.unique(a, return_inverse=True)
    return inv


def entropy(*cols: np.ndarray) -> float:
    """Entropi gabungan H(cols...) dalam bit."""
    codes = np.column_stack([_codes(c) for c in cols])
    _, counts = np.unique(codes, axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """I(X;Y) = H(X) + H(Y) - H(X,Y)."""
    return entropy(x) + entropy(y) - entropy(x, y)


def conditional_mutual_information(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> float:
    """I(X;Z|Y) = H(X,Y) + H(Z,Y) - H(X,Z,Y) - H(Y)."""
    return entropy(x, y) + entropy(z, y) - entropy(x, z, y) - entropy(y)


def feature_class_mi(X_disc: pd.DataFrame, y: Sequence) -> pd.Series:
    """MI setiap fitur terhadap kelas, diurutkan menurun."""
    y = np.asarray(y)
    return pd.Series({c: mutual_information(X_disc[c].to_numpy(), y) for c in X_disc.columns}
                     ).sort_values(ascending=False)


def pairwise_cmi(X_disc: pd.DataFrame, y: Sequence, features: Sequence[str]) -> pd.DataFrame:
    """Matriks I(X_i ; X_j | Y) untuk fitur-fitur terpilih."""
    y = np.asarray(y)
    feats = list(features)
    M = pd.DataFrame(0.0, index=feats, columns=feats)
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            v = conditional_mutual_information(X_disc[a].to_numpy(), X_disc[b].to_numpy(), y)
            M.loc[a, b] = M.loc[b, a] = v
    return M


def plot_naive_bayes_graph(X_disc: pd.DataFrame, y: Sequence, top_n: int = 15,
                           cmi_top_k: int = 8, class_name: str = "target",
                           features: Optional[Sequence[str]] = None,
                           title: Optional[str] = None, path: Optional[str] = None,
                           ax=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    mi_all = feature_class_mi(X_disc, y)
    feats = list(features) if features is not None else list(mi_all.index[:top_n])
    mi = mi_all.loc[feats].sort_values(ascending=False)
    feats = list(mi.index)

    cmi_edges: List[tuple] = []
    if cmi_top_k and len(feats) > 1:
        M = pairwise_cmi(X_disc, y, feats)
        pairs = [(a, b, M.loc[a, b]) for i, a in enumerate(feats) for b in feats[i + 1:]]
        cmi_edges = sorted(pairs, key=lambda t: -t[2])[:cmi_top_k]

    n = len(feats)
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    pos: Dict[str, np.ndarray] = {f: np.array([np.cos(t), np.sin(t)]) for f, t in zip(feats, angles)}
    pos[class_name] = np.array([0.0, 0.0])

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(12, 12))
    else:
        fig = ax.figure
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE[1:])
    norm = Normalize(vmin=0, vmax=float(mi.max()) if mi.max() > 0 else 1.0)

    # sisi antarfitur (CMI) - di belakang
    if cmi_edges:
        cmax = max(c for _, _, c in cmi_edges) or 1.0
        for a, b, c in cmi_edges:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            ax.plot([x1, x2], [y1, y2], linestyle=(0, (4, 3)), color=COLOR_CLASS1,
                    linewidth=1.0 + 3.0 * c / cmax, alpha=0.75, zorder=1)

    # sisi kelas -> fitur (MI), dengan panah
    for f in feats:
        p = pos[f]
        start, end = p * 0.13, p * 0.93
        ax.annotate("", xy=end, xytext=start, zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=cmap(norm(mi[f])),
                                    lw=1.0 + 6.0 * mi[f] / norm.vmax, mutation_scale=14,
                                    shrinkA=0, shrinkB=0))

    # node
    ax.scatter(*pos[class_name], s=5200, color=COLOR_TEXT, zorder=3, edgecolors="white", linewidths=2)
    ax.text(*pos[class_name], class_name, color="white", ha="center", va="center",
            fontsize=13, fontweight="bold", zorder=4)
    for f in feats:
        x, yv = pos[f]
        ax.scatter(x, yv, s=420, color=cmap(norm(mi[f])), zorder=3, edgecolors="white", linewidths=2)
        ha = "left" if x > 0.05 else ("right" if x < -0.05 else "center")
        va = "bottom" if yv > 0.95 else ("top" if yv < -0.95 else "center")
        off = np.array([0.07 if ha == "left" else (-0.07 if ha == "right" else 0.0),
                        0.07 if va == "bottom" else (-0.07 if va == "top" else 0.0)])
        ax.text(x + off[0], yv + off[1], f"{f}\nMI={mi[f]:.3f}", ha=ha, va=va,
                fontsize=9.5, color=COLOR_TEXT, zorder=4)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, shrink=0.6)
    cb.set_label("Mutual Information I(fitur ; kelas) [bit]", color=COLOR_MUTED)
    cb.outline.set_visible(False)

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=SEQ_BLUE[4], lw=3, label="kelas → fitur (asumsi NB, tebal ∝ MI)")]
    if cmi_edges:
        handles.append(Line2D([0], [0], color=COLOR_CLASS1, lw=2, linestyle=(0, (4, 3)),
                              label=f"fitur – fitur: {len(cmi_edges)} CMI terbesar\n(dependensi yang diabaikan NB)"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, -0.06), frameon=False,
              fontsize=10, labelcolor=COLOR_TEXT)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or f"Graf Naive Bayes: hubungan {n} fitur dengan variabel kelas",
                 fontsize=15, color=COLOR_TEXT, loc="left", pad=12)
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig, {"mi": mi, "cmi_edges": cmi_edges}


def plot_class_conditional(model, feature: str, ax=None, class_labels=("legitimate (0)", "phishing (1)")):
    """Bar P(bin | kelas) untuk satu fitur kategorikal hasil fit NaiveBayes from scratch."""
    import matplotlib.pyplot as plt
    names = model.feature_names_in_
    j = names.index(feature)
    k = int(np.flatnonzero(model.cat_idx_ == j)[0])
    cats = model.categories_[k]
    P = np.exp(model.feature_log_prob_[k])
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(cats.size)
    w = 0.4
    for c, (color, lab) in enumerate(zip([COLOR_CLASS0, COLOR_CLASS1], class_labels)):
        ax.bar(x + (c - 0.5) * w, P[c], width=w - 0.04, color=color, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) if float(v).is_integer() else f"{v:g}" for v in cats], fontsize=8)
    ax.set_xlabel(f"bin {feature}", color=COLOR_MUTED)
    ax.set_ylabel("P(bin | kelas)", color=COLOR_MUTED)
    ax.set_title(feature, loc="left", color=COLOR_TEXT)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    return ax


def _style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(COLOR_GRID)
    ax.tick_params(colors=COLOR_MUTED)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
