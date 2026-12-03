import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


def _codes(a):
    # Ubah nilai diskret menjadi kode integer, NaN menjadi kategori tersendiri
    a = np.asarray(a, dtype=float)
    a = np.where(np.isnan(a), np.inf, a)
    return np.unique(a, return_inverse=True)[1]


def entropy(*cols):
    # Entropi gabungan H(cols...) dalam bit
    codes = np.column_stack([_codes(c) for c in cols])
    _, counts = np.unique(codes, axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def mutual_information(x, y):
    # I(X;Y) = H(X) + H(Y) - H(X,Y)
    return entropy(x) + entropy(y) - entropy(x, y)


def conditional_mutual_information(x, z, y):
    # I(X;Z|Y) = H(X,Y) + H(Z,Y) - H(X,Z,Y) - H(Y)
    return entropy(x, y) + entropy(z, y) - entropy(x, z, y) - entropy(y)


def feature_class_mi(X_disc, y):
    y = np.asarray(y)
    scores = {c: mutual_information(X_disc[c].to_numpy(), y) for c in X_disc.columns}
    return pd.Series(scores).sort_values(ascending=False)


def pairwise_cmi(X_disc, y, features):
    y = np.asarray(y)
    features = list(features)
    result = pd.DataFrame(0.0, index=features, columns=features)
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            value = conditional_mutual_information(X_disc[a].to_numpy(), X_disc[b].to_numpy(), y)
            result.loc[a, b] = result.loc[b, a] = value
    return result


def plot_naive_bayes_graph(X_disc, y, top_n=15, cmi_top_k=8, class_name='target',
                           features=None, title=None, path=None):
    # Graf Naive Bayes: panah kelas -> fitur, garis putus-putus untuk pasangan fitur
    # dengan conditional mutual information terbesar (dependensi yang diabaikan NB)
    mi_all = feature_class_mi(X_disc, y)
    features = list(features) if features is not None else list(mi_all.index[:top_n])
    mi = mi_all.loc[features].sort_values(ascending=False)
    features = list(mi.index)

    cmi_edges = []
    if cmi_top_k and len(features) > 1:
        matrix = pairwise_cmi(X_disc, y, features)
        pairs = [(a, b, matrix.loc[a, b]) for i, a in enumerate(features) for b in features[i + 1:]]
        cmi_edges = sorted(pairs, key=lambda pair: -pair[2])[:cmi_top_k]

    # Kelas di kiri, fitur berjajar di kanan dari MI terbesar ke terkecil
    n = len(features)
    ys = {f: n - 1 - i for i, f in enumerate(features)}
    fig, ax = plt.subplots(figsize=(9, max(3, 0.45 * n + 1)))
    ax.set(xlim=(-0.3, 2.6), ylim=(-0.8, n - 0.2))
    for f in features:
        ax.annotate('', xy=(0.97, ys[f]), xytext=(0.12, (n - 1) / 2),
                    arrowprops=dict(arrowstyle='->', color='0.4', lw=1))
    boxes = [ax.text(1, ys[f], f'{f} (MI={mi[f]:.3f})', ha='left', va='center', fontsize=9,
                     bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.3')) for f in features]
    ax.text(0, (n - 1) / 2, class_name, ha='center', va='center', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='0.3'))

    # Garis CMI digambar di sebelah kanan kotak fitur terpanjang
    fig.canvas.draw()
    to_data = ax.transData.inverted()
    ends = {f: to_data.transform(b.get_window_extent())[1][0] for f, b in zip(features, boxes)}
    right = max(ends.values()) + 0.05
    for f in {f for a, b, _ in cmi_edges for f in (a, b)}:
        ax.plot([ends[f], right], [ys[f], ys[f]], color='tab:red', ls=':', lw=0.8)
    for a, b, _ in cmi_edges:
        ax.annotate('', xy=(right, ys[b]), xytext=(right, ys[a]),
                    arrowprops=dict(arrowstyle='-', color='tab:red', ls='--', lw=1,
                                    connectionstyle='arc3,rad=-0.4'))

    handles = [Line2D([0], [0], color='0.4', label='kelas → fitur (asumsi Naive Bayes)')]
    if cmi_edges:
        handles.append(Line2D([0], [0], color='tab:red', ls='--',
                              label=f'{len(cmi_edges)} pasangan fitur dengan CMI terbesar'))
    ax.legend(handles=handles, loc='upper left', fontsize=9)
    ax.set_title(title or f'Graf Naive Bayes: {n} fitur dan variabel kelas')
    ax.axis('off')
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig, {'mi': mi, 'cmi_edges': cmi_edges}


def plot_class_conditional(model, feature, ax=None, class_labels=('legitimate (0)', 'phishing (1)')):
    # Bar P(bin | kelas) untuk satu fitur hasil fit CategoricalNaiveBayes
    j = model.feature_names_in_.index(feature)
    k = int(np.flatnonzero(model.cat_idx_ == j)[0])
    categories = model.categories_[k]
    prob = np.exp(model.feature_log_prob_[k])
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    x = np.arange(categories.size)
    for c, label in enumerate(class_labels):
        ax.bar(x + (c - 0.5) * 0.4, prob[c], width=0.4, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{v:g}' for v in categories], fontsize=7)
    ax.set(xlabel=f'bin {feature}', ylabel='P(bin | kelas)', title=feature)
    ax.legend(fontsize=8)
    return ax
