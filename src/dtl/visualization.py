import matplotlib.pyplot as plt


def draw_tree(model, feature_names, top_n, path):
    if top_n is not None and (not isinstance(top_n, int) or top_n < 0):
        raise ValueError('top_n must be a nonnegative integer or None')
    names = model.feature_names_ if feature_names is None else list(feature_names)
    if len(names) != len(model.feature_types_):
        raise ValueError('one name required for each feature')

    # Ambil maksimal top_n cabang mulai dari root (BFS)
    nodes = [(model.root_, 0)]
    edges = []
    visible = [[]]
    for parent, (node, depth) in enumerate(nodes):
        for key, child in node.children.items():
            if top_n is not None and len(edges) >= top_n:
                break
            if node.threshold is None:
                mapping = model.categories_[node.feature]
                label = str(next(value for value, code in mapping.items() if code == key))
            else:
                op = '≤' if key == 0 else '>'
                label = f'{op} {node.threshold:.5g}'
            index = len(nodes)
            visible[parent].append(index)
            visible.append([])
            nodes.append((child, depth + 1))
            edges.append((parent, index, label))

    # Atur posisi node agar parent berada di tengah children-nya
    positions = {}
    next_y = 0

    def position(index):
        nonlocal next_y
        if visible[index]:
            ys = [position(child) for child in visible[index]]
            y = (ys[0] + ys[-1]) / 2
        else:
            y = next_y
            next_y += 1
        positions[index] = (nodes[index][1], y)
        return y

    position(0)
    depth = max(level for _, level in nodes)
    fig, ax = plt.subplots(figsize=(3.2 * (depth + 1), max(2, next_y * 0.75)))
    for parent, child, label in edges:
        x1, y1 = positions[parent]
        x2, y2 = positions[child]
        ax.plot([x1, x2], [y1, y2], color='0.55', lw=1, zorder=1)
        ax.text(x1 + 0.55, y1 * 0.45 + y2 * 0.55, label, ha='center', va='center',
                fontsize=8, bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    for index, (node, _) in enumerate(nodes):
        if node.children:
            label = str(names[node.feature])
            # Tanda elipsis berarti masih ada cabang yang tidak ditampilkan
            if len(visible[index]) < len(node.children):
                label += ' …'
        else:
            label = f'Kelas {model.classes_[node.counts.argmax()]}'
            if len(model.classes_) == 2:
                prob = (node.counts[1] + model.smoothing) / (node.counts.sum() + 2 * model.smoothing)
                label = f'Kelas {model.classes_[int(prob >= model.decision_threshold)]}'
        ax.text(*positions[index], label, ha='center', va='center', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='0.3'))
    ax.set(xlim=(-0.5, depth + 0.5), ylim=(next_y - 0.5, -0.5))
    ax.axis('off')
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig
