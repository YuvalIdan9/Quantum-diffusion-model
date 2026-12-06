
import numpy as np
import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt


def print_sequance(vec1, vec2, ax=None, title=None):
    """Plot Bloch vectors (target vs prediction). If ax is provided, plot on it and do not show."""
    vec1 = vec1.detach().cpu().numpy()
    vec2 = vec2.detach().cpu().numpy()
    set1 = []
    set2 = []

    for i in range(vec1.shape[0]):
        set1.append(vec1[i, :])
        set2.append(vec2[i, :])

    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 24)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))

    if ax is None:
        fig = plt.figure(figsize=(8, 7), facecolor='#fafafa')
        ax = fig.add_subplot(111, projection='3d', facecolor='#f0f4f8')
        show = True
    else:
        ax.set_facecolor('#f0f4f8')
        show = False

    ax.plot_wireframe(x, y, z, color='#94a3b8', alpha=0.4, linewidth=0.6)

    for vector in set1:
        ax.quiver(0, 0, 0, vector[0], vector[1], vector[2],
                  color='#2563eb', arrow_length_ratio=0.12, linewidth=2)

    for vector in set2:
        ax.quiver(0, 0, 0, vector[0], vector[1], vector[2],
                  color='#dc2626', arrow_length_ratio=0.12, linewidth=2)

    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    ax.set_zlim([-1.5, 1.5])
    ax.set_box_aspect([1, 1, 1])

    ax.set_xlabel(r"$\langle\sigma_x\rangle$", fontsize=9, fontweight='500')
    ax.set_ylabel(r"$\langle\sigma_y\rangle$", fontsize=9, fontweight='500')
    ax.set_zlabel(r"$\langle\sigma_z\rangle$", fontsize=9, fontweight='500')

    ax.set_title(title or "Target (blue) vs prediction (red)", fontsize=10, fontweight='600', pad=8)
    if show:
        plt.tight_layout()
        plt.show()