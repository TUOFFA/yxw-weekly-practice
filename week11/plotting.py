"""在共享坐标范围内绘制四幅决策边界图。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from data import ROW

BLUE = "#236192"
ORANGE = "#b75e27"
DARK = "#202b38"
TEAL = "#087f72"
GRAY = "#8b95a1"
REGIONS = ("#e7f1fa", "#fbeddf")


def new_axes():
    figure, ax = plt.subplots(figsize=(8.4, 5.8))
    figure.subplots_adjust(left=0.10, right=0.69, bottom=0.09, top=0.95)
    return ax


def save_plot(ax, gx, gy, data, title, legend_items, path):
    for label, color, marker in [(0, BLUE, "o"), (1, ORANGE, "^")]:
        points = data.scaled[data.val[data.y[data.val] == label]]
        ax.scatter(
            *points.T, c=color, marker=marker, s=42,
            edgecolors="white", linewidths=0.65, label=f"Validation: class {label}",
            zorder=4,
        )
    ax.scatter(
        *data.scaled[ROW], facecolors="none", edgecolors=DARK,
        s=145, marker="s", linewidths=1.45, label=f"Row {ROW}", zorder=5,
    )
    ax.set(
        title=title, xlabel="Alcohol (standardized)", ylabel="Proline (standardized)",
        xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#e0e5eb", linewidth=0.7)
    ax.set_axisbelow(True)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + legend_items, loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)


def draw_boundaries(output: Path, data, grid_parts, logistic, positive_col, linear, rbf, knn):
    gx, gy, grid = grid_parts
    probabilities = logistic.predict_proba(grid)[:, positive_col].reshape(gx.shape)

    ax = new_axes()
    ax.contour(gx, gy, probabilities, levels=[0.3, 0.5], colors=[TEAL, DARK], linewidths=2)
    save_plot(ax, gx, gy, data, "Logistic regression", [
        Line2D([], [], color=TEAL, label="P(class 1) = 0.30"),
        Line2D([], [], color=DARK, label="P(class 1) = 0.50"),
    ], output / "logistic_boundary.png")

    ax = new_axes()
    scores = linear.decision_function(grid).reshape(gx.shape)
    ax.contour(gx, gy, probabilities, levels=[0.5], colors=[GRAY], linewidths=1.3)
    ax.contour(
        gx, gy, scores, levels=[-1, 0, 1], colors=[TEAL, DARK, TEAL],
        linestyles=["--", "-", "--"], linewidths=[1.4, 2, 1.4],
    )
    ax.scatter(
        *linear.support_vectors_.T, facecolors="none", edgecolors=TEAL,
        s=67, linewidths=1, label="Training support vectors", zorder=3,
    )
    save_plot(ax, gx, gy, data, "Linear SVM", [
        Line2D([], [], color=DARK, label="Score = 0"),
        Line2D([], [], color=TEAL, linestyle="--", label="Score = −1 or +1"),
        Line2D([], [], color=GRAY, label="Logistic P(class 1) = 0.50"),
    ], output / "svm_linear_boundary.png")

    ax = new_axes()
    scores = rbf.decision_function(grid).reshape(gx.shape)
    ax.contourf(gx, gy, scores, levels=[scores.min(), 0, scores.max()], colors=REGIONS)
    ax.contour(gx, gy, scores, levels=[0], colors=[DARK], linewidths=2)
    save_plot(ax, gx, gy, data, "RBF SVM", [
        Line2D([], [], color=DARK, label="Score = 0"),
        Patch(color=REGIONS[0], label="Score < 0: class 0"),
        Patch(color=REGIONS[1], label="Score > 0: class 1"),
    ], output / "svm_rbf_boundary.png")

    ax = new_axes()
    classes = knn.predict(grid).reshape(gx.shape)
    ax.contourf(gx, gy, classes, levels=[-0.5, 0.5, 1.5], colors=REGIONS)
    ax.contour(gx, gy, classes, levels=[0.5], colors=[DARK], linewidths=1.25)
    save_plot(ax, gx, gy, data, "KNN (standardized, k = 7)", [
        Patch(color=REGIONS[0], label="Predicted class 0"),
        Patch(color=REGIONS[1], label="Predicted class 1"),
    ], output / "knn_boundary.png")
