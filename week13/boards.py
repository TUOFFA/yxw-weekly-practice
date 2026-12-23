from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch
from torch.nn.functional import conv2d, max_pool2d

OUT = Path(__file__).resolve().parent / "results"


def responses():
    boards = torch.zeros(3, 1, 12, 12)
    boards[0, 0, 3, 2:5] = 1
    boards[1, 0, 8, 7:10] = 1
    boards[2, 0, 7:10, 8] = 1
    kernels = torch.zeros(2, 1, 3, 3)
    kernels[0, 0, 1, :] = 1
    kernels[1, 0, :, 1] = 1
    maps = conv2d(boards, kernels)
    local = max_pool2d(maps, 2, 2)
    peaks = maps.amax(dim=(2, 3))
    assert maps.shape == (3, 2, 10, 10) and local.shape == (3, 2, 5, 5)
    assert maps[0, 0, 2, 2:4].tolist() == [3, 2]
    assert local[0, 0, :2, :2].tolist() == [[0, 0], [2, 3]]
    assert peaks.tolist() == [[3, 1], [3, 1], [1, 3]]
    return boards[:, 0], maps, peaks


def main():
    OUT.mkdir(exist_ok=True)
    boards, maps, peaks = responses()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    fig, axes = plt.subplots(3, 3, figsize=(8, 8.8))
    colors = ListedColormap(["#f0f5f6", "#97d6ce", "#23988e", "#074c54"])
    for i, row in enumerate(axes):
        direction = ["横线", "竖线"][int(peaks[i].argmax())]
        for j, ax in enumerate(row):
            data = boards[i] if j == 0 else maps[i, j-1]
            if j == 0:
                ax.imshow(data, cmap=ListedColormap(["#172e44", "#ffad42"]))
                ax.set_title(f"灯牌 {'ABC'[i]}  ·  {direction}")
            else:
                ax.imshow(data, cmap=colors, vmin=0, vmax=3)
                ax.set_title(f"{'横竖'[j-1]}线核  /  最高 {int(peaks[i,j-1])}")
                for r, c in torch.nonzero(data).tolist():
                    ax.text(c, r, str(int(data[r,c])), ha="center", va="center",
                            color="white" if data[r,c] >= 2 else "#123a42")
            for k in range(1, len(data)):
                ax.axhline(k-.5, color="white", lw=.55, alpha=.55)
                ax.axvline(k-.5, color="white", lw=.55, alpha=.55)
            ax.axis("off")
    fig.subplots_adjust(top=.94, bottom=.10, hspace=.25, wspace=.08)
    fig.text(.5, .04, "每通道：原响应图有 10 × 10 个位置，局部池化保留 5 × 5 个区域，全局池化只留最高分。", ha="center")
    fig.savefig(OUT / "boards.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
