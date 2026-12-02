"""三个实践共用的 Wine 数据、原始行号和绘图坐标。"""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
ROW = 107


@dataclass
class WineData:
    raw: np.ndarray
    scaled: np.ndarray
    y: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    scaler: StandardScaler


def load_data() -> WineData:
    wine = load_wine()
    columns = [wine.feature_names.index(name) for name in ("alcohol", "proline")]
    raw = wine.data[:, columns]
    y = (wine.target == 2).astype(int)
    rows = np.flatnonzero(wine.target != 0)

    train, rest = train_test_split(
        rows, test_size=0.4, random_state=RANDOM_STATE, stratify=y[rows]
    )
    val, test = train_test_split(
        rest, test_size=0.5, random_state=RANDOM_STATE, stratify=y[rest]
    )
    scaler = StandardScaler().fit(raw[train])
    return WineData(raw, scaler.transform(raw), y, train, val, test, scaler)


def make_grid(data: WineData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shown = data.scaled[np.r_[data.train, data.val]]
    lo, hi = shown.min(axis=0) - 0.3, shown.max(axis=0) + 0.3
    gx, gy = np.meshgrid(
        np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200)
    )
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    return gx, gy, grid
