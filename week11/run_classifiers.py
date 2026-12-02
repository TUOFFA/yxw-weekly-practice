"""从 main() 开始读，按逻辑回归、SVM、KNN 的顺序运行三项实践。"""

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from data import ROW, WineData, load_data, make_grid
from plotting import draw_boundaries

OUTPUT = Path(__file__).resolve().parent / "results"
THRESHOLDS = (0.5, 0.3)
KNN_SETTINGS = {"weights": "uniform", "metric": "euclidean"}


def practice_logistic(
    data: WineData, predictions: dict[str, np.ndarray], notes: list[str]
) -> tuple[LogisticRegression, int]:
    """实践一：训练一次，比较两个概率阈值给出的预测。"""
    x = data.scaled
    logistic = LogisticRegression(max_iter=1000).fit(x[data.train], data.y[data.train])

    # predict_proba 的列顺序跟 classes_ 一致，先找到类别 1 对应的列。
    positive_col = int(np.flatnonzero(logistic.classes_ == 1)[0])
    # 双层括号保留「一行、两列」的形状，模型收到的是一条样本。
    score = logistic.decision_function(x[[ROW]])[0]
    manual_prob = 1 / (1 + np.exp(-score))
    row_prob = logistic.predict_proba(x[[ROW]])[0, positive_col]
    notes.extend([
        "\nLogistic regression",
        f"classes_={logistic.classes_.tolist()}, positive column (zero-based)={positive_col}",
        f"score={score:.6f}, sigmoid={manual_prob:.6f}, predict_proba={row_prob:.6f}",
    ])

    # 验证集概率只算一次。换阈值只会改变最后给出的类别。
    val_prob = logistic.predict_proba(x[data.val])[:, positive_col]
    for threshold in THRESHOLDS:
        predictions[f"logistic_p{threshold:.1f}"] = val_prob >= threshold
    return logistic, positive_col


def practice_svm(
    data: WineData, predictions: dict[str, np.ndarray], notes: list[str]
) -> tuple[SVC, SVC]:
    """实践二：用相同训练数据比较直线边界和 RBF 边界。"""
    x, y = data.scaled, data.y
    train, val = data.train, data.val
    # 让两个模型使用相同的训练数据和 C，观察换核带来的变化。
    linear = SVC(kernel="linear", C=1.0).fit(x[train], y[train])
    rbf = SVC(kernel="rbf", C=1.0, gamma=0.5).fit(x[train], y[train])
    linear_pred = linear.predict(x[val])
    rbf_pred = rbf.predict(x[val])
    predictions["svm_linear"] = linear_pred
    predictions["svm_rbf"] = rbf_pred

    # 分数的正负告诉我们样本在分界线的哪一侧。
    notes.append("\nSVM")
    for name, model in [("linear", linear), ("rbf", rbf)]:
        svm_score = model.decision_function(x[[ROW]])[0]
        notes.append(f"{name}: row {ROW} decision score={svm_score:.6f}")
    notes.append("Validation rows whose predicted class changes (linear -> rbf):")
    for row, before, after in zip(val, linear_pred, rbf_pred):
        if before != after:
            notes.append(f"row {row}: actual={y[row]}, {before} -> {after}")
    return linear, rbf


def neighbor_lines(model: KNeighborsClassifier, features: np.ndarray, data: WineData) -> list[str]:
    """列出第 107 行的邻居、距离和票数。"""
    distances, positions = model.kneighbors(features[[ROW]])
    # kneighbors 返回邻居在训练数组里的位置，用 train 换回 Wine 原始行号。
    neighbors = data.train[positions[0]]
    votes = np.bincount(data.y[neighbors], minlength=2)
    return [
        "rank original_row label distance",
        *[
            f"{rank:>4} {row:>12} {data.y[row]:>5} {distance:>10.6f}"
            for rank, (row, distance) in enumerate(zip(neighbors, distances[0]), start=1)
        ],
        f"Votes (0:1) = {votes[0]}:{votes[1]}",
    ]


def practice_knn(
    data: WineData, predictions: dict[str, np.ndarray], notes: list[str]
) -> dict[str, tuple[KNeighborsClassifier, np.ndarray]]:
    """实践三：先比较特征尺度，再比较邻居数。"""
    x, raw, y = data.scaled, data.raw, data.y
    train = data.train
    # 两个 k=7 模型用同一批训练样本和标签，分别用原始值和标准化值算距离。
    knn_raw7 = KNeighborsClassifier(n_neighbors=7, **KNN_SETTINGS).fit(raw[train], y[train])
    knn_scaled7 = KNeighborsClassifier(n_neighbors=7, **KNN_SETTINGS).fit(x[train], y[train])

    # 保持标准化特征和欧氏距离，再把七人投票改成最近一个邻居投票。
    knn_scaled1 = KNeighborsClassifier(n_neighbors=1, **KNN_SETTINGS).fit(x[train], y[train])
    knn_cases = {
        "knn_raw_k7": (knn_raw7, raw),
        "knn_scaled_k7": (knn_scaled7, x),
        "knn_scaled_k1": (knn_scaled1, x),
    }
    for name, (model, features) in knn_cases.items():
        # 查询时沿用各模型训练时的尺度。
        predictions[name] = model.predict(features[data.val])
        notes.extend([f"\n{name}, neighbors of row {ROW}", *neighbor_lines(model, features, data)])
    return knn_cases


def metrics(config: str, split: str, actual: np.ndarray, predicted: np.ndarray) -> dict:
    """核对预测与真实标签，记录误报、漏报和正类 F1。"""
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "configuration": config, "split": split,
        "f1_class_1": f1_score(actual, predicted, pos_label=1),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def save_metrics(rows: list[dict]) -> None:
    with (OUTPUT / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    # 三个实践共用同一份划分。load_data 只用训练集计算标准化所需的均值和标准差。
    data = load_data()
    x, y = data.scaled, data.y
    train, val, test = data.train, data.val, data.test
    OUTPUT.mkdir(exist_ok=True)
    notes = [
        f"Split sizes (train/validation/test): {len(train)}/{len(val)}/{len(test)}",
        f"Training mean: {data.scaler.mean_}", f"Training std:  {data.scaler.scale_}",
        f"Original row {ROW}: actual={y[ROW]}, raw={data.raw[ROW]}, standardized={x[ROW]}",
    ]
    predictions = {}

    # 每个实践把验证集预测存进 predictions，把样本观察写进 notes。
    logistic, positive_col = practice_logistic(data, predictions, notes)
    linear, rbf = practice_svm(data, predictions, notes)
    knn_cases = practice_knn(data, predictions, notes)

    # 预测数组按验证集顺序排列，先找出原始第 107 行在验证集里的位置。
    row_in_val = int(np.flatnonzero(val == ROW)[0])
    val_metrics = [metrics(name, "validation", y[val], pred) for name, pred in predictions.items()]
    notes.append(f"\nValidation: prediction for row {ROW}, confusion matrix, and positive-class F1")
    for result in val_metrics:
        name = result["configuration"]
        pred = int(predictions[name][row_in_val])
        notes.append(
            f"{name:<15} prediction={pred}, TN={result['tn']}, FP={result['fp']}, "
            f"FN={result['fn']}, TP={result['tp']}, F1={result['f1_class_1']:.6f}"
        )

    # 按验证 F1 选型，平分时保留最先出现的配置。选定后才在测试集上预测。
    best = max(val_metrics, key=lambda result: result["f1_class_1"])["configuration"]
    if best.startswith("logistic_"):
        threshold = float(best.split("_p")[1])
        test_pred = logistic.predict_proba(x[test])[:, positive_col] >= threshold
    elif best == "svm_linear":
        test_pred = linear.predict(x[test])
    elif best == "svm_rbf":
        test_pred = rbf.predict(x[test])
    else:
        model, features = knn_cases[best]
        test_pred = model.predict(features[test])

    test_metrics = metrics(best, "test", y[test], test_pred)
    notes.append(f"\nFinal test: {best}, F1={test_metrics['f1_class_1']:.6f}")
    save_metrics([*val_metrics, test_metrics])

    # 四张图用同一张标准化坐标网格，可以直接对照边界。
    knn_scaled7, _ = knn_cases["knn_scaled_k7"]
    draw_boundaries(
        OUTPUT, data, make_grid(data), logistic, positive_col, linear, rbf, knn_scaled7
    )
    report = "\n".join(notes)
    (OUTPUT / "run_summary.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
