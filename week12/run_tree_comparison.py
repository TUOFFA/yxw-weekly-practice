"""用同一份 Wine 验证集比较深度 2 的决策树与梯度提升树。"""

from math import exp, isclose, log

import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURES = ["alcohol", "proline"]
RANDOM_STATE = 42
SAMPLE_ROW = 107
ROUNDS = (1, 5, 20)


def load_practice_data():
    """复现第十一周的分层划分，保留 Wine 原始行号和特征量纲。"""
    wine = load_wine()
    columns = [wine.feature_names.index(name) for name in FEATURES]
    X_raw = wine.data[:, columns]
    y = (wine.target == 2).astype(int)
    rows = np.flatnonzero(wine.target != 0)
    train, rest = train_test_split(
        rows, test_size=0.4, random_state=RANDOM_STATE, stratify=y[rows]
    )
    val, test = train_test_split(
        rest, test_size=0.5, random_state=RANDOM_STATE, stratify=y[rest]
    )
    return X_raw, y, train, val, test


def print_result(model, sample_position, probabilities, predictions, labels):
    score = f1_score(labels, predictions, pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    print(
        f"{model:<14} {probabilities[sample_position]:>10.6f} "
        f"{predictions[sample_position]:>4} {score:.6f} {tn:2} {fp:2} {fn:2} {tp:2}"
    )


def main():
    X_raw, y, train, val, test = load_practice_data()
    X_train, y_train = X_raw[train], y[train]
    X_val, y_val = X_raw[val], y[val]
    sample_position = np.flatnonzero(val == SAMPLE_ROW).item()
    sample = X_val[[sample_position]]
    print(f"Train / validation / test: {len(train)} / {len(val)} / {len(test)}")
    print(f"Train class counts (0, 1): {np.bincount(y_train).tolist()}")
    print(f"Validation class counts (0, 1): {np.bincount(y_val).tolist()}")
    print(f"Row {SAMPLE_ROW}: {sample[0].tolist()}, true class = {y_val[sample_position]}")

    tree = DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE)
    tree.fit(X_train, y_train)
    print("\nDecision tree rules")
    print(export_text(tree, feature_names=FEATURES, decimals=3), end="")
    leaf = tree.apply(sample).item()
    leaf_labels = y_train[tree.apply(X_train) == leaf]
    leaf_positives = np.count_nonzero(leaf_labels == 1)
    tree_probabilities = tree.predict_proba(X_val)[:, 1]
    leaf_probability = leaf_positives / len(leaf_labels)
    assert isclose(leaf_probability, tree_probabilities[sample_position])
    print(
        f"Row {SAMPLE_ROW} leaf {leaf}: "
        f"{leaf_positives}/{len(leaf_labels)} = {leaf_probability:.6f}"
    )

    boost = GradientBoostingClassifier(
        n_estimators=ROUNDS[-1],
        max_depth=1,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
    )
    boost.fit(X_train, y_train)
    first_tree = boost.estimators_[0, 0]
    initial_probability = y_train.mean()
    initial_score = log(initial_probability / (1 - initial_probability))
    update = first_tree.predict(sample).item()
    first_score = initial_score + boost.learning_rate * update
    first_probability = 1 / (1 + exp(-first_score))

    print("\nFirst boosting tree rules")
    print(export_text(first_tree, feature_names=FEATURES, decimals=3), end="")
    print(f"Initial p = {initial_probability:.6f}, score = {initial_score:.6f}")
    print(
        f"Row {SAMPLE_ROW} update = {update:+.6f}, "
        f"score = {first_score:.6f}, p = {first_probability:.6f}"
    )

    print("\nModel          P(class 1) Pred  F1(val) TN FP FN TP")
    print_result(
        "Decision tree", sample_position, tree_probabilities, tree.predict(X_val), y_val
    )
    for n_trees, probabilities in enumerate(boost.staged_predict_proba(X_val), start=1):
        if n_trees not in ROUNDS:
            continue
        if n_trees == 1:
            assert isclose(first_probability, probabilities[sample_position, 1])
        predictions = boost.classes_[probabilities.argmax(axis=1)]
        print_result(
            f"GBDT round {n_trees}", sample_position, probabilities[:, 1], predictions, y_val
        )


if __name__ == "__main__":
    main()
