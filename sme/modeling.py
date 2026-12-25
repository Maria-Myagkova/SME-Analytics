from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

LABELS = ["Микро", "Малое", "Среднее"]
FEATURES = ["activity", "form", "year", "license", "region"]
OUT = Path("results")
SEED = 42


def read_data():
    df = pd.read_csv("data/companies.csv.gz", dtype=str)
    if (
        df.isna().any().any()
        or set(df.category) != set(LABELS)
        or set(df.columns) != set(FEATURES + ["category"])
    ):
        raise ValueError("Проверьте признаки и категории в файле данных")
    return df


def split(df):
    return train_test_split(
        df.index.to_numpy(), test_size=0.2, stratify=df.category, random_state=SEED
    )


def estimators():
    weights = dict(zip(LABELS, [1, 5, 25]))
    models = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic": LogisticRegression(
            max_iter=400, class_weight=weights, solver="lbfgs"
        ),
        "Tree": DecisionTreeClassifier(
            max_depth=9, min_samples_leaf=40, random_state=SEED, class_weight=weights
        ),
        "Forest": RandomForestClassifier(
            n_estimators=60,
            min_samples_leaf=15,
            max_depth=15,
            n_jobs=2,
            random_state=SEED,
            class_weight=weights,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=100,
            depth=6,
            learning_rate=0.15,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            class_weights=weights,
        ),
    }
    return {
        key: make_pipeline(
            OneHotEncoder(handle_unknown="ignore", dtype=np.float32), model
        )
        for key, model in models.items()
    }


def fit_model(df, name, cols):
    train, _ = split(df)
    return estimators()[name].fit(df.loc[train, cols], df.loc[train, "category"])


def evaluate(y, p):
    return f1_score(y, np.ravel(p), average="macro", zero_division=0), accuracy_score(
        y, np.ravel(p)
    )


def experiment(df):
    train, test = split(df)
    y = df.category
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    folds = list(cv.split(train, y.loc[train]))
    records = []
    for mode, cols in [("full", FEATURES), ("no_region", FEATURES[:-1])]:
        for name in estimators():
            for fold, (a, b) in enumerate(folds, 1):
                model = estimators()[name].fit(df.loc[train[a], cols], y.loc[train[a]])
                pred = model.predict(df.loc[train[b], cols])
                f1, acc = evaluate(y.loc[train[b]], pred)
                records.append((mode, name, fold, f1, acc))
            print(mode, name, flush=True)
    scores = pd.DataFrame(
        records, columns=["features", "model", "fold", "macro_f1", "accuracy"]
    )
    scores.to_csv(OUT / "folds.csv", index=False)
    summary = scores.groupby(["model", "features"]).macro_f1.mean().unstack()
    summary["sd"] = scores[scores.features == "full"].groupby("model").macro_f1.std()
    summary["delta"] = summary.full - summary.no_region
    summary = summary.sort_values("full", ascending=False)
    summary.to_csv(OUT / "comparison.csv")
    best = summary.drop(index="Baseline").index[0]
    for name in ["Baseline", best]:
        model = fit_model(df, name, FEATURES)
        x = df.loc[test, FEATURES]
        p = np.ravel(model.predict(x))
        truth = y.loc[test]
        report = classification_report(
            truth, p, labels=LABELS, output_dict=True, zero_division=0
        )
        pd.DataFrame(report).T.to_csv(OUT / f"{name}_report.csv")
        matrix = confusion_matrix(truth, p, labels=LABELS)
        pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
            OUT / f"{name}_matrix.csv"
        )
        if name == best:
            rng = np.random.default_rng(SEED)
            drops = []
            for col in FEATURES:
                for repeat in range(5):
                    shuffled = x.copy()
                    shuffled[col] = rng.permutation(x[col])
                    change = (
                        evaluate(truth, p)[0]
                        - evaluate(truth, model.predict(shuffled))[0]
                    )
                    drops.append((col, repeat, change))
            pd.DataFrame(drops, columns=["feature", "repeat", "drop"]).to_csv(
                OUT / "importance.csv", index=False
            )
            pd.DataFrame({"row": test, "actual": truth.values, "prediction": p}).to_csv(
                OUT / "predictions.csv", index=False
            )
    print(summary)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    experiment(read_data())
