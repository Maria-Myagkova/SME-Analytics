import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from sme.modeling import LABELS, OUT, SEED, read_data

COLORS = ["#184770", "#00877e", "#c15d2a", "#705599", "#8b6520", "#d44977"]
NAMES = {
    "region": "Регион",
    "form": "Правовая форма",
    "activity": "ОКВЭД",
    "license": "Лицензия",
    "year": "Год включения",
}
METRICS = ["license_pct", "project_pct", "early_pct", "other_form_pct"]


def breakdown(df, col):
    counts = pd.crosstab(df[col], df.category).reindex(columns=LABELS, fill_value=0)
    counts["n"] = counts.sum(axis=1)
    for name in LABELS:
        counts[name + " (%)"] = 100 * counts[name] / counts.n
    return counts.sort_values("n", ascending=False)


def profiles(df):
    flags = pd.DataFrame(
        {
            "license_pct": df.license == "Да",
            "project_pct": df.activity == "41.10",
            "early_pct": df.year == "2016",
            "other_form_pct": df.form != "ООО",
        }
    )
    groups = flags.groupby(df.region)
    table = groups.mean() * 100
    table["n"] = groups.size()
    return table.loc[table.n >= 300].copy()


def cluster(table):
    x = StandardScaler().fit_transform(table[METRICS].rank(pct=True))
    scores = []
    labels = {}
    for k in range(2, 7):
        runs = [
            KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
            for seed in range(SEED, SEED + 6)
        ]
        labels[k] = runs[0]
        scores.append(
            (
                k,
                silhouette_score(x, runs[0]),
                np.bincount(runs[0]).min(),
                np.mean([adjusted_rand_score(runs[0], r) for r in runs[1:]]),
            )
        )
    results = pd.DataFrame(
        scores, columns=["k", "silhouette", "min_size", "mean_ari"]
    ).set_index("k")
    eligible = results[results.min_size >= 4]
    if eligible.empty:
        raise ValueError("Нет решения с четырьмя регионами в каждой группе")
    k = eligible.silhouette.idxmax()
    table["cluster"] = labels[k] + 1
    pca = PCA(n_components=2)
    table[["x", "y"]] = pca.fit_transform(x)
    return table, results, pca.explained_variance_ratio_.sum()


def finish(fig, title, path):
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#18394f")
    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def describe(df):
    OUT.mkdir(exist_ok=True)
    for col in NAMES:
        breakdown(df, col).to_csv(OUT / f"{col}.csv")
    table, scores, ratio = cluster(profiles(df))
    table.to_csv(OUT / "clusters.csv")
    scores.to_csv(OUT / "silhouette.csv")
    print(
        scores,
        table.groupby("cluster")[METRICS].mean(),
        table.cluster.value_counts(),
        ratio,
        sep="\n",
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, group in table.groupby("cluster"):
        ax.scatter(
            group.x,
            group.y,
            s=58,
            color=COLORS[label - 1],
            label=f"Группа {label} · {len(group)}",
        )
    ax.set(xlabel="Первая главная компонента", ylabel="Вторая главная компонента")
    ax.legend(frameon=False)
    finish(
        fig,
        f"Профили регионов • две компоненты объясняют {ratio:.1%} дисперсии",
        "clusters.png",
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, col in zip(axes, ["license", "activity"]):
        t = breakdown(df, col)
        if col == "activity":
            t = t.loc[["41.10", "41.20"]]
        for j, c in enumerate(LABELS[1:]):
            bars = ax.bar(
                np.arange(2) + 0.32 * j,
                t[c + " (%)"],
                0.32,
                label=c,
                color=COLORS[j + 1],
            )
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xticks(np.arange(2) + 0.16, t.index)
        ax.set(
            xlabel=NAMES[col],
            ylabel="Доля в группе, %",
            ylim=(0, 32 if col == "license" else 8),
        )
        ax.legend(frameon=False)
    finish(fig, "Доли малых и средних предприятий внутри каждой группы", "shares.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    t = breakdown(df, "region").head(10).iloc[::-1]
    bars = ax.barh(t.index.str[5:].str.slice(0, 30), t.n, color=COLORS[0])
    ax.bar_label(bars, padding=4)
    ax.set_xlim(0, t.n.max() * 1.2)
    finish(fig, "Десять регионов с наибольшим числом компаний в выборке", "regions.png")


def model_charts():
    scores = pd.read_csv(OUT / "comparison.csv", index_col=0)
    best = scores.drop(index="Baseline").index[0]
    matrix = pd.read_csv(OUT / f"{best}_matrix.csv", index_col=0).values
    fig, ax = plt.subplots(figsize=(7, 5))
    relative = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(relative, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(matrix.shape):
        ax.text(
            j,
            i,
            f"{matrix[i, j]}\n{relative[i, j]:.1%}",
            ha="center",
            va="center",
            color="white" if relative[i, j] > 0.6 else "#15304b",
        )
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set(xlabel="Прогноз", ylabel="Категория в реестре")
    finish(fig, f"{best} • ошибки на отложенной выборке", "matrix.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    scores[["full", "no_region"]].rename(
        columns={"full": "С регионом", "no_region": "Без региона"}
    ).plot.barh(ax=axes[0], color=COLORS[:2])
    axes[0].set(xlabel="Средний macro-F1 на валидации", ylabel="")
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False
    )
    imp = (
        pd.read_csv(OUT / "importance.csv")
        .groupby("feature")["drop"]
        .mean()
        .sort_values()
        .rename(index=NAMES)
    )
    imp.plot.barh(ax=axes[1], color=COLORS[1])
    axes[1].set(xlabel="Снижение macro-F1 при перемешивании", ylabel="")
    finish(fig, "Сравнение моделей и вклад признаков", "models.png")


if __name__ == "__main__":
    describe(read_data())
    model_charts()
