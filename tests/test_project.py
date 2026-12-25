import numpy as np
import pandas as pd
import pytest

from sme.analysis import breakdown, profiles
from sme.modeling import FEATURES, LABELS, OUT, estimators, evaluate, read_data, split
from sme.prepare import Registry, legal_form
from sme.validation import valid_inn


@pytest.fixture(scope="module")
def data():
    return read_data()


@pytest.mark.parametrize(
    "value,ok",
    [
        ("7707083893", True),
        ("7707083894", False),
        ("0000000000", False),
        ("abc", False),
        ("500100732259", True),
    ],
)
def test_inn(value, ok):
    assert valid_inn(value) == ok


@pytest.mark.parametrize(
    "name,form", [('ООО "Дом"', "ООО"), ('ПАО "Дом"', "АО"), ("Кооператив", "Иное")]
)
def test_form(name, form):
    assert legal_form(name) == form


def test_filter_and_deduplicate():
    row = [""] * 23
    row[1:8] = [
        'ООО "Дом"',
        "Юридическое лицо",
        "Малое предприятие",
        "",
        "7707083893",
        "41.2 Строительство",
        "77 - г.Москва",
    ]
    row[12] = "01.08.2016"
    row[17] = "Да"
    reg = Registry()
    row[13] = "10.07.2021"
    assert reg.parse(row) is None
    row[13] = ""
    assert reg.parse(row) == ("77 - г.Москва", "41.20", "ООО", "2016", "Да", "Малое")
    assert reg.parse(row) is None
    assert reg.stats["Дубликат"] == 1


def test_features(data):
    assert set(data.columns) == set(FEATURES + ["category"])
    assert not {"category", "inn", "staff", "name"}.intersection(FEATURES)
    assert len(data) == 163132
    assert data.category.value_counts().tolist() == [152429, 9804, 899]


def test_split(data):
    train, test = split(data)
    assert not np.intersect1d(train, test).size
    assert len(train) + len(test) == len(data)
    assert set(data.loc[test, "category"]) == set(LABELS)
    assert np.array_equal(test, split(data)[1])


def test_shares(data):
    t = breakdown(data, "region")
    assert t.n.sum() == len(data)
    assert np.allclose(t.filter(like="(%)").sum(axis=1), 100)


def test_clusters(data):
    groups = profiles(data)
    result = pd.read_csv(OUT / "clusters.csv", index_col=0)
    assert set(groups.index) == set(result.index)
    assert groups.n.min() >= 300
    assert result.cluster.value_counts().min() >= 4


def test_scores(data):
    _, test = split(data)
    p = pd.read_csv(OUT / "predictions.csv")
    assert np.array_equal(test, p.row)
    assert np.array_equal(data.loc[test, "category"], p.actual)
    winner = (
        pd.read_csv(OUT / "comparison.csv").query("model != 'Baseline'").iloc[0].model
    )
    report = pd.read_csv(OUT / f"{winner}_report.csv", index_col=0)
    assert evaluate(p.actual, p.prediction)[0] == pytest.approx(
        report.loc["macro avg", "f1-score"]
    )


def test_unseen_region(data):
    sample = data.groupby("category").head(12)
    model = estimators()["Tree"].fit(sample[FEATURES], sample.category)
    x = sample[FEATURES].head(1).assign(region="Новый регион")
    assert model.predict(x)[0] in LABELS
