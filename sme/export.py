import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from sme.modeling import FEATURES, OUT, fit_model, read_data


def load_model():
    cats = json.loads((OUT / "categories.json").read_text(encoding="utf-8"))
    encoder = OneHotEncoder(categories=cats, handle_unknown="ignore", dtype=np.float32)
    encoder.fit(pd.DataFrame([[c[0] for c in cats]], columns=FEATURES))
    model = CatBoostClassifier()
    model.load_model(str(OUT / "model.cbm"))
    return make_pipeline(encoder, model)


def export():
    df = read_data()
    model = fit_model(df, "CatBoost", FEATURES)
    model[-1].save_model(str(OUT / "model.cbm"))
    categories = [c.tolist() for c in model[0].categories_]
    (OUT / "categories.json").write_text(
        json.dumps(categories, ensure_ascii=False), encoding="utf-8"
    )
    saved = load_model()
    expected = pd.read_csv(OUT / "predictions.csv")
    actual = saved.predict(df.loc[expected.row, FEATURES]).ravel()
    if not np.array_equal(actual, expected.prediction):
        raise ValueError(
            "Прогноз сохранённой модели отличается от результатов эксперимента"
        )


if __name__ == "__main__":
    export()
