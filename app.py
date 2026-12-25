import pandas as pd
import streamlit as st

from sme.analysis import NAMES, breakdown
from sme.export import load_model
from sme.modeling import FEATURES, LABELS, OUT, fit_model, read_data

st.set_page_config(page_title="МСП · Строительство", layout="wide")


@st.cache_data
def load():
    return read_data()


@st.cache_resource
def train(name):
    return load_model() if name == "CatBoost" else fit_model(load(), name, FEATURES)


df = load()
st.caption("НИТУ МИСИС    /    SME ANALYTICS    /    15 АПРЕЛЯ 2024")
st.title("Строительные предприятия России")
st.write(
    "Юридические лица из реестра МСП с основным ОКВЭД 41. Дата включения в реестр может отличаться от даты создания компании."
)
page = st.radio(
    "Раздел",
    ["Выборка", "Регионы", "Качество моделей", "Прогноз"],
    horizontal=True,
    label_visibility="collapsed",
)
scores = pd.read_csv(OUT / "comparison.csv", index_col=0)
best = scores.drop(index="Baseline").index[0]
if page == "Выборка":
    left, right = st.columns(2)
    region = left.selectbox("Регион", ["Все"] + sorted(df.region.unique()))
    activity = right.selectbox("Основной ОКВЭД", ["Все", "41.20", "41.10", "41"])
    st.caption(
        "41.20 — строительство жилых и нежилых зданий · 41.10 — разработка строительных проектов · 41 — без уточнения"
    )
    view = df
    for col, value in [("region", region), ("activity", activity)]:
        if value != "Все":
            view = view.loc[view[col] == value]
    if view.empty:
        st.info("Для этого сочетания в выборке нет компаний.")
        st.stop()
    boxes = st.columns(4)
    boxes[0].metric("Компаний", f"{len(view):,}".replace(",", " "))
    for box, label in zip(boxes[1:], LABELS):
        box.metric(label, f"{(view.category == label).mean():.2%}")
    group = st.selectbox(
        "Сравнить группы",
        ["license", "year", "activity", "form", "region"],
        format_func=NAMES.get,
    )
    counts = breakdown(view, group)
    st.bar_chart(
        counts[["Малое (%)", "Среднее (%)"]].head(12),
        stack=False,
        color=["#00877E", "#C15D2A"],
    )
    st.caption(
        "Доля внутри группы. На графике показаны до 12 крупнейших групп. В таблице приведены все группы."
    )
    st.dataframe(counts.round(2), width="stretch")
    st.download_button(
        "Скачать таблицу",
        counts.to_csv().encode("utf-8-sig"),
        "summary.csv",
        "text/csv",
    )
elif page == "Регионы":
    st.subheader("Сходство региональных профилей")
    st.write(
        "В анализ вошли регионы с 300 и более компаниями. Цвет показывает группу K-Means. Расстояния на плоскости приближённо передают различия по четырём показателям."
    )
    st.image(str(OUT / "clusters.png"), width="stretch")
    groups = (
        pd.read_csv(OUT / "clusters.csv")
        .drop(columns=["x", "y"])
        .rename(
            columns={
                "region": "Регион",
                "cluster": "Группа",
                "n": "Число компаний",
                "license_pct": "Лицензия, %",
                "early_pct": "Включены в 2016, %",
                "project_pct": "41.10, %",
                "other_form_pct": "Кроме ООО, %",
            }
        )
    )
    st.dataframe(groups.sort_values("Группа").round(2), hide_index=True)
elif page == "Качество моделей":
    st.subheader("Сравнение на трёх разбиениях обучающей выборки")
    st.dataframe(
        scores.rename(
            columns={
                "full": "С регионом",
                "no_region": "Без региона",
                "sd": "Станд. отклонение",
                "delta": "Разница",
            }
        ).round(5)
    )
    st.image(str(OUT / "models.png"))
    st.subheader("Проверка на отложенных данных")
    st.image(str(OUT / "matrix.png"))
    for name in [best, "Baseline"]:
        st.write(name)
        st.dataframe(
            pd.read_csv(OUT / f"{name}_report.csv", index_col=0)
            .drop(index="accuracy")
            .round(4)
        )
else:
    st.subheader(f"Пример классификации · {best}")
    st.write(
        "Введите характеристики организации на дату среза. Расчёт выполняется локально."
    )
    with st.form("company"):
        inputs = {
            c: st.selectbox(NAMES[c], df[c].value_counts().index.tolist())
            for c in FEATURES
        }
        submit = st.form_submit_button("Определить категорию")
    if submit:
        model = train(best)
        pred = model.predict(pd.DataFrame([inputs])).ravel()[0]
        st.metric("Прогноз модели", pred)
        st.warning(
            "Учебный прогноз может ошибаться, особенно для редких классов. Для подтверждения статуса используйте реестр ФНС."
        )
