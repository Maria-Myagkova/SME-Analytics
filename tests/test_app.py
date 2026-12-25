from streamlit.testing.v1 import AppTest


def test_demo():
    app = AppTest.from_file("../app.py", default_timeout=90).run()
    assert not app.exception
    assert len(app.metric) == 4
    app.selectbox[0].select("77 - г.Москва").run()
    assert app.metric[0].value == "32 286"
    for page in ("Регионы", "Качество моделей", "Прогноз"):
        app.radio[0].set_value(page).run()
        assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value in ["Микро", "Малое", "Среднее"]
