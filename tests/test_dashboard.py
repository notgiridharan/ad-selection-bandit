from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def start():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_step_by_step_run_and_reset():
    at = start()
    assert "Simulated environment" in at.warning[0].value
    button(at, "Play 100").click().run()
    button(at, "Play 1").click().run()
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Rounds").value == "101"
    button(at, "Reset").click().run()
    assert not any(m.label == "Rounds" for m in at.metric)


def test_changing_the_ads():
    at = start()
    at.sidebar.slider[0].set_value(8).run()
    assert not at.exception
    at.sidebar.selectbox[0].set_value("Many ads").run()
    assert not at.exception


def test_changing_exploration_settings():
    at = start()
    at.sidebar.slider[1].set_value(0.0).run()
    at.sidebar.slider[2].set_value(0.0).run()
    assert not at.exception
