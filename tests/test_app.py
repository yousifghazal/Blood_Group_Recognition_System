"""T-12 web application: every page runs, and recognition uses the real models."""
import pytest
from conftest import ROOT, SAMPLES
from streamlit.testing.v1 import AppTest

PAGES = ["home", "recognition", "performance", "dataset", "documentation", "about"]


@pytest.fixture(autouse=True)
def app_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "app"))


def run(page):
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()
    return at if page == "home" else at.switch_page(f"pages/{page}.py").run()


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_error(page):
    at = run(page)
    assert not at.exception and at.title


def test_home_rule_demo_changes_group():
    at = run("home")
    assert any("A+" in m.value for m in at.markdown if "class='group'" in m.value)
    at.segmented_control(key="well1").set_value("Clumped").run()
    assert any("AB+" in m.value for m in at.markdown if "class='group'" in m.value)


def test_recognition_on_sample_and_disclaimer():
    at = run("recognition")
    assert any("Not a certified medical device" in m.value for m in at.markdown)
    at.selectbox[1].select("B_Negative").run()
    assert not at.exception
    assert any("class='group'" in m.value and "B-" in m.value for m in at.markdown)


def test_upload_valid_and_invalid_file():
    at = run("recognition")
    at.file_uploader[0].upload("slide.jpg", (SAMPLES / "O_Positive.jpg").read_bytes(), "image/jpeg").run()
    assert any("class='group'" in m.value and "O+" in m.value for m in at.markdown)
    at = run("recognition")
    at.file_uploader[0].upload("broken.jpg", b"not an image", "image/jpeg").run()
    assert at.error and not at.exception


def text(at):
    return " ".join(m.value for m in at.markdown)


def test_pages_show_the_balanced_training_set():
    assert "8,000" in text(run("home"))
    at = run("dataset")
    assert "8,000" in text(at) and "1,000" in text(at) and "24,000" in text(at)


def test_performance_page_matches_the_saved_metrics():
    from src.results import comparison_table
    at, saved = run("performance"), comparison_table()
    shown = at.dataframe[0].value
    assert list(shown["Model"]) == list(saved["Model"]) and len(shown) == 6
    assert (shown["CV accuracy"].astype(float) == saved["CV accuracy"].astype(float)).all()
    for name in saved["Model"]:
        at.selectbox[0].select(name).run()
        assert not at.exception, name
