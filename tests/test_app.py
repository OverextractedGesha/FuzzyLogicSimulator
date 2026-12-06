"""Headless Streamlit AppTest verification for app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_initial_render_and_views() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Default KPI should show 2.0867
    metric_values = [m.value for m in at.metric]
    assert "2.0867" in metric_values
    assert "FS_Fast" in metric_values

    # Switch through all 4 segmented control views
    for view_name in ["Mamdani inference", "Defuzzification", "Rule matrix", "Membership functions"]:
        at.session_state["active_view"] = view_name
        at.run()
        assert not at.exception, f"Exception in view {view_name}: {at.exception}"


def test_app_presets_update_centroid() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Click "Cool and dry" preset
    at.button(key="preset_cool").click().run()
    assert not at.exception
    assert at.session_state["temp_input"] == 12.0
    assert at.session_state["humidity_input"] == 25.0
    assert any(m.value == "FS_Slow" for m in at.metric)

    # Click "Hot and humid" preset
    at.button(key="preset_hot").click().run()
    assert not at.exception
    assert at.session_state["temp_input"] == 42.0
    assert at.session_state["humidity_input"] == 85.0
    assert any(m.value == "FS_Fast" for m in at.metric)
