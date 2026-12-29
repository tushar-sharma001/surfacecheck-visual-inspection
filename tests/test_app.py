from streamlit.testing.v1 import AppTest


def test_walkthrough_and_history():
    app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Inspection workspace"
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "Not measured"
    assert len(app.session_state.history) == 1
    assert app.session_state.history[0]["Result"] == "Demo only"
    assert "Manual review" in app.warning[0].value
    app.radio[0].set_value("Upload product image").run()
    assert not app.exception
    assert app.button[0].disabled
    assert "result" not in app.session_state
