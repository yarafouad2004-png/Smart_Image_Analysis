import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["Home", "Image Upload", "Convolution", "FIR Filtering",
         "IIR Filtering", "Z-Transform Analysis", "Frequency Analysis",
         "Feature Extraction", "Comparison"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_errors(page):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert not app.error