import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_main_module():
    """Streamlit's AppTest replaces ``sys.modules['__main__']`` with the app
    script. Worker processes started later with the spawn method would then
    re-run the dashboard instead of the test's function."""
    main = sys.modules.get("__main__")
    yield
    sys.modules["__main__"] = main
