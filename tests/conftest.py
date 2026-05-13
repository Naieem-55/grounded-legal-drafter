import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(autouse=True, scope="session")
def isolated_env():
    """Force a clean tmp dir for all tests so we never touch the real DB."""
    tmp = tempfile.mkdtemp(prefix="psl_test_")
    os.environ["DATA_DIR"] = tmp
    os.environ["SQLITE_PATH"] = str(Path(tmp) / "test.db")
    os.environ["CHROMA_DIR"] = str(Path(tmp) / "chroma")
    os.environ["USE_MOCK_LLM"] = "true"
    yield
