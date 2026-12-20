"""Fixtures shared by tests that verify the reference manual."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def sample_manual() -> Path:
    path = Path(__file__).resolve().parents[1] / "docs" / "sample-service-manual 1.pdf"
    if not path.is_file():
        pytest.skip("requires the reference manual at docs/sample-service-manual 1.pdf")
    return path
