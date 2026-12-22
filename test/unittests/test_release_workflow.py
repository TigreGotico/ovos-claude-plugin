"""The publish workflows live in another organization, so they get secrets only by name."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="TigreGotico/ovos-claude-plugin#13")
def test_publish_alpha_receives_the_pypi_token():
    workflow = (ROOT / ".github/workflows/release_workflow.yml").read_text(encoding="utf-8")
    assert "PYPI_TOKEN: ${{ secrets.PYPI_TOKEN }}" in workflow


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="TigreGotico/ovos-claude-plugin#13")
def test_publish_stable_receives_the_pypi_token():
    workflow = (ROOT / ".github/workflows/publish_stable.yml").read_text(encoding="utf-8")
    assert "PYPI_TOKEN: ${{ secrets.PYPI_TOKEN }}" in workflow
