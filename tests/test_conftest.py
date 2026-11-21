"""tests/conftest.py's import hook (Fable R4 R4-SW-9): the tests that need CadQuery skip where it is not installed."""

from __future__ import annotations

import pytest

from tests import conftest


def test_this_repositorys_import_of_a_missing_cad_package_is_a_skip_not_an_error(monkeypatch) -> None:
    monkeypatch.setattr(conftest, "MISSING", frozenset({"cadquery"}))
    hook = conftest._SkipWithoutCad()
    with pytest.raises(pytest.skip.Exception, match="needs cadquery"):
        hook.find_spec("cadquery.occ_impl")  # asked for from this file, which is the repository's
    assert hook.find_spec("numpy") is None, "everything else is left to the real finders"


def test_a_librarys_own_optional_import_is_left_alone(monkeypatch) -> None:
    """A library may try a package and catch ImportError; a skip raised there would not be caught."""
    monkeypatch.setattr(conftest, "MISSING", frozenset({"matplotlib"}))
    monkeypatch.setattr(conftest, "ROOT", "/nowhere")  # so this file counts as code from outside the repository
    assert conftest._SkipWithoutCad().find_spec("matplotlib") is None
