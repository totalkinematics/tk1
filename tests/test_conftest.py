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


def _left_alone(find) -> object:
    """Call `find`, failing the test if the hook skips: a skip raised inside a test is reported as a skip, so without
    this a hook that skipped everything left these tests passing (R4 batch 2 review)."""
    try:
        return find()
    except pytest.skip.Exception as skipped:
        pytest.fail(f"the hook skipped an import it must leave alone: {skipped}")


def test_a_librarys_own_optional_import_is_left_alone(monkeypatch) -> None:
    """A library may try a package and catch ImportError; a skip raised there would not be caught."""
    monkeypatch.setattr(conftest, "MISSING", frozenset({"matplotlib"}))
    monkeypatch.setattr(conftest, "ROOT", "/nowhere")  # so this file counts as code from outside the repository
    assert _left_alone(lambda: conftest._SkipWithoutCad().find_spec("matplotlib")) is None


def test_an_import_from_a_library_installed_in_the_repositorys_venv_is_left_alone(monkeypatch) -> None:
    """The robot's PC keeps its libraries in the checkout's .venv, under ROOT: their imports are still not the
    repository's own."""
    monkeypatch.setattr(conftest, "MISSING", frozenset({"matplotlib"}))
    hook = conftest._SkipWithoutCad()
    library = f"{conftest.ROOT}/.venv/lib/python3/site-packages/some_library/plotting.py"
    code = compile("found = hook.find_spec('matplotlib')", library, "exec")
    space = {"hook": hook}
    _left_alone(lambda: exec(code, space))
    assert space["found"] is None
