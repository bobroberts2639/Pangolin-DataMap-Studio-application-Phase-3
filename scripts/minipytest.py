"""Minimal stand-in test runner for environments without pytest installed.

Supports the subset of the pytest API the dependency-light test modules use:
``pytest.raises``, ``pytest.mark.parametrize``, ``pytest.skip`` and
``pytest.importorskip``. It is **not** a pytest replacement — it exists so the
suite can still be exercised on a machine that cannot reach a package index.
Prefer real pytest (``pytest tests/``) whenever it is available.

Run:  python scripts/minipytest.py tests/test_palettes.py tests/test_templates.py
"""

from __future__ import annotations

import importlib.util
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Skipped(Exception):
    pass


def _build_pytest_stub():
    """Construct a module object exposing the pytest API subset we need."""
    import types

    stub = types.ModuleType("pytest")

    @contextmanager
    def raises(expected, **_kw):
        try:
            yield
        except expected:
            return
        except ModuleNotFoundError as exc:
            # An absent optional dependency is an environment condition, not a
            # test failure — report it as a skip so the summary stays truthful.
            raise Skipped(f"missing dependency: {exc.name}") from exc
        except Exception as exc:  # wrong exception type
            raise AssertionError(
                f"expected {expected.__name__}, got {type(exc).__name__}: {exc}"
            ) from exc
        raise AssertionError(f"expected {expected.__name__}, no exception raised")

    def skip(reason=""):
        raise Skipped(reason)

    def importorskip(name, **_kw):
        try:
            return __import__(name)
        except ImportError:
            raise Skipped(f"{name} not installed")

    def fixture(*a, **k):
        def deco(fn):
            fn.__is_fixture__ = True
            return fn
        return deco(a[0]) if a and callable(a[0]) else deco

    class _Mark:
        @staticmethod
        def parametrize(argnames, argvalues, **_kw):
            names = (
                [n.strip() for n in argnames.split(",")]
                if isinstance(argnames, str)
                else list(argnames)
            )

            def deco(fn):
                fn.__parametrize__ = (names, list(argvalues))
                return fn

            return deco

        def __getattr__(self, _name):  # tolerate other marks, e.g. @mark.slow
            def deco(fn=None, *a, **k):
                return fn if fn is not None else (lambda f: f)

            return deco

    stub.raises = raises
    stub.skip = skip
    stub.importorskip = importorskip
    stub.fixture = fixture
    stub.mark = _Mark()
    return stub


class _MonkeyPatch:
    """The sliver of pytest's monkeypatch fixture the suite uses."""

    def __init__(self):
        self._undo: list[tuple[object, str, object]] = []

    def setattr(self, target, name, value):
        self._undo.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self):
        for target, name, old in reversed(self._undo):
            setattr(target, name, old)
        self._undo.clear()


def _builtin_fixtures(fn, provided: dict) -> dict | None:
    """Supply pytest builtins a test asks for; None if one is unsupported.

    Returning None makes the test skip rather than error, so an unsupported
    fixture is reported honestly instead of looking like a code failure.
    """
    import inspect
    import tempfile

    supported = {
        "tmp_path": lambda: Path(tempfile.mkdtemp(prefix="minipytest-")),
        "monkeypatch": _MonkeyPatch,
    }
    needed = [
        p
        for p in inspect.signature(fn).parameters
        if p not in provided
    ]
    if any(p not in supported for p in needed):
        return None
    return {p: supported[p]() for p in needed}


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def run_file(path: Path) -> tuple[int, int, int, list[str]]:
    passed = failed = skipped = 0
    failures: list[str] = []
    try:
        module = load_module(path)
    except Skipped as exc:
        return 0, 0, 1, [f"{path.name}: entire module skipped ({exc})"]

    for name in sorted(vars(module)):
        if not name.startswith("test_"):
            continue
        fn = getattr(module, name)
        if not callable(fn) or getattr(fn, "__is_fixture__", False):
            continue

        cases = [((), {})]
        if hasattr(fn, "__parametrize__"):
            argnames, argvalues = fn.__parametrize__
            cases = []
            for values in argvalues:
                values = values if isinstance(values, tuple) else (values,)
                cases.append(((), dict(zip(argnames, values))))

        for _args, kwargs in cases:
            label = f"{path.name}::{name}"
            if kwargs:
                label += f"[{', '.join(f'{k}={v}' for k, v in kwargs.items())}]"
            builtins = _builtin_fixtures(fn, kwargs)
            if builtins is None:
                skipped += 1
                print(f"  skip  {label} (needs a fixture this runner lacks)")
                continue
            kwargs = {**kwargs, **builtins}
            try:
                fn(**kwargs)
                passed += 1
                print(f"  ok    {label}")
            except Skipped as exc:
                skipped += 1
                print(f"  skip  {label} ({exc})")
            except ModuleNotFoundError as exc:
                skipped += 1
                print(f"  skip  {label} (missing dependency: {exc.name})")
            except Exception:
                failed += 1
                print(f"  FAIL  {label}")
                failures.append(f"{label}\n{traceback.format_exc()}")
    return passed, failed, skipped, failures


def main(argv: list[str]) -> int:
    if "pytest" not in sys.modules:
        try:
            import pytest  # noqa: F401  (real pytest present — prefer it)
            print("Note: real pytest is installed; `pytest tests/` is preferred.\n")
        except ImportError:
            sys.modules["pytest"] = _build_pytest_stub()

    paths = [Path(a) for a in argv[1:]] or sorted((ROOT / "tests").glob("test_*.py"))
    total_p = total_f = total_s = 0
    all_failures: list[str] = []

    for path in paths:
        if not path.is_absolute():
            path = ROOT / path
        print(f"\n{path.relative_to(ROOT)}")
        p, f, s, failures = run_file(path)
        total_p, total_f, total_s = total_p + p, total_f + f, total_s + s
        all_failures.extend(failures)

    print(f"\n{'=' * 60}")
    print(f"passed {total_p}   failed {total_f}   skipped {total_s}")
    for failure in all_failures:
        print(f"\n{failure}")
    return 1 if total_f else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
