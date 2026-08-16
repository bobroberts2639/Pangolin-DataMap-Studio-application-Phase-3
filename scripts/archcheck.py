"""Static architecture checks — no third-party imports required.

Verifies the project's structural constraints by AST inspection, so they hold
even in environments where Qt / sklearn / umap cannot be installed:

  1. core/ imports no GUI toolkit (core stays headless and importable)
  2. core/ and app/ make no runtime network calls (offline-app constraint)
  3. panel code constructs core dataclasses using real field names only
  4. panel methods called by main_window actually exist on those panels

Run:  python scripts/archcheck.py
"""

from __future__ import annotations

import ast
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GUI_MODULES = {"PySide6", "PyQt5", "PyQt6", "tkinter", "wx", "kivy"}
NETWORK_MODULES = {
    "requests", "urllib", "urllib2", "urllib3", "httpx", "aiohttp",
    "socket", "http", "ftplib", "telnetlib", "smtplib",
}
# Core dataclasses that panels bind to: module path -> class name.
PARAM_CLASSES = {
    "core.layout": "LayoutParams",
    "core.cluster": "ClusterParams",
    "core.labeling": "LabelParams",
    "core.render": "RenderParams",
}

failures: list[str] = []
checks_run = 0


def fail(msg: str) -> None:
    failures.append(msg)


def py_files(*dirs: str) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        out.extend(sorted((ROOT / d).rglob("*.py")))
    return out


def imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


# --- 1 & 2: import hygiene -------------------------------------------------

for path in py_files("core"):
    checks_run += 1
    roots = imported_roots(ast.parse(path.read_text()))
    for gui in sorted(roots & GUI_MODULES):
        fail(f"core/ must stay GUI-free: {path.name} imports {gui}")
    for net in sorted(roots & NETWORK_MODULES):
        fail(f"core/ must make no network calls: {path.name} imports {net}")

for path in py_files("app"):
    checks_run += 1
    roots = imported_roots(ast.parse(path.read_text()))
    for net in sorted(roots & NETWORK_MODULES):
        fail(f"app/ must make no network calls: {path.name} imports {net}")

# --- 3: panels construct core dataclasses with real field names ------------

param_fields: dict[str, set[str]] = {}
for module_path, cls_name in PARAM_CLASSES.items():
    try:
        module = __import__(module_path, fromlist=[cls_name])
    except Exception as exc:
        # A core module that will not import headlessly is itself a failure
        # (e.g. a stray GUI import); report it instead of crashing the run.
        fail(f"{module_path} does not import in a headless environment: {exc}")
        continue
    cls = getattr(module, cls_name, None)
    if cls is None:
        fail(f"{module_path} does not define {cls_name}")
        continue
    if not is_dataclass(cls):
        fail(f"{cls_name} is expected to be a dataclass")
        continue
    param_fields[cls_name] = {f.name for f in fields(cls)}
    checks_run += 1

for path in py_files("app"):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        cls_name = node.func.id
        if cls_name not in param_fields:
            continue
        checks_run += 1
        for kw in node.keywords:
            if kw.arg is None:  # **kwargs splat — cannot verify statically
                continue
            if kw.arg not in param_fields[cls_name]:
                fail(
                    f"{path.name}: {cls_name}(...) got unknown field "
                    f"{kw.arg!r} (valid: {sorted(param_fields[cls_name])})"
                )

# --- 4: main_window only calls panel methods that exist --------------------

PANEL_ATTRS = {
    "layout_panel": "LayoutPanel",
    "cluster_panel": "ClusterPanel",
    "label_panel": "LabelPanel",
    "style_panel": "StylePanel",
}

panel_methods: dict[str, set[str]] = {}
for panel_file, cls_name in [
    ("layout_panel.py", "LayoutPanel"),
    ("cluster_panel.py", "ClusterPanel"),
    ("label_panel.py", "LabelPanel"),
    ("style_panel.py", "StylePanel"),
]:
    tree = ast.parse((ROOT / "app" / "panels" / panel_file).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            panel_methods[cls_name] = {
                n.name for n in node.body if isinstance(n, ast.FunctionDef)
            }
    # Inherited helpers/signals from FormPanel and QWidget are allowed.
    panel_methods.setdefault(cls_name, set())

base_tree = ast.parse((ROOT / "app" / "panels" / "base.py").read_text())
base_methods = {
    n.name
    for c in ast.walk(base_tree)
    if isinstance(c, ast.ClassDef) and c.name == "FormPanel"
    for n in c.body
    if isinstance(n, ast.FunctionDef)
} | {"changed", "setEnabled", "show", "hide"}  # Signal + QWidget surface

mw_tree = ast.parse((ROOT / "app" / "main_window.py").read_text())
for node in ast.walk(mw_tree):
    # Match: self.<panel_attr>.<method>(...)
    if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)):
        continue
    inner = node.value
    if not (isinstance(inner.value, ast.Name) and inner.value.id == "self"):
        continue
    if inner.attr not in PANEL_ATTRS:
        continue
    checks_run += 1
    cls_name = PANEL_ATTRS[inner.attr]
    known = panel_methods[cls_name] | base_methods
    if node.attr.startswith("_"):
        continue  # private widget access (e.g. _seed) verified by smoke tests
    if node.attr not in known:
        fail(
            f"main_window.py calls {inner.attr}.{node.attr}() which does not "
            f"exist on {cls_name} (has: {sorted(panel_methods[cls_name])})"
        )

# --- report ----------------------------------------------------------------

print(f"Ran {checks_run} static architecture checks across core/ and app/.")
if failures:
    print(f"FAILED ({len(failures)}):")
    for f in failures:
        print(f"  FAIL {f}")
    sys.exit(1)
print("All architecture constraints hold:")
print("  ok  core/ is GUI-free")
print("  ok  core/ and app/ make no network calls")
print("  ok  panels construct core dataclasses with valid fields")
print("  ok  main_window calls only existing panel methods")
