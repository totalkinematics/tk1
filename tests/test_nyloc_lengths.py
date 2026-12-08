"""No nylon-insert nut sits on a typed-in screw length (SR2-5, SR2-4).

A typed length does not follow the sheets it clamps: when T01 went to 0.125 in, 28 torso screws would have ended
inside their nuts with no test failing. Every screw that runs through a nyloc nut comes from b.through_bolt.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from cad import torso
from cad.lib import build as b

CAD = Path(__file__).resolve().parents[1] / "cad"
TYPED = re.compile(r"\bM\d+(?:\.\d+)?\s*[x×]\s*\d+\b")
TYPED_DOWEL = re.compile(r"dowel pin .*?\s*[x×]\s*\d+", re.IGNORECASE)
ALLOWED_THREAD_PHRASE = re.compile(
    r"\bM\d+(?:\.\d+)?\s*[x×]\s*\d+(?:\.\d+)?(?:\s*mm)?\s*(?:brass\s+)?(?:heat-set inserts?|helical-insert tap)\b",
    re.IGNORECASE,
)


def _matches_hardcoded(text: str) -> bool:
    cleaned = ALLOWED_THREAD_PHRASE.sub("", text)
    return bool(TYPED.search(cleaned) or TYPED_DOWEL.search(cleaned))


def _docstring_nodes(tree: ast.AST) -> set[ast.AST]:
    """Docstrings (module/class/function and standalone PEP-258 attribute docstrings) are prose, not specs."""
    docs: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            docs.add(node.value)
    return docs


def _resolve_scalar(expr: ast.AST, env: dict[str, object]) -> object | None:
    """Resolve a literal str/int/float, Name constant binding, or string expression (f-string, +, %, .format)."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, int, float)) and not isinstance(expr.value, bool):
        return expr.value
    if isinstance(expr, ast.Name) and expr.id in env:
        return env[expr.id]
    if isinstance(expr, ast.JoinedStr):
        parts: list[str] = []
        for value in expr.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                resolved = _resolve_scalar(value.value, env)
                parts.append(str(resolved) if resolved is not None else "{...}")
        return "".join(parts)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _resolve_scalar(expr.left, env)
        right = _resolve_scalar(expr.right, env)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mod):
        left = _resolve_scalar(expr.left, env)
        if isinstance(left, str):
            if isinstance(expr.right, ast.Tuple):
                vals = tuple(_resolve_scalar(elt, env) for elt in expr.right.elts)
                if all(v is not None for v in vals):
                    try:
                        return left % vals
                    except TypeError:
                        return None
            else:
                right = _resolve_scalar(expr.right, env)
                if right is not None:
                    try:
                        return left % right
                    except TypeError:
                        return None
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "format"
    ):
        tmpl = _resolve_scalar(expr.func.value, env)
        if isinstance(tmpl, str):
            pos = [_resolve_scalar(a, env) for a in expr.args]
            kw = {k.arg: _resolve_scalar(k.value, env) for k in expr.keywords if k.arg is not None}
            if all(v is not None for v in pos) and all(v is not None for v in kw.values()):
                try:
                    return tmpl.format(*pos, **kw)
                except (IndexError, KeyError, ValueError):
                    return None
    return None


def _resolve_string(expr: ast.AST, env: dict[str, object]) -> str | None:
    resolved = _resolve_scalar(expr, env)
    return resolved if isinstance(resolved, str) else None


def _child_blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """Return nested statement blocks of compound statements (excluding FunctionDef/ClassDef scopes)."""
    blocks: list[list[ast.stmt]] = []
    if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        blocks.extend([stmt.body, stmt.orelse])
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        blocks.append(stmt.body)
    elif isinstance(stmt, ast.Try):
        blocks.append(stmt.body)
        blocks.extend(handler.body for handler in stmt.handlers)
        blocks.extend([stmt.orelse, stmt.finalbody])
    elif hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar):
        blocks.append(stmt.body)
        blocks.extend(handler.body for handler in stmt.handlers)
        blocks.extend([stmt.orelse, stmt.finalbody])
    elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
        blocks.extend(case.body for case in stmt.cases)
    return [blk for blk in blocks if blk]


def _collect_bindings(stmts: list[ast.stmt], parent_env: dict[str, object]) -> dict[str, object]:
    """Collect module- or function-local constant bindings (`NAME = ...`, `NAME: T = ...`), recursing through
    compound statements (`if`/`for`/`with`/`try`/`while`/`match`) in the same lexical scope (NEON-R3-7)."""
    env = dict(parent_env)

    def visit(block: list[ast.stmt]) -> None:
        for stmt in block:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                resolved = _resolve_scalar(stmt.value, env)
                if resolved is not None:
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            env[target.id] = resolved
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and isinstance(stmt.target, ast.Name):
                resolved = _resolve_scalar(stmt.value, env)
                if resolved is not None:
                    env[stmt.target.id] = resolved
            else:
                for sub in _child_blocks(stmt):
                    visit(sub)

    visit(stmts)
    return env


def _find_hardcoded_fasteners(source: str, label: str = "<string>") -> list[str]:
    """Audit 2026-12-07, tk1-spec-cad-20 / CROSS-08 / NEON-8 / OPUS-6 / NEON-10: catch hardcoded screw or dowel
    lengths in Fastener(...) calls, default args, decorators, string literals, f-strings (with int/float/str
    interpolations), string concatenations, % formatting, and .format(...) calls anywhere in cad/."""
    tree = ast.parse(source)
    docs = _docstring_nodes(tree)
    found: list[str] = []
    seen: set[tuple[int, str]] = set()

    def record(lineno: int, text: str) -> None:
        key = (lineno, text)
        if key not in seen:
            seen.add(key)
            found.append(f"{label}:{lineno}: {text}")

    def check_expr_tree(root: ast.AST, env: dict[str, object]) -> None:
        for node in ast.walk(root):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Fastener":
                arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "spec"), None)
                if arg is not None:
                    spec = _resolve_string(arg, env)
                    if spec is not None and _matches_hardcoded(spec):
                        record(node.lineno, spec)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docs:
                if _matches_hardcoded(node.value):
                    record(node.lineno, node.value)
            elif isinstance(node, (ast.JoinedStr, ast.BinOp, ast.Call)):
                resolved = _resolve_string(node, env)
                if resolved is not None and _matches_hardcoded(resolved):
                    record(node.lineno, resolved)

    def walk_scope(stmts: list[ast.stmt], parent_env: dict[str, object]) -> None:
        env = _collect_bindings(stmts, parent_env)
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for expr in (*stmt.decorator_list, *stmt.args.defaults, *stmt.args.kw_defaults):
                    if expr is not None:
                        check_expr_tree(expr, env)
                walk_scope(stmt.body, env)
                continue
            if isinstance(stmt, ast.ClassDef):
                for expr in (*stmt.decorator_list, *stmt.bases):
                    check_expr_tree(expr, env)
                walk_scope(stmt.body, env)
                continue
            sub_blocks = _child_blocks(stmt)
            if sub_blocks:
                # Check header expressions on the compound statement itself, then walk each nested block.
                for field, val in ast.iter_fields(stmt):
                    if field in ("body", "orelse", "handlers", "finalbody", "cases"):
                        continue
                    if isinstance(val, ast.AST):
                        check_expr_tree(val, env)
                    elif isinstance(val, list):
                        for item in val:
                            if isinstance(item, ast.AST):
                                check_expr_tree(item, env)
                for block in sub_blocks:
                    walk_scope(block, env)
                continue
            check_expr_tree(stmt, env)

    walk_scope(tree.body, {})
    return found


def _string_constants(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text())
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def test_no_nyloc_fastener_has_a_typed_length() -> None:
    found = []
    for path in sorted(CAD.rglob("*.py")):
        for line, text in _string_constants(path):
            if "nyloc" in text and TYPED.search(text):
                found.append(f"{path.relative_to(CAD.parent)}:{line}: {text}")
    assert not found, "build these from b.through_bolt with their real grip:\n" + "\n".join(found)


def test_no_fastener_call_hardcodes_a_screw_or_dowel_length() -> None:
    """Audit 2026-12-07, tk1-spec-cad-20 / CROSS-08 / NEON-8 / OPUS-6: every screw or dowel Fastener(...) and
    non-docstring note/string in cad/ must derive its length from cad.lib.build helpers, not typed literals."""
    found = []
    for path in sorted(CAD.rglob("*.py")):
        found.extend(_find_hardcoded_fasteners(path.read_text(), str(path.relative_to(CAD.parent))))
    assert not found, "compute these via cad.lib.build helpers instead of typing lengths:\n" + "\n".join(found)


def test_fastener_ast_gate_catches_bypasses() -> None:
    """NEON-8 / OPUS-6 / NEON-10: verify the AST gate catches positional, keyword, f-string (incl. int/float),
    default-arg, concatenation, %, .format, spaces, multiplication sign, Name-constant, dowel, and note bypasses."""
    bypasses = [
        'Fastener("ISO 4762 M3x8 socket head, 12.9", 4, "positional")',
        'Fastener(spec="ISO 4762 M3x8 socket head, 12.9", count=4, use="keyword")',
        'Fastener(f"ISO 4762 M3x8 socket head, {grade}", 4, "f-string")',
        'Fastener(f"ISO 4762 M3x{8} socket head", 4, "f-string-int")',
        'L = 8\nFastener(f"ISO 4762 M3x{L} socket head", 4, "int-const-interp")',
        'T = "M3"\nFastener(f"ISO 4762 {T}x8 socket head", 4, "interpolated-const")',
        'SCREW = "ISO 4762 M3x8 socket head, 12.9"\nFastener(SCREW, 4, "module-name")',
        'def f():\n    s = "ISO 4762 M3x8 socket head"\n    return Fastener(s, 4, "local-name")',
        'def f(spec="ISO 4762 M3x8 socket head"):\n    return Fastener(spec, 4, "default-arg")',
        'def f(*, spec="ISO 4762 M3x8 socket head"):\n    return Fastener(spec, 4, "kw-default")',
        'Part("H02", "Head", "head", None, "PA12", "mjf", notes=("four " + "M2x" + "8 screws",))',
        'Fastener("ISO 4762 M3x%d socket head" % 8, 4, "percent-format")',
        'Fastener("ISO 4762 M3x{} socket head".format(8), 4, "dot-format")',
        'Fastener("ISO 4762 M3 x 8 socket head", 4, "spaced-x")',
        'Fastener("ISO 4762 M3×8 socket head", 4, "times-sign")',
        'Fastener("ISO 2338 dowel pin 4 m6 x 10", 2, "dowel")',
        'Fastener("ISO 2338 dowel pin 4 m6 x10", 2, "dowel-no-space-after-x")',
        'Fastener("ISO 2338 dowel pin 4 m6×10", 2, "dowel-no-spaces-times")',
        'def f(flag):\n    if flag:\n        L = 8\n        return Fastener(f"ISO 4762 M3x{L} socket head", 4, "if-block-local")',
        'def f(flag):\n    if flag:\n        L = 8\n    return Fastener(f"ISO 4762 M3x{L} socket head", 4, "if-block-enclosing")',
        'def f(ctx):\n    with ctx:\n        L = 10\n        return Fastener(f"ISO 4762 M4x{L} socket head", 4, "with-block-local")',
        'Fastener("M3 x 4 mm brass heat-set insert and ISO 4762 M3x8 socket head", 2, "allowed-phrase-piggyback")',
        'Fastener("M8 x 15 helical-insert tap with M4x12 screw", 2, "helical-tap-piggyback")',
        'Part("H02", "Head", "head", None, "PA12", "mjf", notes=("four M2x8 screws",))',
    ]
    for snippet in bypasses:
        assert _find_hardcoded_fasteners(snippet), f"AST gate missed bypass: {snippet!r}"
    allowed = (
        '"""Docstring mentioning M3x8 stays allowed."""\n'
        'SCREW = b.socket_head("M3", 3.0, 4.3)\n'
        '"""Attribute docstring mentioning M3x8 stays allowed."""\n'
        'Fastener(SCREW, 4, "computed")\n'
        'Fastener("Misumi CBM8-20 screw with HNTT8-8 T-nut, supplied in the HBLFSSW8-SET", 8, "vendor kit")\n'
        'Fastener("M3 x 4 mm brass heat-set insert", 2, "insert")\n'
    )
    assert _find_hardcoded_fasteners(allowed) == []


@pytest.mark.parametrize(
    ("use", "thread", "grip"),
    [
        ("T02 to T01 top flange", "M4", torso.TOP_SHEET + torso.SHEET),
        ("three trays to T01", "M4", torso.SHEET + torso.TRAY_SHEET),
        ("T06 to T01 rear flange", "M3", torso.BACK_PANEL + torso.SHEET),
    ],
)
def test_torso_nyloc_screws_stand_out_past_their_nuts(use: str, thread: str, grip: float) -> None:
    spec = next(f.spec for f in torso.build().fasteners if f.use == use)
    length = int(re.search(rf"{thread}x(\d+)", spec).group(1))
    beyond = length - grip - b.NYLOC_HEIGHT[thread]
    assert beyond >= b.NUT_RUN_OUT * b.PITCH[thread] - 1e-6, f"{use}: {spec} stands {beyond:.2f} mm past its nut"
