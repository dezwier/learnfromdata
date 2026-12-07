"""Code health of one repo at its newest commit: dead code, duplication and the longest files.

Run by the sync thread (app/code.py) whenever a repo's head moves; the result is kept with the repo.

- Dead code (candidates, to check before deleting):
  - Dart: files under a Flutter package's lib/ that no import, export or part (conditional imports
    included) names. Entry points (lib/main*.dart, files directly in lib/) and barrels (files of
    only exports) are left out.
  - Python: functions, methods and classes that vulture finds unused in the non-test code; left out
    when decorated (routes, validators, event hooks), framework hooks (dispatch, __dunder__),
    named in a string anywhere (registries, `arq app.worker.X`), or in a migration. "tests only"
    when only tests use them.
- Duplication: blocks of at least WINDOW significant lines (blank lines, comments, imports and lone
  brackets ignored, whitespace trimmed) that appear more than once, in the same language. Tests and
  migrations are left out: they repeat by design.
- Longest files: physical lines per code file (Markdown left out).
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

WINDOW = 8
MAX_OCCURRENCES = 12  # boilerplate repeated everywhere is not worth listing pair by pair
LONG = (500, 800)

IMPORT_STMT = re.compile(r"^\s*(?:import|export|part)\s[^;]*;", re.M)
QUOTED_DART = re.compile(r"""['"]([^'"]+\.dart)['"]""")
PY_HOOKS = {"dispatch", "lifespan", "startup", "shutdown", "Config", "model_config", "upgrade", "downgrade"}
DECORATOR_HOOK = re.compile(r"router\.|app\.|validator|on_event|exception_handler|middleware|listens_for|"
                            r"\.(get|post|put|patch|delete|websocket|route|command|task|fixture)\b|property|setter|"
                            r"cached_property|overload|abstractmethod|staticmethod_hook")
TESTISH = re.compile(r"(^|/)(tests?|integration_test|__tests__)/|(^|/)test_[^/]+\.py$|_test\.(dart|py)$|conftest\.py$")


# ---------------------------------------------------------------- reading the tree

def read_tree(git, paths: list[str], rev: str = "HEAD") -> dict[str, str]:
    """Contents of the given paths at `rev`, through one `git cat-file --batch`."""
    if not paths:
        return {}
    data = "".join(f"{rev}:{p}\n" for p in paths).encode()
    out = git("cat-file", "--batch", input=data)
    texts: dict[str, str] = {}
    i = 0
    for p in paths:
        nl = out.index(b"\n", i)
        header = out[i:nl].split()
        if len(header) < 3 or header[1] != b"blob":
            i = nl + 1
            continue
        size = int(header[2])
        texts[p] = out[nl + 1: nl + 1 + size].decode("utf-8", "replace")
        i = nl + 1 + size + 1
    return texts


def line_count(text: str) -> int:
    return text.count("\n") + (0 if text.endswith("\n") or not text else 1)


# ---------------------------------------------------------------- longest files

def longest_files(texts: dict[str, str], cats: dict[str, dict], top: int = 50) -> dict:
    files = [(line_count(t), p) for p, t in texts.items() if not p.endswith(".md")]
    files.sort(reverse=True)
    return {
        "over500": sum(1 for n, _ in files if n > LONG[0]),
        "over800": sum(1 for n, _ in files if n > LONG[1]),
        "files": [{"path": p, "lines": n, "part": cats[p]["part"], "feature": cats[p]["feature"]} for n, p in files[:top]],
    }


# ---------------------------------------------------------------- duplication

def _significant(path: str, text: str) -> list[tuple[int, str]]:
    """(1-based line number, normalized line) for the lines that carry code."""
    py = path.endswith(".py")
    out = []
    in_block = False
    for no, raw in enumerate(text.split("\n"), 1):
        s = raw.strip()
        if not s:
            continue
        if not py:
            if in_block:
                if "*/" in s:
                    in_block = False
                continue
            if s.startswith("/*"):
                in_block = "*/" not in s
                continue
            if s.startswith("//") or s.startswith("*"):
                continue
            if s.startswith(("import ", "export ", "part ", "library ")):
                continue
        else:
            if s.startswith("#") or s.startswith(("import ", "from ")):
                continue
        if len(re.sub(r"[\s\)\]\}\(\[\{;,:]", "", s)) < 2:
            continue  # lone brackets
        out.append((no, re.sub(r"\s+", " ", s)))
    return out


def duplication(texts: dict[str, str], cats: dict[str, dict], top: int = 50) -> dict:
    by_lang: dict[str, list[str]] = defaultdict(list)
    for p in texts:
        if cats[p]["part"] in ("Docs", "Tests", "Migrations"):
            continue  # tests and migrations repeat by design
        by_lang[cats[p]["language"]].append(p)
    total = dup = 0
    blocks = []
    for lang, paths in by_lang.items():
        sig = {p: _significant(p, texts[p]) for p in paths}
        windows: dict[bytes, list[tuple[str, int]]] = defaultdict(list)
        for p, lines in sig.items():
            total += len(lines)
            for i in range(len(lines) - WINDOW + 1):
                h = hashlib.blake2b("\n".join(l for _, l in lines[i:i + WINDOW]).encode(), digest_size=12).digest()
                windows[h].append((p, i))
        marked: dict[str, set[int]] = defaultdict(set)
        pairs: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
        for occ in windows.values():
            if len(occ) < 2:
                continue
            for p, i in occ:
                marked[p].update(range(i, i + WINDOW))
            first = occ[0]
            for other in occ[1:MAX_OCCURRENCES]:
                a, b = sorted([first, other])
                if a[0] == b[0] and abs(a[1] - b[1]) < WINDOW:
                    continue  # overlaps itself (repeated lines in a row)
                pairs[(a[0], b[0])].add((a[1], b[1]))
        dup += sum(len(v) for v in marked.values())
        # Merge consecutive window matches into blocks.
        for (pa, pb), starts in pairs.items():
            for ia, ib in sorted(starts):
                if (ia - 1, ib - 1) in starts:
                    continue
                n = 0
                while (ia + n, ib + n) in starts:
                    n += 1
                size = n + WINDOW - 1
                la, lb = sig[pa], sig[pb]
                blocks.append({
                    "lines": la[min(ia + size - 1, len(la) - 1)][0] - la[ia][0] + 1,
                    "significant": size,
                    "a": {"path": pa, "line": la[ia][0]},
                    "b": {"path": pb, "line": lb[ib][0]},
                    "language": lang,
                })
    blocks.sort(key=lambda b: b["significant"], reverse=True)
    return {
        "significantLines": total,
        "duplicatedLines": dup,
        "percent": round(100 * dup / total, 1) if total else 0.0,
        "blocks": blocks[:top],
    }


# ---------------------------------------------------------------- dead code: Dart

def dead_dart(texts: dict[str, str]) -> list[dict]:
    dart = {p: t for p, t in texts.items() if p.endswith(".dart")}
    roots = sorted({p[: p.index("/lib/") + 1] if "/lib/" in p else "" for p in dart if p.startswith("lib/") or "/lib/" in p})
    referenced: set[str] = set()
    for p, t in dart.items():
        for stmt in IMPORT_STMT.findall(t):
            for target in QUOTED_DART.findall(stmt):
                if target.startswith("package:"):
                    tail = target.split("/", 1)[1] if "/" in target else ""
                    pkg = target[len("package:"): target.index("/")] if "/" in target else ""
                    referenced.add(f"package:{pkg}/{tail}")
                    referenced.add(f"*/lib/{tail}")
                elif not target.startswith("dart:"):
                    referenced.add(os.path.normpath(os.path.join(os.path.dirname(p), target)))
    out = []
    for p, t in dart.items():
        root = next((r for r in roots if p.startswith(r + "lib/")), None)
        if root is None:
            continue
        inner = p[len(root) + 4:]
        if "/" not in inner or os.path.basename(p).startswith("main"):
            continue  # entry points and package APIs
        if os.path.normpath(p) in referenced or f"*/lib/{inner}" in referenced:
            continue
        code = "\n".join(l for l in t.split("\n") if not l.strip().startswith("//"))
        stmts = [x.strip() for x in code.split(";") if x.strip()]
        if stmts and all(x.startswith(("export ", "library")) for x in stmts):
            continue  # barrel: only exports
        out.append({"path": p, "name": os.path.basename(p), "kind": "file", "lines": line_count(t), "line": 1, "where": "nowhere"})
    return out


# ---------------------------------------------------------------- dead code: Python

def dead_python(texts: dict[str, str]) -> list[dict]:
    try:
        import vulture
    except ImportError:  # pragma: no cover - vulture is in requirements.txt
        return []
    prod = {p: t for p, t in texts.items() if p.endswith(".py") and not TESTISH.search(p) and "/alembic/" not in p and "/migrations/" not in p}
    tests = {p: t for p, t in texts.items() if p.endswith(".py") and TESTISH.search(p)}
    if not prod:
        return []
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)  # macOS: /var is a link to /private/var, which vulture reports
        for p, t in prod.items():
            f = Path(tmp, p)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(t)
        v = vulture.Vulture()
        v.scavenge([tmp])
        unused = v.get_unused_code(min_confidence=60)
        strings = "\n".join(re.findall(r"""["'][^"'\n]*["']""", "\n".join(texts.values())))
        trees: dict[str, ast.AST] = {}
        for item in unused:
            if item.typ not in ("function", "method", "class"):
                continue
            name = item.name
            if name.startswith("__") or name in PY_HOOKS:
                continue
            if re.search(r"\b%s\b" % re.escape(name), strings):
                continue
            rel = os.path.relpath(str(item.filename), tmp)
            if rel not in trees:
                try:
                    trees[rel] = ast.parse(prod[rel])
                except SyntaxError:
                    continue
            node = next((n for n in ast.walk(trees[rel]) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                         and n.name == name and n.lineno == item.first_lineno), None)
            if node is None:
                continue
            if any(DECORATOR_HOOK.search(ast.unparse(d)) for d in node.decorator_list):
                continue
            used_by_tests = any(re.search(r"\b%s\b" % re.escape(name), t) for t in tests.values())
            out.append({"path": rel, "name": name, "kind": item.typ, "line": node.lineno,
                        "lines": node.end_lineno - node.lineno + 1, "where": "tests only" if used_by_tests else "nowhere"})
    return out


def dead_code(texts: dict[str, str]) -> dict:
    items = dead_dart(texts) + dead_python(texts)
    items.sort(key=lambda i: i["lines"], reverse=True)
    return {
        "lines": sum(i["lines"] for i in items if i["where"] == "nowhere"),
        "testsOnlyLines": sum(i["lines"] for i in items if i["where"] == "tests only"),
        "count": sum(1 for i in items if i["where"] == "nowhere"),
        "items": items[:100],
    }


# ---------------------------------------------------------------- all together

def analyze(git, categories, rev: str = "HEAD") -> dict:
    """`git(*args, input=bytes) -> bytes` runs git on the repo; `categories(path)` as in app/code.py."""
    paths = [p for p in git("ls-tree", "-r", "--name-only", rev).decode().split("\n") if p and categories(p)]
    texts = read_tree(git, paths, rev)
    cats = {p: categories(p) for p in texts}
    return {
        "files": len(texts),
        "longest": longest_files(texts, cats),
        "duplication": duplication(texts, cats),
        "dead": dead_code(texts),
    }
