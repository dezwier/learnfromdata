#!/usr/bin/env python3
"""File-size budget for an app repo: no file grows past its cap (spec: shared/ci/SPEC.md, "File sizes").

Run from anywhere inside the app repo:

    python3 check_hotspots.py                 check every rule
    python3 check_hotspots.py --only python   one rule (CI: the backend job checks python, the flutter job dart)
    python3 check_hotspots.py --baseline      rewrite hotspot_allowlist.json from today's sizes
    python3 check_hotspots.py --root DIR      check a copy of the repo that is not a git checkout (prepush)

Caps: Dart 800 lines a file under the Flutter app's lib/ (generated code exempt), Python 600 under
the backend's app/, a Dart `part` library (host plus parts) 1200. Files already past their cap sit in
hotspot_allowlist.json at the repo root with their line count: growing fails. Shrinking only warns,
also back under the cap or gone: `make hotspot-baseline` then tidies the list, but nothing has to.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PART_LIBRARY_MAX_LINES = 1200
PART_DIRECTIVE = re.compile(r"^part\s+'([^']+)'\s*;", re.MULTILINE)
GENERATED = re.compile(r"(^|/)generated/|\.(g|freezed|gr|mocks)\.dart$")


@dataclass(frozen=True)
class Rule:
    name: str
    root: str  # folder under the repo root
    suffix: str
    max_lines: int


def repo_root() -> Path:
    out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if out.returncode:
        sys.exit("check_hotspots: run it inside an app repo")
    return Path(out.stdout.strip())


def find_rules(root: Path) -> list[Rule]:
    """The app's folders, by the studio's names: Flutter in app/, flutter/ or frontend/; the API in api/ or backend/."""
    rules = []
    for d in ("app", "flutter", "frontend"):
        if (root / d / "pubspec.yaml").is_file():
            rules.append(Rule("dart", f"{d}/lib", ".dart", 800))
            break
    for d in ("api", "backend"):
        if (root / d / "app").is_dir():
            rules.append(Rule("python", f"{d}/app", ".py", 600))
            break
    return rules


class Budget:
    def __init__(self, root: Path, rules: list[Rule]):
        self.root = root
        self.rules = rules
        self.allowlist_path = root / "hotspot_allowlist.json"

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def files(self, rule: Rule) -> list[Path]:
        base = self.root / rule.root
        found = [p for p in base.rglob(f"*{rule.suffix}") if p.is_file()] if base.is_dir() else []
        return sorted(p for p in found if not GENERATED.search(self.rel(p)))

    @staticmethod
    def lines(path: Path) -> int:
        with path.open(encoding="utf-8") as f:
            return sum(1 for _ in f)

    def rule_for(self, rel: str) -> Rule | None:
        for rule in self.rules:
            if rel.startswith(rule.root + "/") and rel.endswith(rule.suffix) and not GENERATED.search(rel):
                return rule
        return None

    def measure_files(self) -> dict[str, int]:
        return {self.rel(p): self.lines(p) for rule in self.rules for p in self.files(rule)}

    def measure_part_libraries(self) -> tuple[dict[str, int], list[str]]:
        libraries, dangling = {}, []
        for rule in self.rules:
            if rule.name != "dart":
                continue
            for host in self.files(rule):
                text = host.read_text(encoding="utf-8")
                parts = PART_DIRECTIVE.findall(text)
                if not parts:
                    continue
                total = len(text.splitlines())
                for part in parts:
                    target = (host.parent / part).resolve()
                    if target.is_file():
                        total += self.lines(target)
                    else:
                        dangling.append(f"{self.rel(host)} -> {part}")
                libraries[self.rel(host)] = total
        return libraries, dangling

    def load_allowlist(self) -> dict[str, dict[str, int]]:
        if not self.allowlist_path.is_file():
            return {"files": {}, "part_libraries": {}}
        data = json.loads(self.allowlist_path.read_text(encoding="utf-8"))
        return {"files": data.get("files", {}), "part_libraries": data.get("part_libraries", {})}

    def write_allowlist(self, files: dict[str, int], libraries: dict[str, int]) -> None:
        payload = {
            "_comment": "Files past the size budget (learnfromdata shared/ci/check_hotspots.py), at their "
                        "current line count. Growing fails CI; after a split, rerun `make hotspot-baseline`.",
            "files": dict(sorted(files.items())),
            "part_libraries": dict(sorted(libraries.items())),
        }
        self.allowlist_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def compare(label: str, actual: dict[str, int], allowed: dict[str, int], cap_for) -> tuple[list[str], list[str]]:
    failures, ratchets = [], []
    for path, limit in sorted(allowed.items()):
        cap = cap_for(path)
        if cap is None:
            continue  # another job's rule (--only), or no rule at all: see the full run
        if path not in actual:
            ratchets.append(f"{label} {path}: gone, still in the allowlist")
            continue
        size = actual[path]
        if size <= cap:
            ratchets.append(f"{label} {path}: {size} lines, under the {cap} cap again, still in the allowlist")
        elif size > limit:
            failures.append(f"{label} {path}: {size} lines, allowed {limit} (+{size - limit}); split it, don't grow it")
        elif size < limit:
            ratchets.append(f"{label} {path}: {size} lines, the allowlist says {limit}")
    for path, size in sorted(actual.items()):
        cap = cap_for(path)
        if path not in allowed and cap is not None and size > cap:
            failures.append(f"{label} {path}: {size} lines, over the {cap} cap; split it")
    return failures, ratchets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["dart", "python"], help="check one rule")
    parser.add_argument("--baseline", action="store_true", help="rewrite hotspot_allowlist.json from today's sizes")
    parser.add_argument("--root", type=Path, help="the repo's folder, when it is not a git checkout")
    args = parser.parse_args()

    root = args.root.resolve() if args.root else repo_root()
    all_rules = find_rules(root)
    rules = [r for r in all_rules if not args.only or r.name == args.only]
    budget = Budget(root, rules)

    if args.baseline:
        if args.only:
            sys.exit("check_hotspots: --baseline covers every rule; leave out --only")
        files = {p: n for p, n in budget.measure_files().items() if n > budget.rule_for(p).max_lines}
        libraries = {p: n for p, n in budget.measure_part_libraries()[0].items() if n > PART_LIBRARY_MAX_LINES}
        budget.write_allowlist(files, libraries)
        print(f"check_hotspots: wrote hotspot_allowlist.json, {len(files)} file(s), {len(libraries)} part library(ies)")
        return 0

    if not rules:
        print(f"check_hotspots: no {args.only or 'app'} folder here; nothing to check")
        return 0

    allowlist = budget.load_allowlist()
    sizes = budget.measure_files()
    libraries, dangling = budget.measure_part_libraries()
    failures = [f"part directive points at a missing file: {d}" for d in dangling]
    f1, r1 = compare("file", sizes, allowlist["files"], lambda p: (r.max_lines if (r := budget.rule_for(p)) else None))
    dart_on = any(r.name == "dart" for r in rules)
    f2, r2 = compare("part library", libraries, allowlist["part_libraries"],
                     lambda p: PART_LIBRARY_MAX_LINES if dart_on and budget.rule_for(p) else None)
    failures += f1 + f2

    caps = ", ".join(f"{r.name} {r.max_lines} under {r.root}" for r in rules)
    print(f"File sizes ({caps}; part library {PART_LIBRARY_MAX_LINES}): {len(sizes)} files measured")
    if r1 + r2:
        print("\nSmaller than the allowlist says (fine; `make hotspot-baseline` tidies the list):")
        print("\n".join(f"  {line}" for line in r1 + r2))
    if failures:
        print("\nOver budget:")
        print("\n".join(f"  {line}" for line in failures))
        return 1
    print("All files within budget.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
