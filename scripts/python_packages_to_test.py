"""Which Python packages a push needs tested (CI: .github/workflows/python.yml).

Usage: python3 scripts/python_packages_to_test.py <changed file>...   (or the paths on stdin)
Prints one package folder per line, nothing when there is none to test: every package with a changed file, and every package that
installs one of those for its tests from this checkout ([tool.lfd] local-deps), transitively.
A change to the CI itself (ALL_IF) tests them all; so does "--all".
"""

from __future__ import annotations

import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = ["private/accounting", "private/auth", "private/baby", "private/code", "private/platform"]
# A change to any of these runs every package's tests.
ALL_IF = (
    "shared/ci/ruff.toml",
    "scripts/test_python_package.sh",
    "scripts/python_packages_to_test.py",
    ".github/workflows/python.yml",
)


def packages(root: Path = ROOT) -> list[str]:
    shared = sorted(str(p.parent.relative_to(root)) for p in root.glob("shared/*/python/pyproject.toml"))
    return shared + [p for p in PRIVATE if (root / p).is_dir()]


def local_deps(pkg: str, root: Path = ROOT) -> set[str]:
    """The packages `pkg` installs from this checkout for its tests ([tool.lfd] local-deps, paths
    from the repository root, maybe with extras). A requirements file pins learnfromdata at a
    commit instead, so a change here reaches that package only once its pins move."""
    pyproject = root / pkg / "pyproject.toml"
    if not pyproject.is_file():
        return set()
    tool = tomllib.loads(pyproject.read_text()).get("tool", {}).get("lfd", {})
    return {dep.split("[")[0].rstrip("/") for dep in tool.get("local-deps", [])}


def to_test(changed: list[str], root: Path = ROOT) -> list[str]:
    pkgs = packages(root)
    if any(f in ALL_IF for f in changed):
        return pkgs
    picked = {p for p in pkgs for f in changed if f.startswith(p + "/")}
    deps = {p: local_deps(p, root) for p in pkgs}
    grew = True
    while grew:
        more = {p for p in pkgs if p not in picked and deps[p] & picked}
        grew = bool(more)
        picked |= more
    return [p for p in pkgs if p in picked]


def main(argv: list[str]) -> None:
    if argv == ["--all"]:
        picked = packages()
    else:
        picked = to_test(argv or [line.strip() for line in sys.stdin if line.strip()])
    for pkg in picked:  # no blank line for none: the workflow would test a package named ""
        print(pkg)


if __name__ == "__main__":
    main(sys.argv[1:])
