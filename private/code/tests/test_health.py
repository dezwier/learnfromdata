from fastapi.testclient import TestClient

from app import health, main
from app.code import categories

BLOCK = "\n".join(f"    total = total + values[{i}] * weight_{i}" for i in range(10))


def _texts():
    return {
        "app/lib/main.dart": "import 'package:demo/src/home.dart';\nvoid main() {}\n",
        "app/lib/src/home.dart": (
            "import 'shared.dart';\n"
            "import 'stub.dart'\n    if (dart.library.io) 'io_impl.dart';\n"
            "class Home {}\n"
        ),
        "app/lib/src/shared.dart": "class Shared {}\n",
        "app/lib/src/stub.dart": "int x = 1;\n",
        "app/lib/src/io_impl.dart": "int x = 2;\n",
        "app/lib/src/old_screen.dart": "class OldScreen {}\n" * 5,
        "app/lib/feature/feature.dart": "/// Feature API.\nlibrary;\n\nexport 'src/a.dart'\n    show A,\n        B;\n",
        "api/app/main.py": (
            "from fastapi import APIRouter\nrouter = APIRouter()\n\n"
            "@router.get('/x')\ndef route_x():\n    return used()\n\n"
            "def used():\n    return 1\n\n"
            "def never_called():\n    return 2\n\n"
            "def only_tested():\n    return 3\n\n"
            "def registered():\n    return 4\n\nJOBS = {'registered': None}\n"
            f"\ndef first(values):\n    total = 0\n{BLOCK}\n    return total\n"
            f"\ndef second(values):\n    total = 0\n{BLOCK}\n    return total\n"
        ),
        "api/tests/test_main.py": "from app.main import only_tested\n\ndef test_it():\n    assert only_tested() == 3\n",
        "docs/README.md": "# Docs\n" * 900,
    }


def test_dead_dart_follows_conditional_imports_and_skips_barrels_and_entry_points():
    dead = {d["path"] for d in health.dead_dart(_texts())}
    assert dead == {"app/lib/src/old_screen.dart"}


def test_dead_python_skips_routes_and_registered_names_and_marks_tests_only():
    dead = {d["name"]: d["where"] for d in health.dead_python(_texts())}
    assert dead == {"never_called": "nowhere", "only_tested": "tests only", "first": "nowhere", "second": "nowhere"}


def test_duplication_finds_the_repeated_block_and_longest_skips_markdown():
    texts = _texts()
    cats = {p: categories(p) for p in texts}
    dup = health.duplication(texts, cats)
    assert dup["duplicatedLines"] >= 2 * 10
    (block,) = [b for b in dup["blocks"] if b["a"]["path"] == "api/app/main.py"]
    assert block["b"]["path"] == "api/app/main.py" and block["significant"] >= 10
    longest = health.longest_files(texts, cats)
    assert longest["files"][0]["path"] == "api/app/main.py" and longest["over500"] == 0


def test_api_health(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "")
    monkeypatch.setattr(main.code_store, "start", lambda: None)
    r = TestClient(main.app).get("/api/health")
    assert r.status_code == 200
    assert {a["slug"] for a in r.json()["apps"]} >= {"talivo", "mesozoica"}
