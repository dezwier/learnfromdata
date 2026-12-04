from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app import data, main
from app.apps import LEARNFROMDATA_PROJECT, TALIVO_PROJECT, app_for
from app.pricing import cost
from app.railway import Railway, RailwayError

MESO = "5d3b1c93-dc81-496e-96cb-dac829f0c673"
NOW = datetime(2026, 12, 4, 12, tzinfo=timezone.utc)


class FakeRailway:
    """Three projects: learnfromdata (website), Talivo (API, production and staging) and Mesozoica."""

    def projects(self, ids):
        return [
            {"id": LEARNFROMDATA_PROJECT, "name": "learnfromdata", "workspaceId": "w1",
             "services": {"edges": [{"node": {"id": "web", "name": "learnfromdata-web"}},
                                    {"node": {"id": "pa", "name": "private-auth"}},
                                    {"node": {"id": "pacc", "name": "private-accounting"}}]},
             "environments": {"edges": [{"node": {"id": "prod0", "name": "production"}}]}},
            {"id": TALIVO_PROJECT, "name": "talivo", "workspaceId": "w1",
             "services": {"edges": [{"node": {"id": "api", "name": "FastAPI backend"}}]},
             "environments": {"edges": [{"node": {"id": "prod", "name": "production"}},
                                        {"node": {"id": "stage", "name": "staging"}}]}},
            {"id": MESO, "name": "ideal-enchantment", "workspaceId": "w1",
             "services": {"edges": [{"node": {"id": "meso", "name": "mesozoica"}}]},
             "environments": {"edges": [{"node": {"id": "prod2", "name": "production"}}]}},
        ]

    def billing(self, workspace_id):
        return {"name": "ws", "plan": "HOBBY",
                "customer": {"currentUsage": 7.5, "billingPeriod": {"start": "2026-12-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"}}}

    def metrics(self, project_id, measurements, start, end, step):
        if project_id == LEARNFROMDATA_PROJECT:
            return [{"measurement": "MEMORY_USAGE_GB", "tags": {"serviceId": "web", "environmentId": "prod0"},
                     "values": [{"ts": 3600, "value": 0.1}, {"ts": 7200, "value": 0.2}]},
                    {"measurement": "MEMORY_USAGE_GB", "tags": {"serviceId": "pa", "environmentId": "prod0"},
                     "values": [{"ts": 3600, "value": 0.05}]},
                    {"measurement": "MEMORY_USAGE_GB", "tags": {"serviceId": "pacc", "environmentId": "prod0"},
                     "values": [{"ts": 3600, "value": 0.07}]}]
        if project_id == TALIVO_PROJECT:
            return [
                {"measurement": "MEMORY_USAGE_GB", "tags": {"serviceId": "api", "environmentId": "prod"},
                 "values": [{"ts": 3600, "value": 0.25}]},
                {"measurement": "MEMORY_USAGE_GB", "tags": {"serviceId": "api", "environmentId": "stage"},
                 "values": [{"ts": 3600, "value": 0.05}]},
                {"measurement": "CPU_USAGE", "tags": {"serviceId": "gone", "environmentId": "prod"},
                 "values": [{"ts": 3600, "value": 9}]},
            ]
        if project_id != MESO:
            return []
        return [{"measurement": "CPU_USAGE", "tags": {"serviceId": "meso", "environmentId": "prod2"},
                 "values": [{"ts": 3600, "value": 0.01}]}]

    def usage(self, project_id, measurements, start, end):
        if project_id == LEARNFROMDATA_PROJECT:
            return [{"measurement": "MEMORY_USAGE_GB", "value": 4320, "tags": {"serviceId": "web", "environmentId": "prod0"}}]  # $1
        if project_id == TALIVO_PROJECT:
            return [{"measurement": "MEMORY_USAGE_GB", "value": 8640, "tags": {"serviceId": "api", "environmentId": "prod"}},  # $2
                    {"measurement": "MEMORY_USAGE_GB", "value": 4320, "tags": {"serviceId": "api", "environmentId": "stage"}}]  # $1
        if project_id != MESO:
            return []
        return [{"measurement": "CPU_USAGE", "value": 2160, "tags": {"serviceId": "meso", "environmentId": "prod2"}}]  # $1

    def estimated_usage(self, project_id, measurements):
        if project_id == LEARNFROMDATA_PROJECT:
            return [{"measurement": "MEMORY_USAGE_GB", "estimatedValue": 8640}]  # $2
        if project_id == TALIVO_PROJECT:
            return [{"measurement": "MEMORY_USAGE_GB", "estimatedValue": 25920}]  # $6
        if project_id != MESO:
            return []
        return [{"measurement": "CPU_USAGE", "estimatedValue": 4320}]  # $2


def test_services_map_to_apps():
    assert app_for(TALIVO_PROJECT, "ARQ worker user").slug == "talivo"
    assert app_for(LEARNFROMDATA_PROJECT, "admin-web").slug == "learnfromdata"
    assert app_for(LEARNFROMDATA_PROJECT, "private-auth").slug == "learnfromdata"
    assert app_for(MESO, "anything").slug == "mesozoica"
    assert app_for("other-project", "x") is None


def test_prices():
    assert cost("CPU_USAGE", 30 * 24 * 60) == pytest.approx(20)
    assert cost("MEMORY_USAGE_GB", 30 * 24 * 60) == pytest.approx(10)
    assert cost("NETWORK_TX_GB", 10) == pytest.approx(0.5)
    assert cost("NETWORK_RX_GB", 10) == 0


@pytest.fixture(autouse=True)
def fresh_totals():
    data._totals.clear()


def test_collect_per_app():
    out = data.collect(FakeRailway(), "7d", now=NOW)
    apps = {a["slug"]: a for a in out["apps"]}
    assert out["billing"]["currentUsage"] == 7.5 and out["billing"]["plan"] == "HOBBY"
    assert apps["learnfromdata"]["monthCost"] == pytest.approx(1)
    assert {s["name"] for s in apps["learnfromdata"]["services"]} == {"learnfromdata-web", "private-auth", "private-accounting"}
    assert apps["talivo"]["monthCost"] == pytest.approx(3)
    # each project's own estimate
    assert apps["learnfromdata"]["projectedCost"] == pytest.approx(2)
    assert apps["talivo"]["projectedCost"] == pytest.approx(6)
    assert apps["mesozoica"]["projectedCost"] == pytest.approx(2)
    # Talivo memory: production and staging summed per app, one row each per environment
    assert apps["talivo"]["series"]["MEMORY_USAGE_GB"] == [[3600, pytest.approx(0.3)]]
    assert {(s["name"], s["environment"], s["monthCost"]) for s in apps["talivo"]["services"]} == {
        ("FastAPI backend", "production", 2), ("FastAPI backend", "staging", 1)}
    assert "envKey" not in apps["talivo"]["services"][0]
    # a deleted service's samples are left out
    assert apps["talivo"]["series"]["CPU_USAGE"] == []
    assert apps["encyclopia"]["services"] == [] and apps["encyclopia"]["monthCost"] == 0


def test_api_needs_the_gate_and_is_read_only(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "s3cret")
    monkeypatch.setattr(main, "railway", lambda: FakeRailway())
    main._cache.clear()
    c = TestClient(main.app)
    assert c.get("/api/usage").status_code == 403
    assert c.get("/health").text == "ok"
    gate = {"x-private-gate": "s3cret"}
    r = c.get("/api/usage?range=24h", headers=gate)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert c.get("/api/usage?range=1y", headers=gate).status_code == 400
    assert c.post("/api/usage", headers=gate).status_code == 405


def test_public_view_hides_the_bill_ids_and_private_services(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "s3cret")
    monkeypatch.setattr(main, "railway", lambda: FakeRailway())
    main._cache.clear()
    c = TestClient(main.app)
    gate = {"x-private-gate": "s3cret"}
    pub = c.get("/api/usage", headers=gate).json()
    assert pub["scope"] == "public"
    assert pub["billing"] == {"periodStart": "2026-12-01T00:00:00Z", "periodEnd": "2027-01-01T00:00:00Z"}
    text = str(pub)
    for secret in ("7.5", "HOBBY", "'ws'", "private-auth", "private-accounting", "'id'"):
        assert secret not in text
    lfd = next(a for a in pub["apps"] if a["slug"] == "learnfromdata")
    assert [s["name"] for s in lfd["services"]] == ["learnfromdata-web", "Private apps"]
    assert lfd["services"][1]["series"]["MEMORY_USAGE_GB"] == [[3600, pytest.approx(0.12)]]
    assert lfd["monthCost"] == pytest.approx(1)  # app totals unchanged
    talivo = next(a for a in pub["apps"] if a["slug"] == "talivo")
    assert {s["name"] for s in talivo["services"]} == {"FastAPI backend"}

    full = c.get("/api/usage", headers={**gate, "x-usage-scope": "admin"}).json()
    assert full["scope"] == "admin" and full["billing"]["currentUsage"] == 7.5
    assert "private-auth" in str(full)


def test_only_admins_can_force_a_fresh_fetch(monkeypatch):
    calls = []

    class Counting(FakeRailway):
        def projects(self, ids):
            calls.append(1)
            return super().projects(ids)

    monkeypatch.setattr(main, "GATE_SECRET", "")
    monkeypatch.setattr(main, "railway", lambda: Counting())
    main._cache.clear()
    c = TestClient(main.app)
    for _ in range(3):
        c.get("/api/usage?fresh=1")
    assert len(calls) == 1
    c.get("/api/usage?fresh=1", headers={"x-usage-scope": "admin"})
    assert len(calls) == 2


def test_client_refuses_mutations_and_needs_a_token():
    with pytest.raises(RailwayError):
        Railway("").query("{ me { id } }")
    with pytest.raises(RailwayError):
        Railway("t").query("mutation { serviceDelete(id: \"x\") }")


def test_one_project_failing_leaves_the_others_and_totals_are_reused():
    class Flaky(FakeRailway):
        calls = 0

        def usage(self, project_id, measurements, start, end):
            Flaky.calls += 1
            return super().usage(project_id, measurements, start, end)

        def metrics(self, project_id, measurements, start, end, step):
            if project_id == MESO:
                raise RailwayError("Too many usage queries are running at once.")
            return super().metrics(project_id, measurements, start, end, step)

    out = data.collect(Flaky(), "7d", now=NOW)
    assert out["errors"] == ["ideal-enchantment: Too many usage queries are running at once."]
    assert {a["slug"]: a["monthCost"] for a in out["apps"]}["talivo"] == pytest.approx(3)
    first = Flaky.calls
    data.collect(Flaky(), "24h", now=NOW)
    assert Flaky.calls == first  # billing-period totals came from the cache
