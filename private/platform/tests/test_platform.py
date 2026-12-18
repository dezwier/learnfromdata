from datetime import datetime, timezone

import pytest
from app import data, main
from app.apps import LEARNFROMDATA_PROJECT, TALIVO_PROJECT, app_for
from app.pricing import cost
from app.railway import Railway, RailwayError
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def no_ecb(monkeypatch):
    """Endpoints never read the ECB in tests."""
    monkeypatch.setattr(main, "eur_per_usd", lambda: {"eurPerUsd": 0.9, "date": "2026-12-04", "source": "ECB"})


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


def test_one_view_for_everyone_with_the_bill_and_no_ids(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "s3cret")
    monkeypatch.setattr(main, "railway", lambda: FakeRailway())
    main._cache.clear()
    c = TestClient(main.app)
    gate = {"x-private-gate": "s3cret"}
    out = c.get("/api/usage", headers=gate).json()
    assert out["billing"]["currentUsage"] == 7.5
    assert "'id'" not in str(out)
    lfd = next(a for a in out["apps"] if a["slug"] == "learnfromdata")
    assert {s["name"] for s in lfd["services"]} == {"learnfromdata-web", "private-auth", "private-accounting"}


def test_nobody_can_force_a_fresh_fetch(monkeypatch):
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
        c.get("/api/usage?fresh=1", headers={"x-usage-scope": "admin"})
    assert len(calls) == 1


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


# ---- OpenAI usage per app (app/llm.py)

from app import llm  # noqa: E402

LLM_ROWS = {
    "talivo": [
        {"day": "2026-12-03", "feature": "vocab_lemma", "model": "gpt-5-mini", "calls": 10, "input_tokens": 1000,
         "cached_tokens": 400, "output_tokens": 200, "images": 0, "audio_seconds": 0, "cost_usd": 0.5},
        {"day": "2026-12-04", "feature": "vocab_image", "model": "gpt-image-2.5-flare", "calls": 2,
         "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "images": 2, "audio_seconds": 0, "cost_usd": 0.02},
        {"day": "2026-11-01", "feature": "vocab_lemma", "model": "gpt-5-mini", "calls": 99, "cost_usd": 9},  # out of range
    ],
    "mesozoica": [],
    "accounting": [{"day": "2026-12-04", "feature": "accounting_receipt", "model": "gpt-5-mini", "calls": 1,
                    "cost_usd": 0.003}],
}


def fake_get(seen):
    def get(url, headers):
        seen.append((url, headers))
        if "api-production" in url:
            raise llm.UsageError("HTTP 502")
        if "railway.internal" in url:
            return LLM_ROWS["accounting"]
        slug = "talivo" if "archipelago" in url else "mesozoica"
        return LLM_ROWS[slug]
    return get


def test_collect_llm_totals_per_app_feature_and_day(monkeypatch):
    monkeypatch.setenv("PRIVATE_GATE_SECRET", "gate")
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    seen = []
    out = llm.collect_llm("7d", key="k", get=fake_get(seen), now=NOW)
    # The private accounting service also needs the gate; the public apps only the usage key.
    assert {u.split("/api/")[0]: h for u, h in seen}["http://private-accounting.railway.internal:8080"] == {
        "X-Usage-Key": "k", "X-Private-Gate": "gate"}
    assert all(h == {"X-Usage-Key": "k"} for u, h in seen if "railway.internal" not in u)
    assert all(u.endswith("/api/v1/internal/llm-usage?days=7") for u, _ in seen)
    # Apps without an API are skipped; learnfromdata.ai's is the accounting app.
    assert [a["slug"] for a in out["apps"]] == ["learnfromdata", "talivo", "mesozoica", "encyclopia"]
    assert out["apps"][0]["breakdown"][0]["feature"] == "accounting_receipt"
    talivo = out["apps"][1]
    assert talivo["costUsd"] == 0.52 and talivo["calls"] == 12 and talivo["images"] == 2
    assert out["days"][-1] == "2026-12-04" and len(out["days"]) == 7
    assert talivo["daily"][-2:] == [["2026-12-03", 0.5], ["2026-12-04", 0.02]]
    assert talivo["breakdown"][0]["feature"] == "vocab_lemma"
    assert list(talivo["dailyByFeature"]) == ["vocab_lemma", "vocab_image"]
    assert out["errors"] == ["Encyclopia: HTTP 502"]


def test_collect_llm_without_key_reads_nothing():
    seen = []
    out = llm.collect_llm("24h", key="", get=fake_get(seen), now=NOW)
    assert seen == [] and out["errors"] == ["LFD_USAGE_KEY is not set"]


def costs_page(seen, pages):
    def get(url, headers):
        seen.append((url, headers))
        return pages[len(seen) - 1]
    return get


def bucket(day, *values):
    start = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())
    return {"object": "bucket", "start_time": start, "end_time": start + 86400,
            "results": [{"amount": {"value": v, "currency": "usd"}} for v in values]}


def test_collect_llm_adds_the_account_and_what_no_app_recorded():
    seen = []
    pages = [{"data": [bucket("2026-12-03", 2.0, 1.5), bucket("2026-11-01", 9.0)], "has_more": True, "next_page": "p2"},
             {"data": [bucket("2026-12-04", 0.01)], "has_more": False, "next_page": None}]
    out = llm.collect_llm("7d", key="k", get=fake_get([]), now=NOW, admin_key="adm",
                          get_costs=costs_page(seen, pages))
    start = int(datetime(2026, 11, 28, tzinfo=timezone.utc).timestamp())
    assert seen[0] == (f"{llm.COSTS_URL}?start_time={start}&bucket_width=1d&limit=7", {"Authorization": "Bearer adm"})
    assert seen[1][0].endswith("&page=p2") and len(seen) == 2
    account = out["account"]
    assert account["costUsd"] == 3.51 and account["daily"][-2:] == [["2026-12-03", 3.5], ["2026-12-04", 0.01]]
    # Dec 3: 3.50 billed, 0.50 recorded. Dec 4: the apps' estimate (0.023) is over OpenAI's 0.01.
    assert account["unrecordedDaily"][-2:] == [["2026-12-03", 3.0], ["2026-12-04", 0.0]]
    assert account["unrecordedUsd"] == 3.0


def test_collect_llm_without_admin_key_or_when_openai_fails_has_no_account():
    assert llm.collect_llm("7d", key="k", get=fake_get([]), now=NOW, admin_key="")["account"] is None

    def down(url, headers):
        raise llm.UsageError("HTTP 401")
    out = llm.collect_llm("7d", key="k", get=fake_get([]), now=NOW, admin_key="adm", get_costs=down)
    assert out["account"] is None and "OpenAI account: HTTP 401" in out["errors"]


def test_llm_endpoint_is_public_with_errors_hidden(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "")
    monkeypatch.setattr(main, "collect_llm", lambda r: {"range": r, "days": [], "apps": [], "errors": []})
    main._llm_cache.clear()
    c = TestClient(main.app)
    assert c.get("/api/llm?range=7d").json()["range"] == "7d"
    assert c.get("/api/llm?range=1y").status_code == 400
    monkeypatch.setattr(main, "collect_llm", lambda r: {"range": r, "days": [], "apps": [], "errors": ["talivo: https://x"]})
    main._llm_cache.clear()
    assert c.get("/api/llm?range=30d").json()["errors"] == ["some apps could not be read"]


# ---- Google Cloud billing export
from app import gcp  # noqa: E402

GCP_ROWS = [
    {"day": "2026-12-03", "project": "talivo-367f8", "service": "Cloud Text-to-Speech API", "sku": "WaveNet", "cost": "1.5", "currency": "EUR"},
    {"day": "2026-12-04", "project": "talivo-367f8", "service": "Cloud Text-to-Speech API", "sku": "WaveNet", "cost": "0.5", "currency": "EUR"},
    {"day": "2026-12-04", "project": "talivo-367f8", "service": "BigQuery", "sku": "Analysis", "cost": "0", "currency": "EUR"},
    {"day": "2026-12-04", "project": "someone-else", "service": "Compute", "sku": "VM", "cost": "3", "currency": "EUR"},
    {"day": "2026-11-01", "project": "talivo-367f8", "service": "Old", "sku": "x", "cost": "99", "currency": "EUR"},
]


def test_collect_google_per_app_service_and_day():
    seen = []

    def query(table, sql, params):
        seen.append((table, params[0]["parameterValue"]["value"]))
        assert f"`{table}`" in sql
        return GCP_ROWS

    out = gcp.collect_google("7d", table="talivo-367f8.billing_export.gcp_billing_export_v1_X", query=query, now=NOW)
    assert seen == [("talivo-367f8.billing_export.gcp_billing_export_v1_X", "2026-11-28")]
    assert out["connected"] and out["currency"] == "EUR" and out["errors"] == []
    talivo = next(a for a in out["apps"] if a["slug"] == "talivo")
    assert talivo["cost"] == 2.0 and talivo["daily"][-2:] == [["2026-12-03", 1.5], ["2026-12-04", 0.5]]
    assert talivo["breakdown"] == [{"service": "Cloud Text-to-Speech API", "sku": "WaveNet", "cost": 2.0}]  # zero rows dropped
    assert list(talivo["dailyByService"]) == ["Cloud Text-to-Speech API"]
    assert talivo["dailyByService"]["Cloud Text-to-Speech API"][-1] == ["2026-12-04", 0.5]
    assert [a["slug"] for a in out["apps"]] == ["learnfromdata", "talivo", "mesozoica", "encyclopia", "cycletravels"]
    assert out["otherProjects"] == [{"project": "someone-else", "cost": 3.0}]
    assert out["otherDaily"][-1] == ["2026-12-04", 3.0]  # counted in the all-apps total, not dropped


def test_collect_google_not_connected_or_failing():
    out = gcp.collect_google("24h", table="", query=lambda *a: 1 / 0, now=NOW)
    assert not out["connected"] and out["apps"] == [] and out["errors"] == []
    assert gcp.collect_google("24h", table="drop table x", now=NOW)["errors"] == ["GOOGLE_BILLING_TABLE is not project.dataset.table"]

    def failing(*a):
        raise gcp.BillingError("Access Denied")

    assert gcp.collect_google("24h", table="talivo-367f8.b.t", query=failing, now=NOW)["errors"] == ["Access Denied"]


def test_google_endpoint_hides_project_ids(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "")
    data = {"range": "7d", "days": [], "connected": True, "currency": "EUR", "errors": ["Access Denied"],
            "apps": [{"slug": "talivo", "projects": ["talivo-367f8"], "cost": 1}],
            "otherProjects": [{"project": "x", "cost": 1}]}
    monkeypatch.setattr(main, "collect_google", lambda r, k=None: data)
    main._google_cache.clear()
    c = TestClient(main.app)
    public = c.get("/api/google?range=7d").json()
    assert public["apps"] == [{"slug": "talivo", "cost": 1}]
    assert public["otherProjects"] == [{"project": "Other Cloud projects", "cost": 1}]  # no ids
    assert public["errors"] == ["Google billing could not be read"]
    assert public["fx"]["eurPerUsd"] == 0.9
    assert c.get("/api/google?range=7d&kind=bogus").status_code == 400


def test_collect_google_splits_ai_models_from_hosting():
    rows = GCP_ROWS + [
        {"day": "2026-12-04", "project": "talivo-367f8", "service": "Vertex AI", "sku": "Gemini 2.5 Flash", "cost": "0.25", "currency": "EUR"},
        {"day": "2026-12-04", "project": "talivo-367f8", "service": "Cloud Run", "sku": "CPU", "cost": "0.75", "currency": "EUR"},
    ]
    table = "talivo-367f8.billing_export.gcp_billing_export_v1_X"
    ai = gcp.collect_google("7d", "ai", table=table, query=lambda *a: rows, now=NOW)
    hosting = gcp.collect_google("7d", "hosting", table=table, query=lambda *a: rows, now=NOW)

    def talivo(out):
        return next(a for a in out["apps"] if a["slug"] == "talivo")

    assert {r["service"] for r in talivo(ai)["breakdown"]} == {"Vertex AI", "Cloud Text-to-Speech API"}
    assert talivo(ai)["cost"] == 2.25
    assert [r["service"] for r in talivo(hosting)["breakdown"]] == ["Cloud Run"]
    assert hosting["otherProjects"] == [{"project": "someone-else", "cost": 3.0}] and ai["otherProjects"] == []


def test_eur_per_usd_reads_the_ecb_and_keeps_the_last_rate(monkeypatch):
    from app import fx

    monkeypatch.setattr(fx, "_state", {"at": 0.0, "eurPerUsd": fx.FALLBACK, "date": None, "source": "fallback"})
    xml = "<Cube time='2026-12-04'><Cube currency='USD' rate='1.25'/><Cube currency='JPY' rate='160'/></Cube>"
    assert fx.eur_per_usd(lambda: xml) == {"eurPerUsd": 0.8, "date": "2026-12-04", "source": "ECB"}
    assert fx.eur_per_usd(lambda: 1 / 0)["eurPerUsd"] == 0.8  # cached, not read again
    fx._state["at"] = 0.0
    assert fx.eur_per_usd(lambda: 1 / 0)["eurPerUsd"] == 0.8  # ECB down: the last rate


def test_feedback_is_public_post_with_cors(monkeypatch):
    import lfd_feedback

    sent = []
    monkeypatch.setattr(lfd_feedback.Mailer, "send", lambda self, subject, body, reply_to: sent.append(subject) or "fake")
    c = TestClient(main.app)
    assert c.options("/api/feedback").status_code == 204
    r = c.post("/api/feedback", json={"email": "ann@example.com", "message": "Hi", "source": "encyclopia"})
    assert r.json() == {"ok": True}
    assert r.headers["access-control-allow-origin"] == "*"
    assert sent == ["Encyclopia feedback"]
    assert c.post("/api/usage").status_code == 405


# ---- Cloudflare R2
from app import cloudflare  # noqa: E402


def fake_r2(seen):
    def post(query, variables):
        seen.append((query, variables))
        acc = {
            "total_ops": [{"sum": {"requests": 2_000_000}, "dimensions": {"actionType": "PutObject"}},
                          {"sum": {"requests": 50}, "dimensions": {"actionType": "GetObject"}}],
        }
        for i, name in enumerate(sorted(cloudflare.buckets())):
            ops, store = [], []
            if name == "talivo-media":
                ops = [{"sum": {"requests": 10}, "dimensions": {"actionType": "PutObject"}},
                       {"sum": {"requests": 40}, "dimensions": {"actionType": "GetObject"}},
                       {"sum": {"requests": 5}, "dimensions": {"actionType": "DeleteObject"}}]
                store = [{"max": {"objectCount": 20, "payloadSize": 13e9, "metadataSize": 1e6}}]
            acc[f"b{i}_ops"], acc[f"b{i}_store"] = ops, store
            if name == "talivo-media":
                acc[f"b{i}_hstore"] = [
                    {"max": {"objectCount": 1, "payloadSize": 1e9, "metadataSize": 0}, "dimensions": {"datetime": "2026-11-28T13:00:00Z"}},
                    {"max": {"objectCount": 2, "payloadSize": 2e9, "metadataSize": 0}, "dimensions": {"datetime": "2026-12-02T05:00:00Z"}},
                ]
                acc[f"b{i}_hops"] = [
                    {"sum": {"requests": 7}, "dimensions": {"actionType": "PutObject", "datetime": "2026-12-04T01:00:00Z"}},
                    {"sum": {"requests": 3}, "dimensions": {"actionType": "GetObject", "datetime": "2026-12-04T02:00:00Z"}},
                ]
        return {"viewer": {"accounts": [acc]}}
    return post


def test_collect_cloudflare_per_app_bucket_and_free_tier():
    seen = []
    out = cloudflare.collect_cloudflare("7d", account="acc", token="t", post=fake_r2(seen), now=NOW)
    assert len(seen) == 3 and seen[0][1]["account"] == "acc"
    assert 'bucketName: "talivo-media"' in seen[0][0] and 'bucketName: "talivo-media-staging"' in seen[0][0]
    assert seen[1][1]["start"] == NOW.strftime("%Y-%m-01T00:00:00Z")  # the month so far
    talivo = next(a for a in out["apps"] if a["slug"] == "talivo")
    assert talivo["storedGb"] == pytest.approx(13.001) and talivo["objects"] == 20
    assert "total_store" not in seen[0][0] and "dimensions { datetime }" in seen[0][0]
    assert (talivo["classA"], talivo["classB"]) == (10, 40)  # deletes are free
    assert [b["bucket"] for b in talivo["buckets"]] == ["talivo-media", "talivo-media-staging"]
    assert "learnfromdata" not in {a["slug"] for a in out["apps"]}  # no bucket
    assert out["other"]["classA"] == 2_000_000 - 10 and out["other"]["objects"] == 0
    # account: 13 GB (3 over the free 10), 2M Class A (1M over), 50 Class B (within)
    m = out["month"]
    assert m["cost"] > 4.5 and m["cost"] < m["listCost"]


def test_collect_cloudflare_not_connected_or_failing():
    out = cloudflare.collect_cloudflare("24h", account="", token="", post=lambda *a: 1 / 0, now=NOW)
    assert not out["connected"] and out["apps"] == [] and out["errors"] == []

    def failing(*a):
        raise cloudflare.CloudflareError("Authentication error")

    out = cloudflare.collect_cloudflare("24h", account="a", token="t", post=failing, now=NOW)
    assert out["errors"] == ["Authentication error"]


def test_cloudflare_endpoint_hides_errors(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "")
    monkeypatch.setattr(main, "collect_cloudflare", lambda r: {"range": r, "connected": True, "apps": [], "other": None,
                                                              "month": None, "errors": ["Authentication error"]})
    main._cloudflare_cache.clear()
    c = TestClient(main.app)
    assert c.get("/api/cloudflare?range=7d").json()["errors"] == ["Cloudflare could not be read"]
    assert c.get("/api/cloudflare?range=1y").status_code == 400


def test_collect_cloudflare_history_every_step():
    out = cloudflare.collect_cloudflare("7d", account="acc", token="t", post=fake_r2([]), now=NOW)
    assert out["step"] == 6 * 3600
    talivo = next(a for a in out["apps"] if a["slug"] == "talivo")
    stored = talivo["buckets"][0]["series"]["storedGb"]
    assert stored[0][1] is None  # before the first sample
    assert stored[-1][1] == pytest.approx(2)  # carried forward to now
    a = dict(talivo["series"]["classA"])
    assert sum(a.values()) == 7 and a[int(datetime(2026, 12, 4, 0, tzinfo=timezone.utc).timestamp())] == 7
    assert sum(dict(talivo["series"]["classB"]).values()) == 3
    assert talivo["series"]["storedGb"][-1][1] == pytest.approx(2)  # staging has no samples


def test_cloudflare_history_failing_keeps_the_figures():
    calls = []

    def post(q, v):
        calls.append(1)
        if "R2History" in q:
            raise cloudflare.CloudflareError("too many rows")
        return fake_r2([])(q, v)

    out = cloudflare.collect_cloudflare("24h", account="acc", token="t", post=post, now=NOW)
    assert out["errors"] == [] and out["apps"][0]["series"]["classA"] == []


def test_cloudflare_skips_empty_storage_samples():
    """Cloudflare sometimes records 0 objects / 0 bytes for a full bucket: the newest real sample stands."""
    real = {"max": {"objectCount": 939, "payloadSize": 126e6, "metadataSize": 0}, "dimensions": {"datetime": "2026-12-04T01:00:00Z"}}
    empty = {"max": {"objectCount": 0, "payloadSize": 0, "metadataSize": 0}, "dimensions": {"datetime": "2026-12-04T02:00:00Z"}}
    acc = {"b0_store": [empty, real]}  # newest first
    u = cloudflare._usage(acc, "b0")
    assert (u["objects"], u["storedGb"]) == (939, 0.126)
    assert cloudflare._usage({"b0_store": [empty]}, "b0")["objects"] == 0  # really empty: 0
    start = cloudflare._ts("2026-12-04T00:00:00Z")
    h = cloudflare._history({"b0_hstore": [real, empty]}, "b0", start, start + 3 * 3600, 3600)
    assert [p[1] for p in h["storedGb"]] == [None, 0.126, 0.126, 0.126]  # carried over the empty one


def test_fresh_map_answers_at_once_from_the_last_result(monkeypatch):
    calls = []

    def fetch(r):
        calls.append(r)
        return {"range": r, "n": len(calls), "errors": []}

    cache = main.FreshMap(fetch, ttl=0)
    assert cache.get("7d", "7d")["n"] == 1  # the first request waits for the first fetch
    # Stale (ttl 0): the last result comes at once, a refresh runs in the background.
    assert cache.get("7d", "7d")["n"] == 1
    for _ in range(50):
        if len(calls) >= 2:
            break
        main.time.sleep(0.01)
    assert len(calls) >= 2
    assert cache.get("24h", "24h")["range"] == "24h"  # each key on its own


def test_fresh_map_warm_fetches_once_for_the_first_visitor():
    calls = []
    gate = main.threading.Event()

    def fetch(r):
        gate.wait(1)
        calls.append(r)
        return {"range": r, "errors": []}

    cache = main.FreshMap(fetch)
    cache.warm("7d", "7d")
    gate.set()
    assert cache.get("7d", "7d")["range"] == "7d"
    assert calls == ["7d"]  # the visitor waited for the warm-up fetch instead of starting another
