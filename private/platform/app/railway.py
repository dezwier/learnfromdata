"""A small read-only client for Railway's public GraphQL API (only queries, never mutations)."""
import json
import urllib.request
from datetime import datetime

ENDPOINT = "https://backboard.railway.com/graphql/v2"


class RailwayError(Exception):
    pass


class Railway:
    def __init__(self, token: str, timeout: float = 30):
        self.token = token
        self.timeout = timeout

    def query(self, query: str, variables: dict | None = None) -> dict:
        if not self.token:
            raise RailwayError("RAILWAY_API_TOKEN is not set")
        if query.lstrip().startswith("mutation"):
            raise RailwayError("read-only client")
        body = json.dumps({"query": query, "variables": variables or {}}).encode()
        req = urllib.request.Request(ENDPOINT, data=body, method="POST", headers={
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "User-Agent": "learnfromdata-platform",
        })
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                payload = json.loads(res.read())
        except urllib.error.HTTPError as e:
            raise RailwayError(f"Railway API: HTTP {e.code}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise RailwayError(f"Railway API unreachable: {e}") from e
        if payload.get("errors"):
            raise RailwayError("; ".join(str(err.get("message")) for err in payload["errors"]))
        return payload["data"]

    def projects(self, ids: list[str]) -> list[dict]:
        """Projects with their services and environments."""
        data = self.query("""
            query($ids: [String!]!) { projectsByIds(ids: $ids) {
              id name workspaceId
              services { edges { node { id name } } }
              environments { edges { node { id name } } }
            } }""", {"ids": ids})
        return data["projectsByIds"]

    def metrics(self, project_id: str, measurements: list[str], start: datetime, end: datetime,
                sample_seconds: int) -> list[dict]:
        """Time series per service (and environment) for the project."""
        data = self.query("""
            query($p: String!, $m: [MetricMeasurement!]!, $s: DateTime!, $e: DateTime!, $r: Int!) {
              metrics(projectId: $p, measurements: $m, startDate: $s, endDate: $e,
                      sampleRateSeconds: $r, averagingWindowSeconds: $r,
                      groupBy: [SERVICE_ID, ENVIRONMENT_ID]) {
                measurement tags { serviceId environmentId } values { ts value }
              } }""", {"p": project_id, "m": measurements, "s": start.isoformat(), "e": end.isoformat(),
                       "r": sample_seconds})
        return data["metrics"]

    def usage(self, project_id: str, measurements: list[str], start: datetime, end: datetime) -> list[dict]:
        """Totals per service and environment over a period (vCPU-minutes, GB-minutes, GB)."""
        data = self.query("""
            query($p: String!, $m: [MetricMeasurement!]!, $s: DateTime!, $e: DateTime!) {
              usage(projectId: $p, measurements: $m, startDate: $s, endDate: $e, groupBy: [SERVICE_ID, ENVIRONMENT_ID]) {
                measurement value tags { serviceId environmentId }
              } }""", {"p": project_id, "m": measurements, "s": start.isoformat(), "e": end.isoformat()})
        return data["usage"]

    def estimated_usage(self, project_id: str, measurements: list[str]) -> list[dict]:
        """Railway's estimate for the whole billing period, per project."""
        data = self.query("""
            query($p: String!, $m: [MetricMeasurement!]!) {
              estimatedUsage(projectId: $p, measurements: $m) { measurement estimatedValue }
            }""", {"p": project_id, "m": measurements})
        return data["estimatedUsage"]

    def billing(self, workspace_id: str) -> dict:
        """The billing period and what it has cost so far (Railway's own figure)."""
        data = self.query("""
            query($w: String!) { workspace(workspaceId: $w) {
              name plan customer { currentUsage billingPeriod { start end } }
            } }""", {"w": workspace_id})
        return data["workspace"]

    def instances(self, ids: list[str]) -> list[dict]:
        """Every service in every environment of the projects: what it runs (its active deployment),
        what it is doing now (its latest deployment), where it answers (domains), its folder in the repo."""
        data = self.query("""
            query($ids: [String!]!) { projectsByIds(ids: $ids) {
              id name
              environments { edges { node { id name isEphemeral
                serviceInstances { edges { node {
                  serviceId serviceName rootDirectory watchPatterns healthcheckPath cronSchedule
                  source { repo image }
                  domains { serviceDomains { domain } customDomains { domain } }
                  latestDeployment { status createdAt meta }
                  activeDeployments { status createdAt meta }
                } } }
              } } }
            } }""", {"ids": ids})
        return data["projectsByIds"]
