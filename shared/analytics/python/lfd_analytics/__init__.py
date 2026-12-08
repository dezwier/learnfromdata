"""Product analytics in the app's own database (see learnfromdata shared/analytics/SPEC.md)."""
from .analytics import APP_OPEN, Analytics, AnalyticsError, analytics_tables, who_of
from .router import events_router

__all__ = ["APP_OPEN", "Analytics", "AnalyticsError", "analytics_tables", "events_router", "who_of"]
