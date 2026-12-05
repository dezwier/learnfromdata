"""Backend side of shared/premium/SPEC.md: store purchases and who has premium.

The app keeps its subscription model (table `subscription`), its product ids and
store keys (StoreConfig), and what premium unlocks.
"""

from lfd_premium.config import StoreConfig
from lfd_premium.subscriptions import (
    ACTIVE_STATUSES,
    ETERNAL_EXPIRY,
    Subscriptions,
    VerificationError,
    verify,
)

__all__ = ["ACTIVE_STATUSES", "ETERNAL_EXPIRY", "StoreConfig", "Subscriptions", "VerificationError", "verify"]
