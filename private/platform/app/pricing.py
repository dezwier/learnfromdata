"""Railway's usage prices, to turn measured usage into dollars per app and service.

These are estimates: Railway's invoice (and `currentUsage` from its API, shown next to them) is
the exact figure. Rates as published on docs.railway.com/pricing, checked 2026-12-04.
"""
MINUTES_PER_MONTH = 30 * 24 * 60  # Railway's "per month" rates are per 30 days

# $ per unit of what Railway's `usage` API reports for each measurement.
PRICES = {
    "CPU_USAGE": 20 / MINUTES_PER_MONTH,  # per vCPU-minute ($20 per vCPU-month)
    "MEMORY_USAGE_GB": 10 / MINUTES_PER_MONTH,  # per GB-minute ($10 per GB-month)
    "DISK_USAGE_GB": 0.15 / MINUTES_PER_MONTH,  # per GB-minute of volume ($0.15 per GB-month)
    "NETWORK_TX_GB": 0.05,  # per GB of egress
}
USAGE_MEASUREMENTS = list(PRICES)


def cost(measurement: str, value: float) -> float:
    return PRICES.get(measurement, 0.0) * max(value, 0.0)
