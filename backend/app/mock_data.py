"""Fake customer database for the demo.

Dates are computed relative to today so the scenarios stay true whenever someone
opens the demo: "10 days into an annual plan" is always 10 days.
"""
from datetime import date, timedelta


def today() -> date:
    return date.today()


def _ago(days: int) -> date:
    return today() - timedelta(days=days)


# One account per policy edge case. The scenario names are what you demo in the Loom.
CUSTOMERS: dict[str, dict] = {
    # Inside the 14-day annual refund window -> refund is allowed.
    "priya@acme.test": {
        "name": "Priya Nair", "pin": "1111", "tier": "pro", "billing_cycle": "annual",
        "purchased_on": _ago(10), "renewal_on": _ago(10) + timedelta(days=365),
        "active_projects": 2, "escrow_held_usd": 5200,
    },
    # Monthly plan, day 20 -> 7-day window closed, refund is denied.
    "lee@brightco.test": {
        "name": "Lee Brooks", "pin": "4444", "tier": "pro", "billing_cycle": "monthly",
        "purchased_on": _ago(20), "renewal_on": _ago(20) + timedelta(days=30),
        "active_projects": 1, "escrow_held_usd": 900,
    },
    # Free tier -> nothing to cancel or refund, but can upgrade.
    "sam@startly.test": {
        "name": "Sam Ortega", "pin": "2222", "tier": "starter", "billing_cycle": None,
        "purchased_on": _ago(90), "renewal_on": None,
        "active_projects": 1, "escrow_held_usd": 2400,
    },
    # Renews in 45 days, but the 60-day notice deadline passed 15 days ago.
    "dana@globex.test": {
        "name": "Dana Whitfield", "pin": "3333", "tier": "enterprise", "billing_cycle": "annual",
        "purchased_on": _ago(320), "renewal_on": _ago(320) + timedelta(days=365),
        "active_projects": 9, "escrow_held_usd": 48000,
        "contract": {"term_months": 12, "notice_days": 60, "auto_renews": True},
    },
}
