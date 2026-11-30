"""Rule tests for the mock tools. No network, no LLM:  python -m tests.test_tools

These pin down the behaviour the demo depends on. If someone changes a refund
window in tools.py, one of these should fail.
"""
import asyncio

from app import tools
from app.tools import ToolContext, execute_tool


async def call(state, msg, name, **args):
    import json
    result, _ = await execute_tool(name, json.dumps(args), ToolContext(state=state, user_message=msg))
    return result


async def login(email, pin):
    s = {"turn": 1}
    r = await call(s, f"{email} {pin}", "verify_identity", email=email, pin=pin)
    assert r["ok"], r
    return s


async def test_identity():
    s = {"turn": 1}
    bad = await call(s, "x", "verify_identity", email="priya@acme.test", pin="9999")
    assert not bad["ok"] and bad["attempts_left"] == 2
    ghost = await call(s, "x", "verify_identity", email="nobody@x.test", pin="1111")
    assert ghost["error"] == bad["error"], "unknown email must look the same as a wrong PIN"
    await call(s, "x", "verify_identity", email="priya@acme.test", pin="0000")
    locked = await call(s, "x", "verify_identity", email="priya@acme.test", pin="1111")
    assert locked["error"] == "locked", "correct PIN must not work once locked"


async def test_reverifying_is_a_noop():
    s = await login("priya@acme.test", "1111")
    again = await call(s, "x", "verify_identity", email="priya@acme.test", pin="0000")
    assert again["ok"] and again["already_verified"], "already verified: no new check, no lockout risk"
    assert s["failed_attempts"] == 0
    other = await call(s, "x", "verify_identity", email="lee@brightco.test", pin="0000")
    assert other["ok"] is False, "switching to another account must still need that account's PIN"


async def test_requires_verification():
    s = {"turn": 1}
    for name, args in [("get_subscription_and_contract", {}), ("propose_action", {"action": "request_refund"}),
                       ("execute_action", {"action": "request_refund"})]:
        r = await call(s, "hi", name, **args)
        assert r["error"] == "not_verified", name


async def test_refund_windows():
    priya = await login("priya@acme.test", "1111")   # annual, day 10 -> inside 14
    assert (await call(priya, "refund", "propose_action", action="request_refund"))["eligible"]
    lee = await login("lee@brightco.test", "4444")   # monthly, day 20 -> outside 7
    r = await call(lee, "refund", "propose_action", action="request_refund")
    assert r["eligible"] is False and "closed" in r["reason"]
    sam = await login("sam@startly.test", "2222")
    assert (await call(sam, "refund", "propose_action", action="request_refund"))["eligible"] is False


async def test_enterprise_notice_deadline_passed():
    dana = await login("dana@globex.test", "3333")
    sub = await call(dana, "x", "get_subscription_and_contract")
    assert sub["contract"]["notice_deadline_passed"] is True
    r = await call(dana, "cancel", "propose_action", action="cancel_subscription")
    assert r["eligible"] is False and "notice deadline" in r["reason"]


async def test_cannot_propose_and_execute_in_one_turn():
    priya = await login("priya@acme.test", "1111")
    await call(priya, "refund me", "propose_action", action="request_refund")
    r = await call(priya, "refund me 1111", "execute_action", action="request_refund", pin="1111")
    assert r["error"] == "needs_customer_confirmation"


async def test_pin_must_be_typed_by_the_customer():
    priya = await login("priya@acme.test", "1111")
    await call(priya, "refund me", "propose_action", action="request_refund")
    priya["turn"] += 1
    # The model supplies the right PIN, but the customer never typed it this turn.
    r = await call(priya, "yes please do it", "execute_action", action="request_refund", pin="1111")
    assert r["error"] == "pin_required"
    r = await call(priya, "my pin is 1111", "execute_action", action="request_refund", pin="1111")
    assert r["ok"] and r["reference"].startswith("ACT-") and r["amount_usd"] == 1490
    again = await call(priya, "x", "propose_action", action="request_refund")
    assert again["eligible"] is False, "same change twice in one session must be refused"


async def test_upgrade_needs_yes_not_pin():
    sam = await login("sam@startly.test", "2222")
    await call(sam, "upgrade me", "propose_action", action="upgrade_plan")
    sam["turn"] += 1
    assert (await call(sam, "hmm maybe", "execute_action", action="upgrade_plan"))["error"] == "confirmation_required"
    assert (await call(sam, "yes, go ahead", "execute_action", action="upgrade_plan"))["ok"]
    sub = await call(sam, "x", "get_subscription_and_contract")
    assert sub["tier"] == "pro", "tier should reflect the upgrade within the session"


async def test_failure_injection_never_crashes():
    s = await login("priya@acme.test", "1111")
    tools.set_failure(s, "get_subscription_and_contract", "error")
    r = await call(s, "x", "get_subscription_and_contract")
    assert r["ok"] is False and r["error"] == "upstream_error"
    tools.set_failure(s, "get_subscription_and_contract", "timeout")
    from app.config import settings
    settings.tool_timeout_s = 0.2
    r = await call(s, "x", "get_subscription_and_contract")
    assert r["error"] == "timeout"
    tools.clear_failures(s)
    assert (await call(s, "x", "no_such_tool"))["error"] == "unknown_tool"


async def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        await t()
        print("ok  ", t.__name__)
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    asyncio.run(main())
