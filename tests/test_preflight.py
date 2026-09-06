"""Preflight reporting.

The value of preflight is entirely in not lying: a failure must be reported as
a failure, with the real cause, and the exit code must distinguish "cannot run
at all" from "will run degraded and never mention it again".
"""

from __future__ import annotations

import asyncio

from polyagent.clients.polymarket import EdgeChallengeError
from polyagent.preflight import FAIL, OK, SKIP, Check, _guard, exit_code, render


def run(coro):
    return asyncio.run(coro)


async def ok_probe():
    return "all good", ["a note"]


async def boom_probe():
    raise RuntimeError("key rejected")


async def challenge_probe():
    raise EdgeChallengeError("Just a moment... cf-chl")


# --- guard ----------------------------------------------------------------


def test_guard_reports_success_with_notes():
    check = run(_guard("thing", True, ok_probe()))
    assert check.status == OK
    assert check.notes == ["a note"]


def test_guard_turns_an_exception_into_a_finding():
    check = run(_guard("thing", True, boom_probe()))
    assert check.status == FAIL
    assert "RuntimeError" in check.detail and "key rejected" in check.detail


def test_edge_challenge_is_explained_as_an_ip_problem_not_a_key_problem():
    check = run(_guard("clob", True, challenge_probe()))
    assert check.status == FAIL
    assert "Cloudflare" in check.detail
    assert any("not a bad key" in note for note in check.notes)


# --- exit codes -----------------------------------------------------------


def test_all_passing_exits_zero():
    checks = [Check("a", OK, "", True), Check("b", SKIP, "")]
    assert exit_code(checks) == 0


def test_optional_failure_exits_one():
    checks = [Check("a", OK, "", True), Check("b", FAIL, "", False)]
    assert exit_code(checks) == 1


def test_required_failure_exits_two():
    checks = [Check("a", FAIL, "", True), Check("b", FAIL, "", False)]
    assert exit_code(checks) == 2


def test_required_failure_outranks_optional_failure():
    assert exit_code([Check("a", FAIL, "", True)]) == 2


# --- rendering ------------------------------------------------------------


def test_render_calls_out_a_blocking_failure():
    text = render([Check("polymarket gamma", FAIL, "403", True)])
    assert "BLOCKED" in text and "polymarket gamma" in text


def test_render_warns_that_degraded_mode_is_silent():
    text = render([Check("a", OK, "", True), Check("fred", FAIL, "bad key", False)])
    assert "DEGRADED" in text
    assert "not tell you again" in text


def test_render_lists_unconfigured_services_separately():
    text = render([Check("a", OK, "", True), Check("telegram", SKIP, "no token")])
    assert "All configured services responded." in text
    assert "Not configured: telegram" in text


def test_render_includes_notes_under_their_check():
    text = render([Check("alpha vantage", OK, "read ok", False, ["24 of 25 left today."])])
    assert "24 of 25 left today." in text


def test_render_surfaces_live_mode_prominently():
    text = render([Check("config", OK, "mode=live", True, ["LIVE MODE: real funds will move"])])
    assert "LIVE MODE" in text
