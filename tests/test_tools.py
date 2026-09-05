"""Guards on the agent's own browser and terminal.

Both take instructions that ultimately derive from model output, and model
output can be shaped by whatever the agent last read on the internet. These
tests are the sandbox.
"""

from __future__ import annotations

import asyncio

import pytest

from polyagent.tools.browser import DEFAULT_ALLOWED_DOMAINS, is_allowed
from polyagent.tools.shell import Shell


# --- browser allowlist ----------------------------------------------------


def test_allowlisted_domain_and_subdomain_pass():
    assert is_allowed("https://polymarket.com/event/x", DEFAULT_ALLOWED_DOMAINS)
    assert is_allowed("https://gamma-api.polymarket.com/markets", DEFAULT_ALLOWED_DOMAINS)


def test_unlisted_domain_is_refused():
    assert not is_allowed("https://evil.example/x", DEFAULT_ALLOWED_DOMAINS)


def test_suffix_confusion_does_not_pass():
    """`notpolymarket.com` must not satisfy an allowlist entry of `polymarket.com`."""
    assert not is_allowed("https://notpolymarket.com/x", DEFAULT_ALLOWED_DOMAINS)
    assert not is_allowed("https://polymarket.com.evil.example/x", DEFAULT_ALLOWED_DOMAINS)


def test_non_http_schemes_are_refused():
    for url in ("file:///etc/passwd", "ftp://polymarket.com/x", "javascript:alert(1)"):
        assert not is_allowed(url, DEFAULT_ALLOWED_DOMAINS), url


def test_metadata_and_loopback_hosts_are_not_allowlisted():
    for url in ("http://169.254.169.254/latest/meta-data/", "http://localhost:8080/"):
        assert not is_allowed(url, DEFAULT_ALLOWED_DOMAINS), url


# --- shell sandbox --------------------------------------------------------


@pytest.fixture
def shell(tmp_path):
    (tmp_path / "notes.txt").write_text("alpha\nbeta\ngamma\n")
    return Shell(workdir=tmp_path, timeout=10.0)


def run(coro):
    return asyncio.run(coro)


def test_allowlisted_command_runs(shell):
    result = run(shell.run("cat notes.txt"))
    assert result.exit_code == 0
    assert "beta" in result.stdout


def test_unlisted_command_is_refused(shell):
    with pytest.raises(PermissionError, match="not allowlisted"):
        run(shell.run("curl https://example.com"))


def test_shell_metacharacters_are_not_interpreted(shell):
    """No shell=True, so `;` and `|` are literal arguments, not operators."""
    result = run(shell.run("echo hello ; whoami | grep root && echo pwned"))
    assert result.exit_code == 0
    # Everything after `echo` arrived as literal text; nothing else executed.
    assert ";" in result.stdout and "|" in result.stdout
    assert "whoami" in result.stdout and "pwned" in result.stdout


def test_destructive_chain_is_refused_by_the_path_guard(shell):
    """Defence in depth: even as literal argv, `/` is outside the workdir."""
    with pytest.raises(PermissionError, match="escapes workdir"):
        run(shell.run("echo hello ; rm -rf /"))


def test_absolute_path_outside_workdir_is_refused(shell):
    with pytest.raises(PermissionError, match="escapes workdir"):
        run(shell.run("cat /etc/passwd"))


def test_traversal_out_of_workdir_is_refused(shell):
    with pytest.raises(PermissionError, match="escapes workdir"):
        run(shell.run("cat ../../../../etc/passwd"))


def test_grep_pattern_is_not_mistaken_for_a_path(shell):
    result = run(shell.run("grep beta notes.txt"))
    assert result.exit_code == 0
    assert "beta" in result.stdout


def test_timeout_kills_a_runaway_command(tmp_path):
    shell = Shell(workdir=tmp_path, allowed=("python3",), timeout=0.5)
    result = run(shell.run("python3 -c 'import time; time.sleep(30)'"))
    assert result.timed_out
    assert result.exit_code != 0


def test_output_is_capped(tmp_path):
    shell = Shell(workdir=tmp_path, allowed=("python3",), timeout=20.0)
    result = run(shell.run("python3 -c 'print(\"x\" * 100000)'"))
    assert result.truncated
    assert len(result.stdout) <= 20_000


def test_empty_command_is_rejected(shell):
    with pytest.raises(ValueError):
        run(shell.run("   "))
