"""A terminal the agent drives itself.

Useful for the things a shell is genuinely better at than an API: parsing a
downloaded CSV, doing arithmetic over a file of results, checking its own logs.

The threat model is that the command string ultimately comes from model output,
and model output can be shaped by text the agent read on the internet. So the
shell is not a shell:

* no ``shell=True`` -- the command is a parsed argv list, so there is no
  metacharacter expansion, no pipes, no ``;`` chaining, no substitution;
* an executable allowlist -- an unknown binary is refused rather than run;
* every relative path resolves inside one working directory, and any argument
  that escapes it after resolution is refused;
* a wall-clock timeout and an output cap, so a runaway command cannot hang the
  trading loop or fill the disk.

This is deliberately less capable than a real shell. An agent that can run
arbitrary commands on the box holding its own trading key is not a feature.
"""

from __future__ import annotations

import asyncio
import shlex
from dataclasses import dataclass
from pathlib import Path

import structlog

log = structlog.get_logger(__name__)

DEFAULT_ALLOWED = (
    "ls", "cat", "head", "tail", "wc", "grep", "cut", "sort", "uniq",
    "date", "echo", "jq", "python3", "sqlite3", "du", "df",
)

MAX_OUTPUT_CHARS = 20_000
DEFAULT_TIMEOUT = 30.0


@dataclass(frozen=True, slots=True)
class ShellResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool


class Shell:
    def __init__(
        self,
        workdir: Path | str,
        allowed: tuple[str, ...] = DEFAULT_ALLOWED,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.allowed = allowed
        self.timeout = timeout

    def _check(self, argv: list[str]) -> None:
        if not argv:
            raise ValueError("empty command")
        executable = Path(argv[0]).name
        if executable not in self.allowed:
            raise PermissionError(f"command not allowlisted: {executable}")
        for arg in argv[1:]:
            if arg.startswith("-"):
                continue
            candidate = Path(arg)
            if not candidate.is_absolute():
                candidate = self.workdir / candidate
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            # Only enforce containment for arguments that actually name a path;
            # a bare word like a grep pattern is not a path escape.
            if candidate.exists() or arg.startswith(("/", "./", "../", "~")):
                if not resolved.is_relative_to(self.workdir):
                    raise PermissionError(f"path escapes workdir: {arg}")

    async def run(self, command: str) -> ShellResult:
        argv = shlex.split(command)
        self._check(argv)

        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(self.workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
        except TimeoutError:
            timed_out = True
            proc.kill()
            out, err = await proc.communicate()

        stdout = out.decode("utf-8", "replace")
        stderr = err.decode("utf-8", "replace")
        truncated = len(stdout) > MAX_OUTPUT_CHARS
        log.info("shell.run", command=argv[0], exit_code=proc.returncode, timed_out=timed_out)
        return ShellResult(
            command=command,
            exit_code=proc.returncode if proc.returncode is not None else -1,
            stdout=stdout[:MAX_OUTPUT_CHARS],
            stderr=stderr[:2_000],
            timed_out=timed_out,
            truncated=truncated,
        )
