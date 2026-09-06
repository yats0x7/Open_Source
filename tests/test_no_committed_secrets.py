"""Guard: no real credential may ever be committed.

`deploy/.env.example` is a template that lives in git, and it sits one letter
away from `.env`, which does not. Filling in the template instead of the real
file is an easy mistake that publishes your keys, so this test fails the build
rather than letting it through review.

It has already caught one live leak.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SECRET_KEY = re.compile(
    r"^(POLYAGENT_[A-Z0-9_]*"
    r"(?:KEY|TOKEN|SECRET|PASSPHRASE|BEARER|PRIVATE_KEY))\s*=\s*(.+)$"
)

#: Placeholders that are obviously not credentials.
ALLOWED = {"", "your-key-here", "changeme", "xxx"}


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    )
    return out.stdout.splitlines()


def test_env_example_ships_with_empty_values():
    populated = []
    for line in (REPO / "deploy/.env.example").read_text().splitlines():
        match = SECRET_KEY.match(line.strip())
        if match and match.group(2).strip() not in ALLOWED:
            populated.append(match.group(1))
    assert not populated, (
        f"{populated} have values in .env.example. That file is committed to git. "
        f"Real credentials belong in deploy/.env, which is gitignored."
    )


def test_no_dotenv_file_is_tracked():
    """Only the .example template may be tracked."""
    tracked = [
        f for f in tracked_files()
        if Path(f).name == ".env" or f.endswith("/.env")
    ]
    assert tracked == [], f"{tracked} are tracked and will publish their contents"


def test_gitignore_covers_env_files_at_every_depth():
    for candidate in (".env", "deploy/.env", "some/nested/.env"):
        result = subprocess.run(
            ["git", "check-ignore", candidate], cwd=REPO, capture_output=True, text=True
        )
        assert result.returncode == 0, f"{candidate} is not gitignored"


def test_no_tracked_file_contains_an_obvious_private_key():
    # Assembled at runtime so this file does not contain the very markers it
    # searches for -- otherwise the guard flags itself and has to be excluded,
    # and an excluded file is exactly where a secret would hide.
    markers = [
        "-----BEGIN " + kind + " PRIVATE KEY-----"
        for kind in ("RSA", "OPENSSH", "EC", "DSA", "PGP")
    ]
    for path in tracked_files():
        full = REPO / path
        if not full.is_file() or full.suffix in {".png", ".jpg", ".db", ".bundle"}:
            continue
        try:
            content = full.read_text(errors="ignore")
        except OSError:
            continue
        for marker in markers:
            assert marker not in content, f"{path} contains a private key"
