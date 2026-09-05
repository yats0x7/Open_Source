#!/usr/bin/env bash
# Pull the newest image and restart the agent. Run from the deploy directory
# on the VM. Safe to re-run; it is the whole update procedure.
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -f .env ]]; then
    echo "error: .env not found. cp .env.example .env and fill it in." >&2
    exit 1
fi

# SQLite lives in ./var and is the agent's memory: positions, cost history and
# the death flag. Back it up before every deploy, keep the last 14.
mkdir -p var backups
if [[ -f var/polyagent.db ]]; then
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    sqlite3 var/polyagent.db ".backup 'backups/polyagent-${stamp}.db'"
    ls -1t backups/polyagent-*.db | tail -n +15 | xargs -r rm --
    echo "backed up to backups/polyagent-${stamp}.db"
fi

docker compose pull
docker compose up -d
docker compose ps

echo
echo "Following logs. Ctrl-C detaches; the agent keeps running."
docker compose logs -f --tail 50
