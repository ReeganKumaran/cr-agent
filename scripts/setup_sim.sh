#!/usr/bin/env bash
# Fetch the third-party simulator (not part of this repo) into vendor/sim and install it.
#   bash scripts/setup_sim.sh <simulator-git-url> [git-ref]
set -euo pipefail
URL="${1:?usage: setup_sim.sh <simulator-git-url> [git-ref]}"
REF="${2:-}"
cd "$(dirname "$0")/.."
if [ ! -d vendor/sim/.git ]; then git clone "$URL" vendor/sim; fi
if [ -n "$REF" ]; then git -C vendor/sim checkout "$REF"; fi
(cd vendor/sim && npm ci)
echo "simulator ready in vendor/sim (expects src/game/{battle,sim,bot,cards,arena}.ts)"
