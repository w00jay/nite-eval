#!/usr/bin/env bash
# Entry point for the scheduled nightly run.
#
# Meant to be started by a systemd user timer (the unit lives in the ops repo:
# r730xd/setup-nite-eval-nightly.sh), but runs the same by hand:
#
#   ./scripts/nightly_scheduled.sh
#
# On top of run_nightly.sh it:
#   - refuses to run from a branch other than NITE_BRANCH (default main) or
#     with modified tracked files, so a half-finished edit is never what the
#     nightly measures;
#   - fast-forwards to origin (set NITE_PULL=0 to skip);
#   - writes everything to results/nightly-<timestamp>.log as well as stdout
#     (the journal, under systemd), keeping the newest NITE_KEEP_LOGS (30);
#   - pings the heartbeat's failure URL when any of the above stops the run.
#     run_nightly.sh pings for the run itself.
#
# Everything else (NITE_MODELS, NITE_DIMENSION, NITE_HEARTBEAT_URL, ...) is
# read from .env exactly as run_nightly.sh reads it.

set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR" || exit 1

if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$PROJECT_DIR/.env"
    set +a
fi
# shellcheck source=lib/heartbeat.sh
. "$PROJECT_DIR/scripts/lib/heartbeat.sh"

mkdir -p results
LOG="results/nightly-$(date +%Y%m%d-%H%M%S).log"
# tee ignores SIGTERM: systemd stops the unit by signalling every process in
# it, and a tee that died first would take the runner's last lines and its
# failure ping down with it (SIGPIPE). It exits on EOF when the runner does.
exec > >(trap '' TERM; exec tee -a "$LOG") 2>&1

refuse() {
    echo "ERROR: $*"
    echo "Nightly run not started."
    heartbeat_ping fail "nightly not started: $*"
    exit 1
}

echo "=== nite-eval scheduled nightly ==="
echo "Time: $(date '+%Y-%m-%d %H:%M %Z')"
echo "Log: $PROJECT_DIR/$LOG"

# Keep the newest logs only.
keep="${NITE_KEEP_LOGS:-30}"
# shellcheck disable=SC2012
ls -1t results/nightly-*.log 2>/dev/null | tail -n +"$((keep + 1))" | while read -r old; do
    rm -f -- "$old"
done

want_branch="${NITE_BRANCH:-main}"
branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null)" || refuse "$PROJECT_DIR is not a git checkout"
[ "$branch" = "$want_branch" ] || refuse "checkout is on branch '$branch', expected '$want_branch'"

if ! git diff --quiet || ! git diff --cached --quiet; then
    git status --short --untracked-files=no
    refuse "tracked files have uncommitted changes"
fi

if [ "${NITE_PULL:-1}" = "1" ]; then
    git pull --ff-only --quiet || refuse "git pull --ff-only failed (diverged from origin, or no network)"
fi
echo "Harness: $(git rev-parse --short HEAD) on $branch"

exec "$PROJECT_DIR/scripts/run_nightly.sh"
