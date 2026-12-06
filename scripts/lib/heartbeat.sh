# shellcheck shell=bash
# Heartbeat pings for unattended runs. Sourced by run_nightly.sh and
# nightly_scheduled.sh; does nothing unless NITE_HEARTBEAT_URL is set.
#
# Works with Healthchecks.io and Better Stack heartbeats, which both take:
#   <url>        success
#   <url>/fail   failure
# Healthchecks.io also takes <url>/start, which lets it time the run and alert
# on a run that starts but never finishes. Better Stack has no start ping, so
# it is opt-in: set NITE_HEARTBEAT_START=1 for Healthchecks.io.
#
# A ping that fails is reported and ignored. The eval must never fail because
# a monitoring endpoint was unreachable.

heartbeat_ping() {
    # $1: "start", "success" or "fail"; $2: optional text sent as the body
    [ -n "${NITE_HEARTBEAT_URL:-}" ] || return 0
    local base="${NITE_HEARTBEAT_URL%/}"
    local url
    case "$1" in
        start)
            [ "${NITE_HEARTBEAT_START:-0}" = "1" ] || return 0
            url="$base/start"
            ;;
        success) url="$base" ;;
        fail) url="$base/fail" ;;
        *) return 0 ;;
    esac
    if ! curl -fsS -m 10 --retry 3 -o /dev/null --data-raw "${2:-}" "$url"; then
        echo "WARNING: heartbeat ping ($1) failed" >&2
    fi
    return 0
}

heartbeat_finish() {
    # $1: exit code; $2: optional body
    if [ "$1" -eq 0 ]; then
        heartbeat_ping success "${2:-}"
    else
        heartbeat_ping fail "${2:-exit $1}"
    fi
}
