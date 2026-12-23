# shellcheck shell=bash
# Card locks, shared with the day jobs (cut-over 1, commit E).
#
# By day the 3060 re-scores stored runs and the 3090 probes models; each of
# those drivers holds ~/.local/state/nite-eval/locks/GPU-<first 8>.lock with
# flock while it uses the card. The nightly takes the same files before it
# starts anything, so it can no longer land on a card a day job holds. It waits
# up to NITE_LOCK_WAIT seconds (2 h) and then fails with "card lock held",
# loudly, rather than sharing the card or waiting forever.
#
# The lock is on the open file, held on fds 8 and 9 as the drivers hold theirs
# on 9. Those are not close-on-exec (bash's `exec {var}>` would be), so every
# process the nightly starts inherits them, llama-swap and the judge included,
# and the lock is released only once the last of them has exited: after the
# EXIT trap's cleanup has stopped them, or never, if one survives it.
#
# Source it, then: take_card_locks "target=$UUID" "judge=$UUID"

NITE_LOCK_DIR="${NITE_LOCK_DIR:-$HOME/.local/state/nite-eval/locks}"
NITE_LOCK_WAIT="${NITE_LOCK_WAIT:-7200}"

# GPU-144ccc5f-... -> <dir>/GPU-144ccc5f.lock, the drivers' naming.
card_lock_path() {
    printf '%s/%s.lock' "$NITE_LOCK_DIR" "${1:0:12}"
}

# Each argument is ROLE=UUID, at most two cards. A card named twice is locked
# once: a second flock on the same file from this shell would wait on itself.
take_card_locks() {
    mkdir -p "$NITE_LOCK_DIR" || {
        echo "ERROR: cannot create the card lock directory $NITE_LOCK_DIR"
        exit 1
    }
    local pair role uuid path fd taken=" " next=8
    for pair in "$@"; do
        role="${pair%%=*}"
        uuid=""
        [ "$pair" = "${pair#*=}" ] || uuid="${pair#*=}"
        case "$uuid" in
            GPU-????????*) ;;
            *)
                echo "ERROR: no GPU UUID for the $role card (got '${uuid}'), so it cannot be locked"
                exit 1
                ;;
        esac
        path="$(card_lock_path "$uuid")"
        case "$taken" in *" $path "*) continue ;; esac
        taken="$taken$path "
        if [ "$next" -gt 9 ]; then
            echo "ERROR: card locks cover two cards; $role would be a third"
            exit 1
        fi
        fd="$next"
        next=$((next + 1))
        eval "exec ${fd}>\"\$path\""
        echo "Taking card lock ${uuid:0:12} ($role), waiting up to ${NITE_LOCK_WAIT}s..."
        if ! flock -w "$NITE_LOCK_WAIT" "$fd"; then
            echo "ERROR: card lock held: ${uuid:0:12} ($role) is in use by another job ($path); not free after ${NITE_LOCK_WAIT}s"
            exit 1
        fi
        echo "Card lock held: ${uuid:0:12} ($role)"
    done
}
