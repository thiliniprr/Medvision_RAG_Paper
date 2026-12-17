#!/bin/bash
# ════════════════════════════════════════════════════════════════════
#  Confirm the cluster copy matches the local copy, before a run
# ════════════════════════════════════════════════════════════════════
#
#  Three jobs in V1 failed on code that had already been fixed locally
#  but never reached the cluster: a path fix, a hardcoded token, and a
#  renamed checkpoint directory. Each cost a queue wait to discover.
#
#  Usage
#    bash verify_sync.sh                      # print this copy's manifest
#    bash verify_sync.sh > local.md5          # ... on the machine with the edits
#    bash verify_sync.sh --compare local.md5  # ... on the cluster
#    bash verify_sync.sh --check              # static checks only
#
#  The manifest covers every tracked source file, so a stale copy of any
#  one of them shows up as a differing line rather than as a runtime
#  error three hours into a job.
# ════════════════════════════════════════════════════════════════════

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

PYTHON="${PYTHON:-python3}"

manifest() {
    # Sorted, path-relative, so two machines produce comparable output.
    # paper_assets/ is pruned because it is generated from runs/ and so
    # differs between machines by design; paper/ itself is source and is
    # covered, .tex and Makefile included.
    find . \
        -path ./runs -prune -o \
        -path ./results -prune -o \
        -path ./slurm_logs -prune -o \
        -path ./paper_assets -prune -o \
        -name '__pycache__' -prune -o \
        -type f \( -name '*.py' -o -name '*.sh' -o -name '*.md' \
                   -o -name '*.tex' -o -name 'Makefile' \) -print \
    | sed 's|^\./||' | LC_ALL=C sort | while read -r f; do
    # LC_ALL=C: byte order, the same on every machine. Without it the
    # manifest's line order follows the local locale (en_US sorts
    # 'base.py' before '_chatvlm.py', C does the opposite), and two
    # identical trees compare as different — seen Roihu vs the build
    # machine on 2026-12-13.
        printf '%s  %s\n' "$(md5sum "$f" | cut -d' ' -f1)" "$f"
    done
}

static_checks() {
    local rc=0

    echo "── syntax ──"
    local -a sources=()
    while IFS= read -r -d '' f; do
        sources+=("$f")
    done < <(find . -name '*.py' -not -path '*/__pycache__/*' -print0)
    if [[ ${#sources[@]} -eq 0 ]]; then
        echo "  ✗ no .py files found — wrong directory?"; rc=1
    elif $PYTHON -m py_compile "${sources[@]}" 2>&1; then
        echo "  ✓ all ${#sources[@]} .py files compile"
    else
        echo "  ✗ a .py file does not compile"; rc=1
    fi
    for f in *.sh; do
        [[ -e "$f" ]] || continue
        if bash -n "$f" 2>&1; then
            echo "  ✓ $f parses"
        else
            echo "  ✗ $f has a syntax error"; rc=1
        fi
    done

    echo
    echo "── undefined names ──"
    if $PYTHON -m pyflakes . 2>/dev/null; then
        echo "  ✓ pyflakes clean"
    else
        echo "  ! pyflakes reported something (or is not installed)"
    fi

    echo
    echo "── call signatures ──"
    if $PYTHON tools/check_calls.py . 2>&1 | tail -2; then
        :
    fi

    echo
    echo "── no credentials in source ──"
    # A token literal in a file both leaks it and overrides whichever
    # token actually has access, which is how a run produced 401s on a
    # repository the user had been granted.
    local hits
    # A fixture under tools/ may opt out with a `not-a-real-token`
    # comment, which the token tests use. The opt-out is scoped to that
    # directory, so it cannot quietly whitelist a token in the code that
    # actually runs on the cluster.
    hits=$(grep -rnE '(hf_[A-Za-z0-9]{30,}|HF_TOKEN=["'"'"']?hf_)' \
              --include='*.py' --include='*.sh' . 2>/dev/null \
           | grep -v 'verify_sync.sh' \
           | grep -vE '^\./tools/[^:]+:[0-9]+:.*not-a-real-token' || true)
    if [[ -z "$hits" ]]; then
        echo "  ✓ no hardcoded tokens"
    else
        echo "  ✗ hardcoded token(s) found:"
        echo "$hits" | sed 's/^/    /'
        rc=1
    fi

    echo
    echo "── gated-repo token ──"
    local source
    source=$($PYTHON -c \
        'from medvision.config import describe_token_source as d; print(d())' \
        2>/dev/null || echo "could not be determined")
    if [[ "$source" == "not found" ]]; then
        echo "  ! no token found — MedGemma and CLIP+MedGemma will 401"
        echo "    set HF_TOKEN, or put it in a file named hf_token here,"
        echo "    or set HF_TOKEN_FILE=/path/to/hf_token"
    else
        echo "  ✓ found: $source"
    fi
    # A token file is deliberately outside the manifest below, so copying
    # the study between machines never carries the credential with it.
    for name in hf_token hf_token.txt .hf_token; do
        if [[ -f "$name" ]]; then
            echo "  note: ./$name is excluded from the sync manifest"
        fi
    done

    echo
    echo "── shebang before SBATCH ──"
    for f in *.sh; do
        [[ -e "$f" ]] || continue
        if grep -q '^#SBATCH' "$f"; then
            if [[ "$(head -1 "$f")" == '#!/bin/bash' ]]; then
                echo "  ✓ $f: shebang is line 1"
            else
                echo "  ✗ $f: #SBATCH present but line 1 is not the shebang,"
                echo "        so sbatch ignores the directives"
                rc=1
            fi
        fi
    done

    return $rc
}

case "${1:-}" in
    --compare)
        reference="${2:-}"
        if [[ -z "$reference" || ! -f "$reference" ]]; then
            echo "usage: bash verify_sync.sh --compare <manifest-file>" >&2
            exit 1
        fi
        tmp="$(mktemp)"
        manifest > "$tmp"
        if diff -u "$reference" "$tmp" > /dev/null; then
            echo "✓ identical: $(wc -l < "$tmp") files match $reference"
            rm -f "$tmp"
            exit 0
        fi
        echo "✗ this copy differs from $reference:"
        echo
        diff -u "$reference" "$tmp" | sed 's/^/  /'
        echo
        echo "Lines starting '-' are in the reference only, '+' here only."
        rm -f "$tmp"
        exit 1
        ;;
    --check)
        static_checks
        exit $?
        ;;
    --help|-h)
        sed -n '2,20p' "${BASH_SOURCE[0]:-$0}"
        exit 0
        ;;
    "")
        manifest
        exit 0
        ;;
    *)
        echo "unknown option '$1'; see --help" >&2
        exit 1
        ;;
esac
