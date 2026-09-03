#!/usr/bin/env bash
#
# Check a Colab Enterprise notebook execution, and pull its results when it lands.
#
#   ./gcp_status.sh                       # newest execution, state only
#   ./gcp_status.sh --watch               # poll until it reaches a terminal state
#   ./gcp_status.sh --watch --fetch       # ...then download runs/ and outputs/
#   ./gcp_status.sh 7963310545824645120 --fetch
#
# Why this exists: `gcloud colab executions create` blocks on the creation LRO and
# gives up client-side at 1800s. That timeout says nothing about the job — it keeps
# running on Google's side — but it returns non-zero, so `set -e` in gcp_run.sh kills
# the script before its retrieve step and a perfectly good run is stranded in GCS.
# Submitting and collecting have to be separable. This is the collector.
#
# It reads gcsOutputUri and the stamp off the job itself rather than taking them as
# arguments, so it works on a run whose terminal scrollback is long gone.

set -euo pipefail
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

REGION="${REGION:-us-central1}"
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null </dev/null || true)}"
BUCKET="${BUCKET:-ct-property-pulse-${PROJECT}}"
POLL="${POLL:-60}"

say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
warn() { printf '  \033[33m! %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m+ %s\033[0m\n' "$*"; }

WATCH=0; FETCH=0; EXEC_ID=""
for a in "$@"; do
  case "$a" in
    --watch)   WATCH=1 ;;
    --fetch)   FETCH=1 ;;
    -h|--help) sed -n '3,10p' "$0"; exit 0 ;;
    -*)        echo "unknown flag: $a" >&2; exit 2 ;;
    *)         EXEC_ID="$a" ;;
  esac
done

command -v gcloud >/dev/null || { echo "gcloud not found."; exit 1; }
[[ -n "$PROJECT" ]] || { echo "No project set. gcloud config set project ..."; exit 1; }

if [[ -z "$EXEC_ID" ]]; then
  say "Finding the most recent execution"
  EXEC_ID="$(gcloud colab executions list \
      --region="$REGION" --project="$PROJECT" \
      --sort-by=~createTime --limit=1 \
      --format='value(name.basename())' </dev/null || true)"
  [[ -n "$EXEC_ID" ]] || { warn "no executions in $REGION"; exit 1; }
fi

field() {  # field <projection>
  gcloud colab executions describe "$EXEC_ID" \
    --region="$REGION" --project="$PROJECT" \
    --format="value($1)" </dev/null 2>/dev/null || true
}

terminal() {
  case "$1" in
    JOB_STATE_SUCCEEDED|JOB_STATE_FAILED|JOB_STATE_CANCELLED|JOB_STATE_EXPIRED) return 0 ;;
    *) return 1 ;;
  esac
}

say "Execution $EXEC_ID"
NAME="$(field displayName)"
printf '  name       %s\n' "${NAME:-?}"
printf '  created    %s\n' "$(field createTime)"

STATE="$(field jobState)"
[[ -n "$STATE" ]] || { warn "could not read jobState - wrong id or region?"; exit 1; }
printf '  state      %s\n' "$STATE"

if [[ $WATCH -eq 1 ]]; then
  while ! terminal "$STATE"; do
    sleep "$POLL"
    NEW="$(field jobState)"
    if [[ "$NEW" != "$STATE" ]]; then
      STATE="$NEW"
      printf '  %s  %s\n' "$(date +%H:%M:%S)" "$STATE"
    else
      printf '.'
    fi
  done
  printf '\n'
fi

case "$STATE" in
  JOB_STATE_SUCCEEDED) ok "succeeded" ;;
  JOB_STATE_FAILED)
    warn "failed"
    ERR="$(field status.message)"
    if [[ -n "$ERR" ]]; then printf '  %s\n' "$ERR"; fi
    warn "the executed notebook still lands in GCS - fetch it to see which cell died" ;;
  JOB_STATE_RUNNING|JOB_STATE_PENDING|JOB_STATE_QUEUED)
    warn "still going. Re-run with --watch to block, or just check back."
    if [[ $FETCH -eq 1 ]]; then warn "skipping fetch while it runs"; fi
    exit 0 ;;
  *) warn "state $STATE" ;;
esac

[[ $FETCH -eq 1 ]] || { echo; echo "Fetch it with:  ./gcp_status.sh $EXEC_ID --fetch"; exit 0; }

# ---------------------------------------------------------------- retrieve ---
# Two prefixes. The execution service writes the executed notebook under the job's
# own gcsOutputUri; the notebook's section 10 writes benchmark JSON, scaling.json,
# briefs and figures under outputs/. fill_readme.py needs the second one.
OUT_URI="$(field gcsOutputUri)"
STAMP="${NAME#ct-pulse-}"
[[ -n "$STAMP" && "$STAMP" != "$NAME" ]] || STAMP="$EXEC_ID"
DEST="gcp_results/${STAMP}"

say "Fetching to ./${DEST}"
mkdir -p "$DEST"

if [[ -n "$OUT_URI" ]]; then
  gcloud storage cp -r "${OUT_URI%/}/*" "$DEST/" </dev/null 2>/dev/null \
    || warn "nothing under ${OUT_URI}"
else
  warn "job reports no gcsOutputUri"
fi

gcloud storage cp -r "gs://${BUCKET}/outputs/*" "$DEST/" </dev/null 2>/dev/null \
  || warn "nothing under gs://${BUCKET}/outputs/ - the notebook did not reach section 10"

# The execution service nests everything one level deeper, under the job id, so
# look recursively - the same way fill_readme.py's find() does.
have() { [[ -n "$(find "$DEST" -name "$1" -print -quit 2>/dev/null)" ]]; }

echo
if have results_gpu.json && have results_cpu.json; then
  ok "benchmark results retrieved"
  have scaling.json && ok "scaling study present" || warn "no scaling.json"
  have briefs.json  && ok "Gemma briefs present"  || warn "no briefs.json - the Gemma section did not complete"
  FIGS="$(find "$DEST" -name 'fig*.png' 2>/dev/null | wc -l | tr -d ' ')"
  printf '  + %s figure(s)\n' "$FIGS"
  echo
  echo "Next:  python3 fill_readme.py --results-dir $DEST"
else
  warn "results_gpu.json / results_cpu.json missing"
  echo "  Open the executed notebook to see where it stopped:"
  echo "    ls -R $DEST"
fi
