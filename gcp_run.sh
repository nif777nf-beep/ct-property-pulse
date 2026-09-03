#!/usr/bin/env bash
#
# Run CT Property Pulse on Google Cloud from the terminal. No console clicking.
#
# Uses Colab Enterprise *notebook executions* rather than an interactive runtime.
# That choice is the cost control: an execution provisions an L4, runs the
# notebook to completion, writes the executed notebook and outputs to GCS, and
# tears the runtime down. There is no idle clock to forget about.
#
#   ./gcp_run.sh              # full run
#   ./gcp_run.sh --dry-run    # print what it would do, change nothing
#
set -euo pipefail

# Never let gcloud open an interactive prompt. Without this, a check against a
# disabled API asks "enable and retry? (y/N)" - and if that check's output is
# redirected, the prompt is invisible and the script appears to hang forever.
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

# ---------------------------------------------------------------- config ----
REGION="${REGION:-us-central1}"
NOTEBOOK="${NOTEBOOK:-CT_Property_Pulse_Enterprise.ipynb}"
TEMPLATE_NAME="${TEMPLATE_NAME:-ct-pulse-l4}"
MACHINE="${MACHINE:-g2-standard-4}"
ACCELERATOR="${ACCELERATOR:-NVIDIA_L4}"
DISK_GB="${DISK_GB:-50}"
EXEC_TIMEOUT="${EXEC_TIMEOUT:-2h}"

DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
warn() { printf '  \033[33m! %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m+ %s\033[0m\n' "$*"; }

run() {
  if [[ $DRY_RUN -eq 1 ]]; then
    # Quote each argument so the printed line is actually copy-pasteable
    # (display names contain spaces and parentheses).
    printf '  [dry-run]'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

# Every read-only probe goes through here: stdin closed so nothing can block,
# stderr captured so a real error is still reportable.
probe() {
  "$@" </dev/null >/dev/null 2>"$ERRFILE"
}

ERRFILE="$(mktemp)"
trap 'rm -f "$ERRFILE"' EXIT

# ------------------------------------------------------------- preflight ----
say "Preflight"

command -v gcloud >/dev/null || { echo "  gcloud not found. Install the Google Cloud SDK."; exit 1; }
ok "$(gcloud version 2>/dev/null </dev/null | head -1)"

ACCOUNT="$(gcloud config get-value account 2>/dev/null || true)"
[[ -n "$ACCOUNT" && "$ACCOUNT" != "(unset)" ]] || {
  echo "  Not authenticated. Run: gcloud auth login"; exit 1; }
ok "authenticated as $ACCOUNT"

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
[[ -n "$PROJECT" && "$PROJECT" != "(unset)" ]] || {
  echo "  No project set. Run: gcloud config set project YOUR_PROJECT"; exit 1; }
ok "project $PROJECT"

USER_EMAIL="${USER_EMAIL:-$ACCOUNT}"
[[ -f "$NOTEBOOK" ]] || { echo "  Notebook not found: $NOTEBOOK"; exit 1; }
ok "notebook $NOTEBOOK"

BUCKET="ct-property-pulse-${PROJECT}"
STAMP="$(date +%Y%m%d-%H%M%S)"

REQUIRED_APIS=(
  aiplatform.googleapis.com
  compute.googleapis.com
  storage.googleapis.com
  secretmanager.googleapis.com
  notebooks.googleapis.com
)

say "Checking required APIs"
ENABLED="$(gcloud services list --enabled --project="$PROJECT" \
             --format='value(config.name)' </dev/null 2>"$ERRFILE" || true)"
if [[ -z "$ENABLED" ]]; then
  warn "could not read the enabled-API list:"
  sed 's/^/      /' "$ERRFILE" | head -3
fi

MISSING=()
for api in "${REQUIRED_APIS[@]}"; do
  if grep -qx "$api" <<<"$ENABLED"; then ok "$api"; else warn "$api  NOT ENABLED"; MISSING+=("$api"); fi
done

if [[ ${#MISSING[@]} -gt 0 ]]; then
  if [[ $DRY_RUN -eq 1 ]]; then
    warn "${#MISSING[@]} API(s) not enabled. A real run enables them first."
    warn "Resource checks below will report 'cannot check' until then - expected."
  else
    say "Enabling ${#MISSING[@]} API(s) (takes a minute)"
    gcloud services enable "${MISSING[@]}" --project="$PROJECT"
    ok "enabled"
  fi
fi

api_ready() {  # api_ready <api> -> is it safe to probe resources of this type?
  grep -qx "$1" <<<"$ENABLED"
}

cat <<EOF

  project     $PROJECT
  region      $REGION
  notebook    $NOTEBOOK
  machine     $MACHINE + 1x $ACCELERATOR (${DISK_GB}GB disk)
  bucket      gs://$BUCKET
  identity    $USER_EMAIL
  timeout     $EXEC_TIMEOUT
EOF

# ---------------------------------------------------------------- bucket ----
say "Ensuring bucket gs://$BUCKET"
if ! api_ready storage.googleapis.com && [[ $DRY_RUN -eq 1 ]]; then
  warn "cannot check (storage API off); a real run would create it if missing"
elif probe gcloud storage buckets describe "gs://$BUCKET" --project="$PROJECT"; then
  ok "already exists"
else
  run gcloud storage buckets create "gs://$BUCKET" \
    --project="$PROJECT" --location="$REGION" --uniform-bucket-level-access
fi

# ------------------------------------------------------------ hf secret -----
# Gemma is a gated model. The notebook reads this secret when running headlessly.
say "Ensuring Secret Manager secret 'hf-token'"
if ! api_ready secretmanager.googleapis.com && [[ $DRY_RUN -eq 1 ]]; then
  warn "cannot check (Secret Manager API off); a real run would prompt for a token"
elif probe gcloud secrets describe hf-token --project="$PROJECT"; then
  ok "already exists (delete it and re-run to rotate)"
elif [[ $DRY_RUN -eq 1 ]]; then
  printf '  [dry-run] would prompt for a Hugging Face read token\n'
else
  echo "  Paste a Hugging Face READ token (input hidden), then press Enter."
  echo "  Token:   https://huggingface.co/settings/tokens"
  echo "  Licence: https://huggingface.co/google/gemma-3-1b-it  (accept it first)"
  printf '  > '
  read -rs HF_TOKEN </dev/tty
  echo
  [[ -n "$HF_TOKEN" ]] || { echo "  empty token, aborting"; exit 1; }
  printf '%s' "$HF_TOKEN" | gcloud secrets create hf-token \
    --project="$PROJECT" --replication-policy=automatic --data-file=-
  unset HF_TOKEN
  ok "stored"
fi

# -------------------------------------------------------- runtime template --
say "Ensuring runtime template '$TEMPLATE_NAME'"
if ! api_ready aiplatform.googleapis.com && [[ $DRY_RUN -eq 1 ]]; then
  warn "cannot check (Vertex AI API off); a real run would create it if missing"
elif probe gcloud colab runtime-templates describe "$TEMPLATE_NAME" \
             --region="$REGION" --project="$PROJECT"; then
  ok "already exists - reusing it"
else
  run gcloud colab runtime-templates create \
    --project="$PROJECT" \
    --region="$REGION" \
    --runtime-template-id="$TEMPLATE_NAME" \
    --display-name="CT Property Pulse (L4)" \
    --machine-type="$MACHINE" \
    --accelerator-type="$ACCELERATOR" \
    --accelerator-count=1 \
    --disk-size-gb="$DISK_GB" \
    --disk-type=PD_BALANCED \
    --idle-shutdown-timeout=10m
fi

# ------------------------------------------------------------- execution ----
# If this fails with "does not have enough resources", that is a capacity
# stockout, not a quota problem: L4s are simply all busy in this region right
# now. Re-run in a few minutes, or try a different G2 shape - every G2 machine
# type carries the same single L4, so MACHINE=g2-standard-8 needs identical GPU
# quota but schedules onto a different pool.
say "Submitting notebook execution (blocks until the run finishes)"
EXEC_NAME="ct-pulse-${STAMP}"
OUT_URI="gs://${BUCKET}/runs/${STAMP}"

run gcloud colab executions create \
  --project="$PROJECT" \
  --region="$REGION" \
  --display-name="$EXEC_NAME" \
  --notebook-runtime-template="$TEMPLATE_NAME" \
  --direct-content="$NOTEBOOK" \
  --gcs-output-uri="$OUT_URI" \
  --execution-timeout="$EXEC_TIMEOUT" \
  --user-email="$USER_EMAIL"

# --------------------------------------------------------------- retrieve ---
say "Fetching results to ./gcp_results/${STAMP}"
run mkdir -p "gcp_results/${STAMP}"
if [[ $DRY_RUN -eq 0 ]]; then
  # Two places: the execution service writes the executed notebook under runs/,
  # and the notebook's own section 10 writes the benchmark JSON and figures
  # under outputs/. fill_readme.py needs the second.
  gcloud storage cp -r "${OUT_URI}/*" "gcp_results/${STAMP}/" 2>/dev/null \
    || warn "no executed notebook yet - gcloud colab executions list --region=$REGION"
  gcloud storage cp -r "gs://${BUCKET}/outputs/*" "gcp_results/${STAMP}/" 2>/dev/null \
    || warn "no outputs/ - did the notebook reach section 10?"

  if [[ -f "gcp_results/${STAMP}/results_gpu.json" ]]; then
    ok "benchmark results retrieved"
  else
    warn "results_gpu.json missing - fill_readme.py will have nothing to read"
  fi
else
  printf '  [dry-run] gcloud storage cp -r %s/* gcp_results/%s/\n' "$OUT_URI" "$STAMP"
  printf '  [dry-run] gcloud storage cp -r gs://%s/outputs/* gcp_results/%s/\n' "$BUCKET" "$STAMP"
fi

cat <<EOF

$( [[ $DRY_RUN -eq 1 ]] && echo "Dry run complete - nothing was created." || echo "Done." )

  outputs      gs://${BUCKET}/runs/${STAMP}
  local copy   ./gcp_results/${STAMP}

Next:
  python fill_readme.py --results-dir gcp_results/${STAMP}

Executions tear their own runtime down. Check nothing is left running:
  gcloud colab runtimes list --region=${REGION}

Remove the template and secret when finished:
  ./gcp_teardown.sh

EOF
