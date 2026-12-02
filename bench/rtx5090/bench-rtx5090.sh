#!/usr/bin/env bash
# PRIV-18 — RTX 5090 measurement suite for the QBANIN/llama.cpp-5090 fork.
#
# Measures the full pp/tg benchmark matrix on an NVIDIA GeForce RTX 5090
# (Blackwell, sm_120) against two revisions and produces before/after tables
# (Markdown + CSV):
#
#   BEFORE = master baseline (unblocks PRIV-13)
#   AFTER  = PR #12 head (MMVQ nwarps tuning on sm_120)
#
# Usage (from the repo root or anywhere):
#   bash bench/rtx5090/bench-rtx5090.sh
#
# Tunables (environment variables):
#   BEFORE_REF=<git-ref>   revision for the "before" build (default: master baseline SHA)
#   AFTER_REF=<git-ref>    revision for the "after" build  (default: PR #12 head SHA)
#   MODELS_DIR=<path>      where GGUF models live           (default: $HOME/llama-models)
#   REPEATS=<n>            llama-bench repetitions per test (default: 5)
#   JOBS=<n>               build parallelism                (default: nproc)
#   SKIP_Q8=1              skip the optional Q8_0 pp runs
#   SKIP_LARGE=1           skip the optional 14B model runs
#   SKIP_DOWNLOAD=1        models already present in MODELS_DIR
#   RESULTS_DIR=<path>     output directory (default: <script dir>/results/<timestamp>)
#
# Machine requirements (RTX 5090 32 GB, driver >= 570, CUDA toolkit >= 12.8):
# see PRIV-18-protocol.md, section 2.

set -euo pipefail

# ---------------------------------------------------------------------------
# Fixed measurement points (PRIV-18 acceptance criteria)
# ---------------------------------------------------------------------------
BEFORE_REF="${BEFORE_REF:-870d12d6fee4b76c112edc15fe0eb3c43c752ce9}"  # master (upstream sync + MTP PR #11)
AFTER_REF="${AFTER_REF:-8beaa0fb469d25417604bcf2141840f34a2e8e27}"     # PR #12 head

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-$SCRIPT_DIR/results/$(date -u +%Y%m%d-%H%M%S)}"
WORKTREE_DIR="$RESULTS_DIR/worktrees"
MODELS_DIR="${MODELS_DIR:-$HOME/llama-models}"
REPEATS="${REPEATS:-5}"
JOBS="${JOBS:-$(nproc)}"

mkdir -p "$RESULTS_DIR" "$MODELS_DIR"

log()  { printf '\n\033[1;36m[priv18]\033[0m %s\n' "$*" >&2; }
warn() { printf '\n\033[1;33m[priv18] WARN:\033[0m %s\n' "$*" >&2; }

# ---------------------------------------------------------------------------
# Models (bartowski GGUFs on HuggingFace)
# ---------------------------------------------------------------------------
HF="https://huggingface.co"
MODEL_LLM31_8B_Q4_K_M="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"   # required, ~4.9 GB
MODEL_LLM31_8B_Q8_0="Meta-Llama-3.1-8B-Instruct-Q8_0.gguf"       # optional (pp control), ~8.5 GB
MODEL_QWEN14B_Q4_K_M="Qwen2.5-14B-Instruct-Q4_K_M.gguf"          # optional (larger model), ~9.5 GB

download_model() { # $1=url $2=dest
  local url="$1" dest="$2"
  if [[ -f "$dest" ]]; then
    log "Model present, skipping download: $dest"
    return 0
  fi
  log "Downloading $(basename "$url") (~see HF)"
  curl -fL --retry 3 --retry-delay 10 -o "${dest}.part" "$url"
  mv "${dest}.part" "$dest"
}

# ---------------------------------------------------------------------------
# Environment documentation (mandatory per protocol section 7)
# ---------------------------------------------------------------------------
capture_env() {
  local f="$RESULTS_DIR/env.txt"
  {
    echo "# PRIV-18 environment capture — $(date -u +%FT%TZ)"
    echo
    echo "## system"
    uname -a
    echo
    echo "## cpu"
    lscpu 2>/dev/null | grep -Ei 'model name|^CPU\(s\)|thread|socket' || true
    echo
    echo "## memory"
    free -h 2>/dev/null || true
    echo
    echo "## gpu / driver (nvidia-smi)"
    nvidia-smi || echo "nvidia-smi failed"
    echo
    echo "## cuda toolkit"
    nvcc --version || echo "nvcc not found in PATH"
    echo
    echo "## build toolchain"
    cmake --version | head -1 || true
    gcc --version | head -1 || true
    echo
    echo "## revisions under test"
    echo "BEFORE_REF=$BEFORE_REF"
    git -C "$REPO_ROOT" log -1 --format='  before commit: %ci %s' "$BEFORE_REF" 2>/dev/null || echo "  before commit: unknown locally"
    echo "AFTER_REF=$AFTER_REF"
    git -C "$REPO_ROOT" log -1 --format='  after commit:  %ci %s' "$AFTER_REF" 2>/dev/null || echo "  after commit:  unknown locally"
    echo
    echo "## build flags"
    echo "-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real"
    echo
    echo "## benchmark settings"
    echo "REPEATS=$REPEATS JOBS=$JOBS MODELS_DIR=$MODELS_DIR"
  } > "$f"
  log "Environment documented in $f"
}

gpu_snapshot() { # $1=label $2=file
  {
    echo "== $1 @ $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv 2>/dev/null || true
    nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader 2>/dev/null || true
  } >> "$2"
}

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
preflight() {
  command -v nvidia-smi >/dev/null || { echo "[priv18] FATAL: nvidia-smi not found — this suite measures an NVIDIA GPU." >&2; exit 1; }
  command -v git    >/dev/null || { echo "[priv18] FATAL: git not found." >&2; exit 1; }
  command -v cmake  >/dev/null || { echo "[priv18] FATAL: cmake not found." >&2; exit 1; }
  command -v python3 >/dev/null || { echo "[priv18] FATAL: python3 not found (report generation)." >&2; exit 1; }
  command -v curl   >/dev/null || { echo "[priv18] FATAL: curl not found." >&2; exit 1; }

  local gpu
  gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  log "GPU: $gpu"
  if ! echo "$gpu" | grep -q "RTX 5090"; then
    warn "GPU is '$gpu', expected RTX 5090. Sanity ranges in the report apply to the RTX 5090."
  fi

  if command -v nvcc >/dev/null; then
    local ver
    ver="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')"
    log "CUDA toolkit: $ver"
    if ! python3 -c "import sys; v=tuple(map(int,'$ver'.split('.'))); sys.exit(0 if v >= (12,8) else 1)"; then
      warn "CUDA toolkit $ver < 12.8 — sm_120a compilation may fail or fall back."
    fi
  else
    warn "nvcc not found in PATH — cmake will fail if the CUDA toolkit is not installed."
  fi

  local free_gb
  free_gb="$(df -BG --output=avail "$REPO_ROOT" | tail -1 | tr -dc '0-9')"
  if [[ -n "$free_gb" && "$free_gb" -lt 40 ]]; then
    warn "Only ${free_gb} GB free on the repo disk; plan ~30 GB (models + 2 worktrees + 2 builds)."
  fi
}

# ---------------------------------------------------------------------------
# Revisions
# ---------------------------------------------------------------------------
ensure_ref() { # $1=ref $2=label
  local ref="$1" label="$2"
  if git -C "$REPO_ROOT" cat-file -e "${ref}^{commit}" 2>/dev/null; then
    return 0
  fi
  log "Fetching $label ref ($ref) from origin..."
  git -C "$REPO_ROOT" fetch --all --prune --quiet || true
  if git -C "$REPO_ROOT" cat-file -e "${ref}^{commit}" 2>/dev/null; then
    return 0
  fi
  git -C "$REPO_ROOT" fetch origin "$ref" --quiet || {
    echo "[priv18] FATAL: cannot resolve $label ref $ref (fetched from origin, not present locally)." >&2
    exit 1
  }
}

# ---------------------------------------------------------------------------
# Build one revision in its own worktree
# ---------------------------------------------------------------------------
build_ref() { # $1=ref $2=label  -> echoes binary path
  local ref="$1" label="$2"
  local wt="$WORKTREE_DIR/$label"
  if [[ -d "$wt" ]]; then
    git -C "$REPO_ROOT" worktree remove --force "$wt" 2>/dev/null || rm -rf "$wt"
  fi
  log "[$label] worktree @ $ref -> $wt"
  git -C "$REPO_ROOT" worktree add --detach "$wt" "$ref"
  log "[$label] configuring (Release, GGML_CUDA=ON, CMAKE_CUDA_ARCHITECTURES=120a-real)"
  cmake -S "$wt" -B "$wt/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=120a-real
  log "[$label] building llama-bench (-j$JOBS)"
  cmake --build "$wt/build" --target llama-bench -j "$JOBS"
  echo "$wt/build/bin/llama-bench"
}

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
bench_one() { # $1=binary $2=phase $3=model_file $4=pp_list $5=tg_list
  local bin="$1" phase="$2" model="$3" pplist="$4" tglist="$5"
  local name csv logf
  name="$(basename "$model" .gguf)"
  csv="$RESULTS_DIR/${phase}-${name}.csv"
  logf="$RESULTS_DIR/${phase}-${name}.log"
  log "[$phase] llama-bench: $name  -p $pplist -n $tglist -r $REPEATS"
  "$bin" -m "$model" -p "$pplist" -n "$tglist" -r "$REPEATS" -o csv > "$csv" 2> "$logf" || {
    warn "llama-bench failed for $name ($phase) — see $logf"
    return 1
  }
}

run_suite() { # $1=binary $2=phase
  local bin="$1" phase="$2"
  # Required: Llama-3.1-8B-Instruct Q4_K_M — full matrix (pp512/1024/2048, tg128/256)
  bench_one "$bin" "$phase" "$MODELS_DIR/$MODEL_LLM31_8B_Q4_K_M" "512,1024,2048" "128,256"
  # Optional: Q8_0 as pp control (PR #12 touches the MMVQ K-quant path, Q8_0 should be ~unchanged)
  if [[ "${SKIP_Q8:-0}" != "1" ]]; then
    bench_one "$bin" "$phase" "$MODELS_DIR/$MODEL_LLM31_8B_Q8_0" "512,1024" "0" || true
  fi
  # Optional: larger model that fits in 32 GB
  if [[ "${SKIP_LARGE:-0}" != "1" ]]; then
    bench_one "$bin" "$phase" "$MODELS_DIR/$MODEL_QWEN14B_Q4_K_M" "512" "128" || true
  fi
}

# ---------------------------------------------------------------------------
# Report generation (python3: robust CSV parsing)
# ---------------------------------------------------------------------------
concat_phase_csv() { # $1=phase -> $RESULTS_DIR/$1-all.csv (single header)
  local phase="$1" first=1 f out="$RESULTS_DIR/${phase}-all.csv"
  : > "$out"
  for f in "$RESULTS_DIR/${phase}"-*.csv; do
    [[ -e "$f" ]] || continue
    [[ "$f" == "$out" ]] && continue
    if [[ "$first" -eq 1 ]]; then
      cat "$f" >> "$out"
      first=0
    else
      tail -n +2 "$f" >> "$out"
    fi
  done
}

generate_report() {
  python3 - "$RESULTS_DIR" "$BEFORE_REF" "$AFTER_REF" "$REPEATS" <<'PYEOF'
import csv, sys, datetime

results_dir, before_ref, after_ref, repeats = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

def load(path):
    rows = {}
    try:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["model_filename"], r["n_prompt"], r["n_gen"])
                rows[key] = r
    except FileNotFoundError:
        pass
    return rows

def test_label(r):
    np_, ng = r["n_prompt"], r["n_gen"]
    return f"pp{np_}" if int(ng) == 0 else f"tg{ng}"

before = load(f"{results_dir}/before-all.csv")
after = load(f"{results_dir}/after-all.csv")

def short_model(p):
    name = p.rsplit("/", 1)[-1]
    return name[:-5] if name.endswith(".gguf") else name

# --- sanity check (protocol section 8): Q4_K_M 8B tg on RTX 5090 ~ 200-300 tok/s
sanity_warnings = []
for phase_name, rows in (("before", before), ("after", after)):
    for key, r in rows.items():
        if "Q4_K_M" in short_model(key[0]) and "8B" in short_model(key[0]) and int(r["n_gen"]) in (128, 256):
            ts = float(r["avg_ts"])
            if not (200.0 <= ts <= 300.0):
                sanity_warnings.append(
                    f"{phase_name}: {short_model(key[0])} {test_label(r)} = {ts:.1f} tok/s — "
                    f"outside expected 200-300 tok/s. Verify clocks/throttling (nvidia-smi -q -d CLOCK,PERFORMANCE), "
                    f"thermals, power limit, and build flags (Release, sm_120, CUDA >= 12.8) before accepting the run."
                )

# --- comparison table
comp_rows = []
for key, rb in before.items():
    ra = after.get(key)
    if not ra:
        continue
    b, a = float(rb["avg_ts"]), float(ra["avg_ts"])
    delta = (a - b) / b * 100 if b > 0 else 0.0
    flag = "REGRESSION" if delta < -2.0 else "ok"
    comp_rows.append({
        "model": short_model(key[0]),
        "test": test_label(rb),
        "before": b,
        "before_std": float(rb["stddev_ts"]),
        "after": a,
        "after_std": float(ra["stddev_ts"]),
        "delta_pct": delta,
        "flag": flag,
    })
comp_rows.sort(key=lambda x: (x["model"], x["test"]))

with open(f"{results_dir}/comparison.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "test", "before_tok_s", "before_std", "after_tok_s", "after_std", "delta_pct", "flag"])
    for c in comp_rows:
        w.writerow([c["model"], c["test"], f"{c['before']:.2f}", f"{c['before_std']:.2f}",
                    f"{c['after']:.2f}", f"{c['after_std']:.2f}", f"{c['delta_pct']:.2f}", c["flag"]])

# --- REPORT.md
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
md = []
md.append("# PRIV-18 — RTX 5090 pp/tg report")
md.append("")
md.append(f"- Date: {now}")
md.append(f"- BEFORE (baseline): `{before_ref}`")
md.append(f"- AFTER (PR #12): `{after_ref}`")
md.append(f"- Repetitions per test: {repeats} (llama-bench reports avg +/- stddev across repeats; the first repeat also acts as warm-up)")
md.append("- Regression rule: any pp or tg drop of more than 2% vs BEFORE is flagged (project criterion).")
md.append("")
md.append("## Environment")
md.append("")
md.append("See `env.txt` (driver, CUDA toolkit, CPU, RAM, build flags, both SHAs) and `gpu-snapshots.log` (temp/power/clocks at start and end of each phase).")
md.append("")

def phase_table(rows):
    out = ["| model | test | avg tok/s | stddev tok/s |", "|---|---|---:|---:|"]
    items = sorted(rows.values(), key=lambda r: (short_model(r["model_filename"]), test_label(r)))
    for r in items:
        out.append(f"| {short_model(r['model_filename'])} | {test_label(r)} | {float(r['avg_ts']):.1f} | {float(r['stddev_ts']):.1f} |")
    return out

md.append(f"## BEFORE — master @ `{before_ref[:10]}`")
md.append("")
md.extend(phase_table(before) if before else ["(no before data)"])
md.append("")
md.append(f"## AFTER — PR #12 @ `{after_ref[:10]}`")
md.append("")
md.extend(phase_table(after) if after else ["(no after data)"])
md.append("")
md.append("## Before/after comparison")
md.append("")
md.append("| model | test | before t/s | after t/s | delta % | flag |")
md.append("|---|---|---:|---:|---:|---|")
for c in comp_rows:
    md.append(f"| {c['model']} | {c['test']} | {c['before']:.1f} | {c['after']:.1f} | {c['delta_pct']:+.2f}% | {c['flag']} |")
md.append("")
if sanity_warnings:
    md.append("## Sanity warnings")
    md.append("")
    for s in sanity_warnings:
        md.append(f"- {s}")
    md.append("")

with open(f"{results_dir}/REPORT.md", "w") as f:
    f.write("\n".join(md))

print(f"[priv18] REPORT.md and comparison.csv written to {results_dir}")
for s in sanity_warnings:
    print(f"[priv18] SANITY WARN: {s}", file=sys.stderr)
PYEOF
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
  log "PRIV-18 RTX 5090 measurement suite"
  log "BEFORE=$BEFORE_REF"
  log "AFTER =$AFTER_REF"
  log "RESULTS_DIR=$RESULTS_DIR"

  preflight
  capture_env
  gpu_snapshot "suite start" "$RESULTS_DIR/gpu-snapshots.log"

  log "Downloading models..."
  if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
    download_model "$HF/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/$MODEL_LLM31_8B_Q4_K_M" "$MODELS_DIR/$MODEL_LLM31_8B_Q4_K_M"
    if [[ "${SKIP_Q8:-0}" != "1" ]]; then
      download_model "$HF/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/$MODEL_LLM31_8B_Q8_0" "$MODELS_DIR/$MODEL_LLM31_8B_Q8_0"
    fi
    if [[ "${SKIP_LARGE:-0}" != "1" ]]; then
      download_model "$HF/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/$MODEL_QWEN14B_Q4_K_M" "$MODELS_DIR/$MODEL_QWEN14B_Q4_K_M"
    fi
  fi

  ensure_ref "$BEFORE_REF" "BEFORE"
  ensure_ref "$AFTER_REF" "AFTER"

  # ---- Phase 1: BEFORE (baseline) ----
  local before_bin
  before_bin="$(build_ref "$BEFORE_REF" "before")"
  log "BEFORE binary: $before_bin"
  run_suite "$before_bin" "before"
  gpu_snapshot "after BEFORE phase" "$RESULTS_DIR/gpu-snapshots.log"

  # ---- Phase 2: AFTER (PR #12) ----
  local after_bin
  after_bin="$(build_ref "$AFTER_REF" "after")"
  log "AFTER binary: $after_bin"
  run_suite "$after_bin" "after"
  gpu_snapshot "suite end" "$RESULTS_DIR/gpu-snapshots.log"

  concat_phase_csv "before"
  concat_phase_csv "after"
  generate_report

  cat "$RESULTS_DIR/REPORT.md"

  log "Done. Results in: $RESULTS_DIR"
  log "Files: REPORT.md, comparison.csv, before-all.csv, after-all.csv, env.txt, gpu-snapshots.log, per-model CSVs + logs"
  log "Cleanup when finished: git -C \"$REPO_ROOT\" worktree remove --force \"$WORKTREE_DIR/before\" \"$WORKTREE_DIR/after\" (or keep for re-runs)"
}

main "$@"
