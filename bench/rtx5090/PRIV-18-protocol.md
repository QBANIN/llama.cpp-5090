# PRIV-18 — Measurement protocol: RTX 5090 baseline + PR #12 before/after

Purpose: one measurement session on an NVIDIA GeForce RTX 5090 machine that
delivers (a) the master baseline required by PRIV-13 and (b) the mandatory
before/after proof for PR #12 ("ggml-cuda: use GB10 mmvq nwarps tuning on
consumer Blackwell (sm_120)"). The executable suite is
`bench/rtx5090/bench-rtx5090.sh`; this document defines what it measures,
why, and how to accept or reject the numbers.

## 1. Measurement points

| Role    | Revision | SHA | Notes |
|---------|----------|-----|-------|
| BEFORE  | `master` | `870d12d6fee4b76c112edc15fe0eb3c43c752ce9` | upstream sync + MTP PR #11; the baseline for PRIV-13 and the regression reference |
| AFTER   | PR #12 head | `8beaa0fb469d25417604bcf2141840f34a2e8e27` | branch `agent/cuda-kernel-engineer/50558a9a1694`; master + MMVQ nwarps change |

If PR #12 is force-pushed before the session, re-resolve its head with
`gh pr view 12 --repo QBANIN/llama.cpp-5090 --json headRefOid` and pass
`AFTER_REF=<new-sha>` to the script.

## 2. Machine requirements

- GPU: NVIDIA GeForce RTX 5090, 32 GB GDDR7 (Blackwell, compute capability
  12.0 / sm_120, ~1.8 TB/s DRAM bandwidth).
- Driver: >= 570 (CUDA 12.8 generation; `nvidia-smi` prints the version).
- CUDA toolkit: >= 12.8 (`nvcc --version`) — required to compile sm_120a
  kernels; older toolkits cannot target the 5090 properly.
- OS: Linux x86_64 (Ubuntu 22.04+ recommended).
- CPU/RAM: >= 8 cores, >= 32 GB RAM (two sequential Release builds + model loads).
- Disk: >= 40 GB free (models ~23 GB + two source worktrees + two build trees).
- Tooling: git, cmake >= 3.16, GCC, curl, python3 (report generation).
- No other GPU workload during the session (check `nvidia-smi` utilization).

## 3. Build

Both revisions are built identically (any flag difference invalidates the
comparison):

```
cmake -S <worktree> -B <worktree>/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120a-real
cmake --build <worktree>/build --target llama-bench -j$(nproc)
```

Mandatory: `Release` (asserts/off slow the kernels) and
`CMAKE_CUDA_ARCHITECTURES=120a-real` (native sm_120 code path). Binary:
`<build>/bin/llama-bench`.

## 4. Model matrix

All GGUFs are the bartowski uploads on HuggingFace (script downloads them):

| Model | File | Size | Tests | Status |
|-------|------|------|-------|--------|
| Meta-Llama-3.1-8B-Instruct Q4_K_M | `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | ~4.9 GB | pp512, pp1024, pp2048, tg128, tg256 | required |
| Meta-Llama-3.1-8B-Instruct Q8_0 | `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` | ~8.5 GB | pp512, pp1024 | optional (pp control) |
| Qwen2.5-14B-Instruct Q4_K_M | `Qwen2.5-14B-Instruct-Q4_K_M.gguf` | ~9.5 GB | pp512, tg128 | optional (larger model, fits in 32 GB) |

Q8_0 acts as a control: PR #12 touches the MMVQ K-quant decode path, so the
Q8_0 rows should be approximately unchanged; a large move there points to a
measurement artifact, not the kernel change.

## 5. Benchmark commands

`llama-bench` flags: `-p` prompt sizes (comma list), `-n` generation lengths
(comma list, `0` = pp only), `-r` repetitions per test, `-o csv` machine
output. Each CSV row carries `avg_ts` (mean tok/s) and `stddev_ts` across the
repetitions, plus `build_commit` so every row is traceable to a revision.

| Phase / model | Command (binary = `<build>/bin/llama-bench`) |
|---|---|
| 8B Q4_K_M (both phases) | `llama-bench -m <model> -p 512,1024,2048 -n 128,256 -r 5 -o csv` |
| 8B Q8_0 (both phases)   | `llama-bench -m <model> -p 512,1024 -n 0 -r 5 -o csv` |
| 14B Q4_K_M (both phases)| `llama-bench -m <model> -p 512 -n 128 -r 5 -o csv` |

Repetition policy: `-r 5` by default. The first repetition doubles as warm-up
(allocator/CUDA context warm-up); the reported mean then includes it, which
biases the mean by at most ~20% of one warm-up penalty. If `stddev_ts`
exceeds ~5% of `avg_ts` for a row, re-run that model with `-r 7` or more.

Run discipline: one quiet window per phase, BEFORE phase fully completed
before the AFTER phase starts, same `MODELS_DIR` in both phases (the join key
includes the model path).

## 6. Environment documentation (mandatory in every run)

The script writes `env.txt`: `nvidia-smi` (driver, GPU, memory), `nvcc
--version`, `cmake --version`, `uname -a`, CPU model, RAM, the two SHAs under
test, the exact build flags, and the benchmark settings. It also appends GPU
snapshots (temperature, power draw, power limit, SM/memory clocks, active
clock-throttling reasons) to `gpu-snapshots.log` at suite start, after the
BEFORE phase, and at suite end — this is the evidence for rejecting numbers
taken under thermal throttling.

Optional (root): lock clocks to remove boost variability,
`nvidia-smi -lgc <max_sm>,<max_mem>` (max from `nvidia-smi -q -d CLOCK`),
reset with `nvidia-smi -rgc`. Not required for acceptance.

## 7. Sanity ranges (Q4_K_M 8B on RTX 5090)

- **tg (128/256): ~200–300 tok/s.** Decoding an 8B Q4_K_M model moves ~4.9 GB
  of weights per token; at ~1.8 TB/s the theoretical ceiling is ~350 tok/s, so
  200–300 is the expected practical band.
- **pp512–pp2048: roughly 1,500–4,000 tok/s** (mixed compute/bandwidth; pp
  throughput degrades with prompt length as the KV cache grows).

A result outside these ranges is NOT accepted; verify in this order:
1. Clocks and throttling reasons — `nvidia-smi -q -d CLOCK,PERFORMANCE`.
2. Thermals — temperature.gpu should stay < ~85 °C sustained.
3. Power limit — not reduced below the card's default TGP (575 W).
4. Build flags — Release, `CMAKE_CUDA_ARCHITECTURES=120a-real`, CUDA >= 12.8
   (all recorded in `env.txt`).
5. Offload — all layers on GPU (default `llama-bench` behavior).

The script emits a `SANITY WARN` for any out-of-range tg row automatically.

## 8. Acceptance of the PR #12 result

- `delta % = (after − before) / before × 100` per test row.
- Project criterion: any pp or tg drop of **more than 2%** vs BEFORE is a
  regression and must be flagged (the script writes `REGRESSION` in
  `comparison.csv`).
- PR #12 changes the MMVQ decode kernel, so movement is expected primarily on
  the tg rows of the K-quant model; pp rows should be ~unchanged.

## 9. Runbook (single session on the 5090 machine)

1. Verify section 2 requirements (`nvidia-smi`, `nvcc --version`).
2. Ensure the repo is at least as fresh as both SHAs (the script fetches what
   is missing).
3. Run: `bash bench/rtx5090/bench-rtx5090.sh`
   (first run downloads ~23 GB of models).
4. On completion collect: `REPORT.md`, `comparison.csv`, `env.txt`,
   `gpu-snapshots.log` from the printed `RESULTS_DIR`.
5. Post the results to Multica (Polish, two sections) with the BEFORE column
   as the PRIV-13 baseline and the comparison table as the PR #12 proof.
6. Clean up worktrees if desired:
   `git worktree remove --force <RESULTS_DIR>/worktrees/before <RESULTS_DIR>/worktrees/after`.

Estimated wall time on the 5090 machine: downloads network-dependent; two
Release builds ~15–30 min each (sequential); the benchmark matrix itself is
short (~15–30 min total, the 8B Q4_K_M tests take seconds to low minutes per
repetition).
