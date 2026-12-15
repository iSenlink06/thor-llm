# Benchmark & L2 Pin Troubleshooting Report (`v0.10.0-512k` on DRIVE Thor)

> **Environment**: NVIDIA DRIVE Thor (`sm_110a`, 46 GiB unified pool, DRIVE OS `6.1.119-rt45-prod-rt-tegra`, CUDA `13.5.1` / `compat 620.81`)  
> **Engine Config**: `2×512K` (`PICO_MAX_SLOTS=2`, `PICO_MAX_CONTEXT=524288`), `dense=fp8`, `kv=fp8`, `PICO_KV_RAM_CACHE_GB=6`, `PICO_HUGEPAGES=23552`, `PICO_HC4_L2_PIN=0`, `temp=0.3`, `effort=high`, `presence_penalty=0.0`

---

## 1. Key Upgrades in `v0.10.0-512k` + `DFlash2-Agent`

1. **P0 — `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (v3)**: Drop-in 80-tensor isomorphic replacement (`754 MB`, `0 B` extra VRAM vs legacy FP8 DFlash2).
2. **P1 (`PICO_DF2_VOCAB=2`)**: Zero-VRAM 5-tier dynamic draft vocabulary head (`65K / 91K-ZH / 96K / 148K / 248K`) + single-pass `M=7` fused zero-DRAM Top-16 (target verification remains 100% lossless over full 248,320 vocab).
3. **P2 (`PICO_SUFFIX_LOOKUP=1`)**: CPU 64K-window online suffix automaton fused with `Pairwise-DDTree` (depth 15 / `N=16`).
4. **P3 (`PICO_SPEC_TREE_DYN=1`)**: Per-step dynamic draft tree width tuned for Thor.
5. **Pi Agent Server-Side Benchmark (`mode="pi"`)**: Built-in multi-slot SSE agent benchmark in `web/bench.js` and `src/http/http_server.cpp`.
6. **512K Support (`src/kernels/qsa.cu` 3-line patch)**: Extends indexer capacity from `65536` (`256K`) to `131072` (`512K`) with Mode 6 fallback above `256K`.

---

## 2. Root Cause Analysis: `PICO_HC4_L2_PIN` Prefill Regression

`v0.10.0` source (`src/kernels/hc4.cu:7524`) defaults `PICO_HC4_L2_PIN=5` (18 MiB L2 persistence window). On DRIVE OS `6.1.119-rt45-prod-rt-tegra`, enabling `L2_PIN=5` triggers a **~58–59% cold prefill throughput drop**.

Controlled A/B benchmark on the same Thor node (`v0.10.0-512k + DFlash2-Agent`, `compat 620.81`):

| Cold Prefill Length | `PICO_HC4_L2_PIN=0` (Recommended) | `PICO_HC4_L2_PIN=5` (Source Default) | Impact |
| :--- | :---: | :---: | :---: |
| `8K` (`7,931 tok`) | **`8,144.1 tok/s`** (`0.98 s`) | `3,394.4 tok/s` (`2.34 s`) | `pin=5` **-58.3%** |
| `32K` (`31,800 tok`) | **`8,756.6 tok/s`** (`3.64 s`) | `3,569.1 tok/s` (`8.92 s`) | `pin=5` **-59.2%** |
| `128K` (`127,307 tok`) | **`8,169.1 tok/s`** (`15.59 s`) | `3,445.9 tok/s` (`36.95 s`) | `pin=5` **-57.8%** |
| `256K` (`254,637 tok`) | **`7,831.8 tok/s`** (`32.52 s`) | *(aborted)* | — |

**Conclusion**: Always pin `Environment=PICO_HC4_L2_PIN=0` in systemd units on DRIVE OS `6.1.119-rt45`.

---

## 3. `v0.9.0-512k` vs `v0.10.0-512k` Benchmark (`2×512K`, `PICO_HC4_L2_PIN=0`)

Memory footprint is identical: `slots=11.60 GiB`, `l2_ram=6.00 GiB`, `GPU free=3.91 / 46.00 GiB` (`0 B` extra VRAM).

| Scenario (`/api/bench` & Long-Context) | `v0.9.0-512k` (Legacy DFlash2) | `v0.10.0-512k` (`DFlash2-Agent` + P1–P3) | Delta |
| :--- | :---: | :---: | :---: |
| **4K `code` 1-slot (`T=0, non-think`)** | `249.9 tok/s` (AL `6.92`) | **`308.2–310.6 tok/s`** (AL **`8.83`**) | **`+23.3% ~ +24.3%`** |
| **4K `code` 2-slot (`T=0, non-think`)** | `374.3 agg` / `190.5`/slot | **`397.8–401.2 agg`** / `210.2–212.0`/slot (AL **`7.21`**) | **`+6.3% ~ +7.2%`** |
| **4K `code` 1-slot / 2-slot (`T=0.3, think`)** | `147.8` / `201.9 agg` | `104.8` / **`219.0 agg`** (2-slot AL `3.82`) | 2-slot **`+8.5%`** |
| **4K `prose` 1-slot / 2-slot (`T=0, non-think`)** | — | **`153.3`** (AL `3.66`) / **`218.0 agg`** | — |
| **4K `json` 1-slot / 2-slot (`T=0, non-think`)** | — | **`187.7`** (AL `4.49`) / **`336.3 agg`** (AL `4.79`) | — |
| **4K `structured` 1-slot / 2-slot (`T=0, non-think`)** | — | **`332.8`** (AL `7.76`) / **`327.8 agg`** (AL `5.45`) | — |
| **Pi Agent 2-slot (`effort=low, T=0.3, max_tokens=512`)** | — | **`266.7 agg tok/s`** (`2/2 ok`, max TTFT `102ms`, wall `3.9s`) | New |
| **~300K (`291,405 tok`) 1-slot / 2-slot (`code, T=0`)** | `238.4` (AL `7.11`) / `216.0*` | **`262.9`** (AL **`8.53`**) / **`220.6 agg`** (AL `5.00`) | 1-slot **`+10.3%`** |
| **~480K (`466,267 tok`) 1-slot / 2-slot (`code, T=0`)** | `90.6*` (early EOS) / **`302.7 agg`** | **`230.2`** (AL **`7.76`**) / `270.0 agg` (AL `6.17`) | Stable 1-slot |
| **Cold Prefill (`8K / 32K / 128K / 256K`)** | `8,446 / 8,753 / 8,145 / 7,783` | `8,144 / 8,757 / 8,169 / 7,832 tok/s` | Parity |
| **Near-Full-Context Needle (`500,574 tok`)** | `6,485.0 tok/s` (`509K`), PASS | **`6,351.4 tok/s`** (`TTFT=78.813s`), PASS | 100% PASS |

### Multi-Node Rollout Observations (4-Node Cluster)

- **Self-contained deployment (`dflash2-agent` + independent `cuda13/` inside versioned directory)**: Verified `141.7 tok/s` (`256 tok`, `1800.04 ms`, `verify_steps=75`, avg `AL ≈ 3.41`) at `temp=0`, `max_tokens=256`.
- **Clean baseline node (non-LoRA)**: `144.4 tok/s` (`1765.84 ms`, `verify_steps=75`, avg `AL ≈ 3.41`); verified stable under `128K–143K` production `tool_calls` load.
- **With optional 26-layer rank-2 LoRA (`ablate=26L`)**: `--test-parity` `100% BIT-EXACT (3/3)`; `256-tok` decode `138.8 tok/s` (`1837.6 ms`, `verify_steps=79`, avg `AL ≈ 3.24`).
