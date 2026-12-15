# pico-qwen4 v0.10.0-512k (NVIDIA DRIVE Thor / sm_110a)

Self-contained deployment bundle, 512K source patch, prebuilt `sm_110a` binary, systemd service template, and DRIVE OS benchmark / troubleshooting notes for running **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2-Agent** at **2×512K context** on NVIDIA DRIVE Thor (46–48 GiB unified pool).

## Package Layout

```text
pico-qwen4-v0.10.0-512k/
├── README.md                                 # Overview & quick start
├── DEPLOY.md                                 # Step-by-step deployment, parameters & L2_PIN redline
├── PROVENANCE.md                             # Upstream provenance, 512K patch diff & SHA256 ledger
├── SHA256SUMS.txt                            # File integrity manifest
├── bin/
│   └── pico-qwen4.512k                       # Prebuilt sm_110a binary (CUDA 13.5u1, 29,921,560 B)
├── build/
│   └── pico-qwen4 -> ../bin/pico-qwen4.512k  # Relative symlink for serve-qwen4.sh
├── source/
│   ├── pico-v0.10.0-512k-src.tar.gz          # Complete patched v0.10.0-512k source archive
│   └── pico-v0.10.0-512k-src.tar.gz.sha256
├── scripts/
│   ├── serve-qwen4.sh                        # Launch wrapper
│   ├── ensure_hugepages.sh                   # HugePages allocator/verifier
│   ├── prestart-thor.sh                      # Systemd ExecStartPre helper
│   ├── install_service.sh                    # Service installer helper
│   ├── setup_cuda13_thor.sh                  # CUDA 13.5.1 runtime setup helper
│   └── thor_bench.py                         # Benchmark script
├── units/
│   └── pico-qwen4-35b-v0100-512k.service     # Sanitized production systemd unit template
├── web/                                      # Built-in Web UI & Pi Agent benchmark dashboard
└── docs/
    ├── BENCHMARKS_AND_L2_PIN_ANALYSIS.md     # v0.9.0 vs v0.10.0 benchmarks & PICO_HC4_L2_PIN=0 RCA
    └── build-v0100-512k.log                  # Sanitized cross-compilation build log
```

## Key Highlights

- **Binary**: `bin/pico-qwen4.512k` (SHA256 `1bfb656dcc0b96d4cd614ec88f79c0eb68721a3626546fcebb4e1a0f71cb1cd9`)
  - Upstream `tu95/pico-thor-qwen4` `v0.10.0` + 3-line `src/kernels/qsa.cu` 512K patch (`max_context=524288`)
  - Host tests: `test_spec_tree` 3/3, `test_antiloop` 38/38; On-device: `--test-kernels` 79/79, `--test-parity` 100% BIT-EXACT
- **Draft Model**: `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (`754 MB`, `model.safetensors` SHA256 `c2f9f5cf51477acd210f79da64de2cba8053b784979bc8e3d4995cefc96e8b39`)
- **Production Config (`2×512K`)**: `dense=fp8`, `kv=fp8`, `PICO_KV_RAM_CACHE_GB=6`, `PICO_HUGEPAGES=23552` (46 GiB), **`PICO_HC4_L2_PIN=0`**
- **Critical DRIVE OS Note**: On DRIVE OS `6.1.119-rt45`, `v0.10.0` source default `PICO_HC4_L2_PIN=5` causes a **~58–59% cold prefill regression** (`8.1K–8.8K → 3.4K–3.6K tok/s`). Always set `PICO_HC4_L2_PIN=0`. See `DEPLOY.md` and `docs/BENCHMARKS_AND_L2_PIN_ANALYSIS.md`.
