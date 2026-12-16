# PROVENANCE — pico-qwen4 v0.10.0-512k

## 1. Build & Binary Provenance

| Artifact | Details | Checksum / Size |
| :--- | :--- | :--- |
| `bin/pico-qwen4.512k` | Built from `tu95/pico-thor-qwen4` `v0.10.0` + 3-line 512K `qsa.cu` patch via CUDA 13.5u1 cross-toolchain targeting `sm_110a` (DRIVE Thor). **2026-12-16 rebuild**: default `max_tokens` raised `4096 → 32768` (MoE ~3B active params + `effort=high` thinking budget 16384 can exhaust a 4096 output budget; only default-value changes, all other logic untouched) | `29,921,560` bytes<br>SHA256: `ff333f82dc55ac7a21ea0f6c0252db3465d63d2310f0eda277eda4efb8377980` |
| `source/pico-v0.10.0-512k-src.tar.gz` | Complete patched `v0.10.0-512k` source tree (`src/`, `tests/`, `scripts/`, `web/`, `Makefile`; excludes `.o` and binaries), **includes the `max_tokens=32768` rebuild changes** | See `pico-v0.10.0-512k-src.tar.gz.sha256` |
| `docs/build-v0100-512k.log` | Sanitized cross-compilation build log (initial `4096` build) | See `SHA256SUMS.txt` |
| `docs/build-v0100-512k-maxtok32768.log` | Sanitized incremental rebuild log (`max_tokens=32768`, 2026-12-16) | See `SHA256SUMS.txt` |

## 2. 512K Patch Summary (`src/kernels/qsa.cu`)

Upstream `v0.10.0` enforces a `65536`-group (`256K`) cap in `src/kernels/qsa.cu`. Three lines were patched to enable `524288` (`512K`) context:

1. **`L6370`**: Restrict Mode 7 indexer path to `2048 < max_groups <= 65536`; fall back to Mode 6 above 256K to avoid 16-bit group ID packing overflow.
2. **`L18848`**: Expand `kQsaIdxScoreSlotFloats` from `kDfBlock * 65536ull` to `kDfBlock * 131072ull` (`4 MiB/slot`).
3. **`L19654`**: Expand `kQsaTreeScoreSlotFloats` from `kMaxTreeNodes * 65536ull` to `kMaxTreeNodes * 131072ull` (`8 MiB/slot`).

## 3. Verification Matrix

- **Host unit tests**: `test_spec_tree` `3/3 PASS`, `test_antiloop` `38/38 PASS` (re-verified on the `32768` rebuild)
- **Target device self-tests**: `--test-kernels` `79/79 PASS`, `--test-parity` `100% BIT-EXACT (3/3)` (verified both without LoRA and with 26-layer rank-2 LoRA)
- **500K needle-in-a-haystack (`500,574 tok`)**: Exact target hit (`6,351.4 tok/s`, `TTFT=78.813s`)
- **`max_tokens=32768` acceptance (2026-12-16)**: with no client-supplied `max_tokens`, all three endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`) show slot `max_tokens: 32768`; long generation runs to the full `comp=32768` (`136.5 tok/s` under default `effort=high`, `temperature=0.3`); `/api/bench` (4K code, 1 slot, T=0) `329.5 tok/s`, `TTFT 100.1 ms` — no decode regression

## 4. Reference Model Checksums (Not Included in Bundle)

| Model | Role | Expected Checksum / Size |
| :--- | :--- | :--- |
| `Qwen4-35B-A3B-NVFP4` | Main model (11 safetensors shards) | `~44 GiB` |
| `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | Draft model (`v0.10.0` recommended) | `754 MiB`; `model.safetensors` SHA256:<br>`c2f9f5cf51477acd210f79da64de2cba8053b784979bc8e3d4995cefc96e8b39` |
