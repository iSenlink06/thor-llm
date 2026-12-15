# PROVENANCE — pico-qwen4 v0.10.0-512k

## 1. Build & Binary Provenance

| Artifact | Details | Checksum / Size |
| :--- | :--- | :--- |
| `bin/pico-qwen4.512k` | Built from `tu95/pico-thor-qwen4` `v0.10.0` + 3-line 512K `qsa.cu` patch via CUDA 13.5u1 cross-toolchain targeting `sm_110a` (DRIVE Thor) | `29,921,560` bytes<br>SHA256: `1bfb656dcc0b96d4cd614ec88f79c0eb68721a3626546fcebb4e1a0f71cb1cd9` |
| `source/pico-v0.10.0-512k-src.tar.gz` | Complete patched `v0.10.0-512k` source tree (`src/`, `tests/`, `scripts/`, `web/`, `Makefile`; excludes `.o` and binaries) | See `pico-v0.10.0-512k-src.tar.gz.sha256` |
| `docs/build-v0100-512k.log` | Sanitized cross-compilation build log | See `SHA256SUMS.txt` |

## 2. 512K Patch Summary (`src/kernels/qsa.cu`)

Upstream `v0.10.0` enforces a `65536`-group (`256K`) cap in `src/kernels/qsa.cu`. Three lines were patched to enable `524288` (`512K`) context:

1. **`L6370`**: Restrict Mode 7 indexer path to `2048 < max_groups <= 65536`; fall back to Mode 6 above 256K to avoid 16-bit group ID packing overflow.
2. **`L18848`**: Expand `kQsaIdxScoreSlotFloats` from `kDfBlock * 65536ull` to `kDfBlock * 131072ull` (`4 MiB/slot`).
3. **`L19654`**: Expand `kQsaTreeScoreSlotFloats` from `kMaxTreeNodes * 65536ull` to `kMaxTreeNodes * 131072ull` (`8 MiB/slot`).

## 3. Verification Matrix

- **Host unit tests**: `test_spec_tree` `3/3 PASS`, `test_antiloop` `38/38 PASS`
- **Target device self-tests**: `--test-kernels` `79/79 PASS`, `--test-parity` `100% BIT-EXACT (3/3)` (verified both without LoRA and with 26-layer rank-2 LoRA)
- **500K needle-in-a-haystack (`500,574 tok`)**: Exact target hit (`6,351.4 tok/s`, `TTFT=78.813s`)

## 4. Reference Model Checksums (Not Included in Bundle)

| Model | Role | Expected Checksum / Size |
| :--- | :--- | :--- |
| `Qwen4-35B-A3B-NVFP4` | Main model (11 safetensors shards) | `~44 GiB` |
| `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | Draft model (`v0.10.0` recommended) | `754 MiB`; `model.safetensors` SHA256:<br>`c2f9f5cf51477acd210f79da64de2cba8053b784979bc8e3d4995cefc96e8b39` |
