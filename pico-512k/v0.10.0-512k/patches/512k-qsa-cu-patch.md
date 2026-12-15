# 512K Context Patch for `src/kernels/qsa.cu` (`v0.10.0-512k`)

Upstream `tu95/pico-thor-qwen4` `v0.10.0` defaults `src/kernels/qsa.cu` indexer limits to `65536` groups (`262,144` tokens / `256K`). Three edits unlock `524,288` tokens (`512K`, `131,072` compressed groups):

## 1. Line 6370 — Auto Indexer Mode Fallback Above 256K
Avoid 16-bit group ID packing overflow in Mode 7 when `max_groups > 65536`:

```cpp
const int idx_mode = (idx_mode_env < 0) ? ((max_groups > 2048 && max_groups <= 65536) ? 7 : 6) : idx_mode_env;
```

## 2. Line 18848 — QSA Indexer Score Slot Buffer (`256K -> 512K`)
```cpp
constexpr size_t kQsaIdxScoreSlotFloats = (size_t)kDfBlock * 131072ull; // 4 MiB/slot (supports up to max_ctx=524288 -> 131072 groups)
```

## 3. Line 19654 — QSA Tree Verification Score Slot Buffer (`256K -> 512K`)
```cpp
constexpr size_t kQsaTreeScoreSlotFloats = (size_t)kMaxTreeNodes * 131072ull; // 8 MiB/slot (supports up to max_ctx=524288 -> 131072 groups)
```
