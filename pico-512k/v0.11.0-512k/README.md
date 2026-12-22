# `pico-qwen4 v0.11.0-512k` (`2×512K` + `max_tokens=32768`)

基于上游 [`tu95/pico-thor` `v0.11.0`](https://github.com/tu95/pico-thor/releases/tag/v0.11.0)（commit `6e32cf7`）构建，面向 **64 GB NVIDIA DRIVE / Jetson Thor (`sm_110a`, CUDA 13)** 的 `Qwen4-35B-A3B-NVFP4` 超长上下文社区分享版。

---

## 一、相对上游 `v0.11.0` 的改动说明（仅 3 个文件，6 处修改）

本分支不对 `pico-qwen4` 核心算子与量化逻辑做任何破坏性改动，保持 **100% BIT-EXACT 逐位一致**，仅解决以下两个实际生产痛点：

1. **突破 `262,144` 上限，支持 `2×512K`（`524,288`）上下文**（[`src/kernels/qsa.cu`](source/src/kernels/qsa.cu)）：
   - `idx_mode` 自动选择逻辑从 `(max_groups > 2048) ? 7 : 6` 改为 `(max_groups > 2048 && max_groups <= 65536) ? 7 : 6`：当单槽上下文超过 `256K`（`>65536` groups）时自动回退 **Mode 6**（Lazy Survivor Buffering），避免 Mode 7 的 `(key<<16)|g_abs` 发生 16-bit group ID 溢出。
   - 将 `kQsaIdxScoreSlotFloats` 与 `kQsaTreeScoreSlotFloats` 由 `65536` 组扩充至 `131072` 组（对应 `max_ctx = 524,288`），防止多并发及投机树验证越界。
2. **默认 `max_tokens` 由 `4096` 提升至 `32768`**（[`src/http/engine_bridge.hpp`](source/src/http/engine_bridge.hpp)、[`src/http/http_server.cpp`](source/src/http/http_server.cpp)）：
   - 适配 `Qwen4` 深度推理（`effort=high`，思考预算 `16384`）场景，避免长思考 + 长代码输出在未显式传 `max_tokens` 时于 `4096` 截断；影响范围涵盖 `GenRequest::max_tokens` 及 `/v1/chat/completions`、`/v1/messages`、`/v1/responses`。

> 补丁文件已单独导出至 `patches/`：
> - `patches/pico-qwen4-v0.11.0-2x512k-maxtok32768.patch`（完整 3 文件 6 行补丁）
> - `patches/qsa-512k-only.patch`（仅 3 行 `512K` 补丁，保留上游默认 `max_tokens=4096`）

---

## 二、编译与部署要求（64 GB Thor `sm_110a`）

### 1. 编译方式

```bash
cd source
make qwen4 -j$(nproc)
# 宿主单测验证
make test-antiloop test-spec-tree
```

交叉编译产物 `build/pico-qwen4` 验证环境：`nvcc 13.5.79` + `aarch64-linux-gnu-g++`（`sm_110a`）。

### 2. 关键运行参数与环境红线

- **大页内存池**：`PICO_HUGEPAGES=23552`（`46.00 GiB`），在此配置下 `2×512K`（`--kv-ram-cache-gb 6`）占用：
  - `slots = 11.60 GiB`、`l2_ram = 6.00 GiB`、`GPU free = 3.91 / 46.00 GiB`（与 `v0.9.0` / `v0.10.0` 显存占用完全一致，不压榨 Host OS 内存）。
- **必须显式设置 `PICO_HC4_L2_PIN=0`**：
  - 上游源码默认 `PICO_HC4_L2_PIN=5`（开启 18 MiB L2 持久化窗口），在 DRIVE OS 内核 `6.1.119-rt45-prod-rt-tegra` 上实测会导致冷 Prefill 速度暴跌 **58%–59%**（如 `32K` 从 `8,756.6` 降至 `3,569.1 tok/s`）。部署 `systemd` 或启动脚本务必加上 `export PICO_HC4_L2_PIN=0`。
- **推荐启动脚本**：见 [`scripts/serve-qwen4-2x512k.example.sh`](scripts/serve-qwen4-2x512k.example.sh)。

---

## 三、Thor 64GB 同机实测数据（`v0.9.0` / `v0.10.0` / `v0.11.0` 并列对比）

> 统一测试规格：`2×512K`、`dense=fp8`、`kv=fp8`、`--kv-ram-cache-gb 6`、`PICO_HUGEPAGES=23552`、`PICO_HC4_L2_PIN=0`。  
> 说明：`v0.9.0-512k` 使用 `RadixArk/Qwen4-35B-A3B-Dflash2`；`v0.10.0-512k` 与 `v0.11.0-512k` 使用 `DFlash2-Agent`（`temp=0.3`, `effort=high`）。`—` 表示当期未测该专项。

| 测试场景 | `v0.9.0-512k` (`RadixArk`) | `v0.10.0-512k` (`DFlash2-Agent`) | `v0.11.0-512k` (`DFlash2-Agent`) |
| :--- | :---: | :---: | :---: |
| **`4K code` 1路 (`T=0, off`)** | `249.9 tok/s` (`AL 6.92`) | `308.2–310.6 tok/s` (`AL 8.83`) | **`260.3 tok/s`** (`TTFT 63ms, AL 7.53`) |
| **`4K code` 2路 (`T=0, off`)** | `374.3 agg` (`190.5`/路) | `397.8–401.2 agg` (`210.2–212.0`/路) | **`360.2 agg`** (`183.4`/路, `AL 6.56`) |
| **`4K structured` 1路 / 2路 (`T=0, off`)** | `—` | `332.8` / `327.8 agg` | **`311.9`** / **`544.1 agg`** (`AL 7.70`) |
| **`4K json` 1路 / 2路 (`T=0, off`)** | `—` | `187.7` / `336.3 agg` | **`224.6`** (`AL 6.02`) / `286.6 agg` |
| **`4K prose` 1路 / 2路 (`T=0, off`)** | `—` | `153.3` / `218.0 agg` | `144.0` (`AL 3.68`) / `212.4 agg` |
| **`4K code` 1路 / 2路 (`T=0.3, high`)** | `147.8` / `201.9 agg` | `104.8` / `219.0 agg` | **`214.2`** (`AL 5.95`) / `213.5 agg` |
| **`~300K (291K)` `code` 1路 (`T=0, off`)** | `238.4 tok/s` (`AL 7.11`) | **`262.9 tok/s`** (`AL 8.53`) | **`236.6 tok/s`** (`TTFT 52ms, AL 7.53`) |
| **冷 Prefill `8K` / `32K`** | `8,446.4` / `8,753.2 tok/s` | `8,144.1` / `8,756.6 tok/s` | **`8,353.6`** / **`8,706.3 tok/s`** |
| **冷 Prefill `128K` / `256K`** | `8,144.6` / `7,783.2 tok/s` | `8,169.1` / `7,831.8 tok/s` | **`8,157.8`** / **`7,806.8 tok/s`** |
| **冷 Prefill `480K–500K`** | `6,339.0 tok/s` (`485,701 tok`) | `6,351.4 tok/s` (`500,574 tok`) | **`6,360.1 tok/s`** (`477,472 tok`) |

---

## 四、致谢

核心推理引擎与 CUDA 核函数源自 [`tu95/pico-thor`](https://github.com/tu95/pico-thor)，遵循原仓库开源协议（见 [`source/LICENSE`](source/LICENSE) 与 [`source/THIRD_PARTY_LICENSES`](source/THIRD_PARTY_LICENSES)）。
