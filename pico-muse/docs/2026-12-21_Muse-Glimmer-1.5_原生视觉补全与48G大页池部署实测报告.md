# Thor Muse-Glimmer-1.5-30B-NVFP4 原生视觉补全与 48G 大页池部署实测报告

- **日期**：2026-12-21
- **目标节点**：`Thor05`（``，64 GB DRIVE Thor / `sm_110` Blackwell）
- **部署目录**：`<board-data>/pico-muse-v0.11.0-1m-cu1351/`（systemd unit: `thor05-muse-30b-v0110-cu1351.service`，监听 `:8080`）
- **产物二进制**：`build/pico-muse`（SHA256 `246007913846b9d6088b307fba163e4b7201cbd78bc1ec83fbb26a94e944677c`）

---

## 一、背景与关键发现

1. **权重原生自带完整视觉塔**：检查本地及 NAS 中的 `Muse-Glimmer-1.5-30B-NVFP4` safetensors 后确认，其内部已包含完整 **1,159 个视觉张量（约 1.612 GiB）**，仅 `pico-thor v0.11.0` 上游未实现 Muse ViT 加载与前向推理代码。
2. **显存与内存配比（48 GiB 大页池 + 10 GiB Swap）**：
   - 将 `Thor05` 2 MiB 大页池由 `23552`（46 GiB）调整为 **`24576`（48.00 GiB）**（`/etc/sysctl.d/99-zz-hugepages.conf`、`prestart-thor05.sh` 及 systemd unit 同步更新）；
   - 新建 **`10 GiB` Swap 文件** `<board-data>/swap/swapfile`（OS `free -h` 显示 `9Gi`），并持久化到 `<board-data>/restore_overlay.sh` 防止重启丢失。
   - **比同机额外部署 Qwen3-VL-8B 更省内存/显存**：无需加载第二套独立 8B LLM+Tokenizer+KV 缓存，原生复用当前 `Muse-Glimmer-1.5` 主干与 `1×1M` 全 BF16 KV；启用全部视觉模块后 GPU 总占用仅从 `41.10 GiB` 增至 **`43.67 / 48.00 GiB`**（仍留 **`4.35 GiB` GPU 余量**，Host 可用内存 `7.8 GiB`，Swap 仅用 `5.2 MiB`）。

---

## 二、Muse-Glimmer-1.5 原生视觉编码器架构与工程实现

源码在 `ai01`（`/workspace/cu135u1/build/pico-thor-0.11.0-512k/`）实现并交叉编译：

| 模块 | 新增 / 修改文件 | 关键实现与精度对齐细节 |
| :--- | :--- | :--- |
| **图像预处理** | `muse/vision_prep.hpp`<br>`muse/vision_prep.cpp` | `stb_image` 解码（支持 PNG/JPEG/BMP/GIF/TGA 及 `data:` base64/`http://`），EXIF 方向校正、透明通道白底合成、高宽比保持缩放（`factor=28`, 最多 `4096` 融合 token / `16384` patch）、双胞胎时间维复制 `dt=2` (`1176` 维 BF16)、LRU 缓存及内容哈希 `content_hash` |
| **视觉权重加载** | `muse/common.cuh`<br>`muse/weights.cuh/.cu`<br>`muse/kernels.cuh/.cu` | 新增 `Mxfp8Mat`（`F8_E4M3` + `U8` E8M0 `weight_scale_inv` 每 32 列块缩放）、`MuseVisionWeights`：加载 50 层 ViT-G/14（`attn.{q,k,v,proj}` 与 `mlp.fc2` 为 **MXFP8**，`mlp.fc1` 为 **NVFP4**，`norm1/2`、`ln_pre/post`、`patch_emb`、`pos_emb`、`vision_adapter.fc1/fc2`、`vision_projection` 为 **BF16**）与缩放 GEMM `bf16_linear_alpha` |
| **ViT-G/14 + 投影内核** | `muse/vision.cuh`<br>`muse/vision.cu` | 预分配 `448.44 MiB` 复用工作区（零单请求 `cudaMalloc` 峰值爆炸）；`use_ij_pos_encoding=true` 双线性位置插值 + `ln_pre` + 窗口重排单核融合；50 层（`3,7,...,47,49` 共 13 层全局注意力 + 37 层 `32×32` 窗口注意力）共用 `cublasGemmStridedBatchedEx` 分段 Tensor Core 注意力（64 MiB S/P 分块预算）与 NeoX 2D RoPE（1-indexed `(col+1, row+1)`）；2×2 通道外层 Pixel Shuffle (`[N,1536]->[M,6144]`) → `fc1` → 精确 `gelu_erf` → `fc2` → `vision_projection [4096->6656]` → 无权重 `perception_emb_norm`（RMSNorm `eps=1e-5`） |
| **推理引擎与接口接入** | `muse/chat_template.hpp`<br>`muse/engine.cuh/.cu`<br>`muse/main.cu` | `<\|patch\|>` 自动按位置展开为 `<\|image_start\|>(200080) + N*<\|patch\|>(200092) + <\|image_end\|>(200081)`；视觉向量按 chunk 注入 `x_res` 并经 `layers[0].input_layernorm`；**前缀缓存增加 `(token_offset, merged_tokens, content_hash)` 校验**防止同分辨率不同图串缓存；同时支持 OpenAI `/v1/chat/completions`（`image_url`/`input_image`）、Anthropic `/v1/messages`（`image` block）、`/v1/messages/count_tokens` 与 `--test-vision` |
| **单测覆盖** | `tests/test_muse.cpp`<br>`Makefile` | 新增尺寸保持与多模态占位符采集断言 |

---

## 三、全链路验证与实测数据

### 1. 宿主端单测 & Blackwell `sm_110` 内核自检

- **宿主端 ASan+UBSan 单测**（`make CXX=g++ test-muse`）：**`22,793,604` 项断言全部通过**。
- **Thor05 CUDA 内核数值等价性自检**（`./build/pico-muse --test-vision`，与 CPU FP64/FP32 基准比对）：
  - `[1] MXFP8 dequant max_err` = **`0.000000`**
  - `[2] Bilinear ij pos_emb + ln_pre + winperm max_err` = **`0.003905`**
  - `[3] NeoX 2D RoPE + Segmented Attn max_err` = **`0.001086`**
  - `[4] Pixel Shuffle channel-outer + GeLU-erf max_err` = **`0.001943`**

### 2. 服务启动与内存 / 显存状态

`/health` 与 systemd 日志实测：
- `Loaded target (52L NVFP4 text)`：`15.80 GiB`（13.26s）
- `Loaded DFlash-2 (5L NVFP4)`：`1.74 GiB`（1.23s）
- `Loaded ViT-G/14 Vision (50L MXFP8+NVFP4 + Adapter + Proj)`：**`1.61 GiB`**（1.30s）
- `MuseVision` 复用工作区：**`448.44 MiB`**
- `Ready!`: `max_ctx=1048576`（`1×1M` BF16 KV `13.19 GiB`）, `vision=ON`, `dflash=ON`, `ddtree=ON(maxN=48,suffix=1,dyn=1)`, `abliteration (rmean28_s1.0, alpha=1.00)`
- **GPU 显存（`/health`）**：**`43.67 / 48.00 GiB`**（`GPU free=4.35 GiB`）；**Host**：`HugePages_Total=24576`, `HugePages_Free=2218`, `Swap 5.2 MiB / 9 GiB`, `available 7.8 GiB`。

### 3. 真实图像端到端实测（`Thor05 :8080`）

| 测试场景 | 输入规格 / Token | 端到端耗时 | Prefill / Decode 性能 | 识别准确率与结果 |
| :--- | :--- | :--- | :--- | :--- |
| **OpenAI `/v1/chat/completions` 多形状+OCR** | `672×448` PNG (`data:image/png;base64`), `in=561`, `out=158` | `1.75s` | `pf=357.2ms`, `dec=131.8 t/s`, `AL=10.53` | **100% 准确**：正确列出 `1. Red square / 2. Green circle / 3. Blue triangle` 并准确转录 `THOR05 VISION 48G`、`CODE: MUSE-8842` |
| **Anthropic `/v1/messages` 看图** | `672×448` PNG (`type=image` base64), `in=553`, `out=51` | `0.87s` | 同服务实测并发链路 | **100% 准确**：回答 `MUSE-8842` |
| **高分辨率跨 12 窗口图 (`1568×1120`)** | `112×80=8960` patches (`2240` 视觉 token, `4×3` 窗口), `in=2408`, `out=90` | `4.26s` | `pf=955.9ms`, `dec=96.1 t/s`, `AL=8.18` | **100% 准确**：转录 `HI-RES MULTI-WIN 7749`；`/v1/messages/count_tokens` 估算 `2408`（**误差为 0**） |
| **同尺寸异图前缀缓存隔离** | 两张同为 `672×448` 的 `ALPHA-1111` 与 `BETA-3141` | `~0.9s` | `pf=352~354ms`, `dec=89 t/s` | 未复用旧图缓存，第二张准确读出 `BETA-3141` |
| **多轮图文对话前缀缓存命中** | Turn 1 (`in=546`) → Turn 2 追问图形 (`in=694`) | `—` | **`cached_tokens=680`（98.0% 命中）** | Turn 1 准确答 `CODE: MUSE-8842`，Turn 2 直接复用图像 KV 准确列出 3 个彩色几何图形 |
| **纯文本回归验证** | `17 * 23`, `in=166`, `out=38` | `0.51s` | `pf=103.9ms`, `dec=91.8 t/s`, `AL=7.60` | 准确输出 `391` |

---

## 四、现场状态保留声明

- `Thor05` 已保持 `thor05-muse-30b-v0110-cu1351.service` 运行在 `48G` 大页池 + `10G` Swap + `Muse-Glimmer-1.5-30B-NVFP4`（`vision=ON` + `1M BF16 KV` + `DFlash-2` + `52L abliteration`），原有二进制备份于 `<board-data>/pico-muse-v0.11.0-1m-cu1351/build/pico-muse.bak_text`，H3 权重路径（`<board-data>/tela`、`<board-map>/tela/models`、`<board-hdmap>/heretic-te`）完整保留。
