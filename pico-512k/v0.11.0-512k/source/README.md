![pico-thor banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> ·
  <a href="README.en.md">English</a> ·
  <a href="DEPLOY_AGENT.md">Agent 全自动部署手册</a> ·
  <a href="https://github.com/tu95/pico-thor/releases">Releases (`v0.11.0`)</a>
</p>

# pico-thor

面向 **NVIDIA DRIVE Thor / Jetson Thor**（Blackwell `sm_110a`，64 GiB 统一内存）从零手写的纯 CUDA C++20 / PTX 双引擎单二进制推理与生产级 HTTP 服务。**零 PyTorch、零 Python 运行时依赖、免刷机免装系统驱动**，直接加载原始 Hugging Face Safetensors，在同一仓库内原生提供两套旗舰大模型跑法：

1. **`Qwen4-35B-A3B-NVFP4`（`build/pico-qwen4` · `./serve-qwen4.sh`）**：`256E top-8` 混合专家（3B 激活）+ `QSA` 稀疏注意力 + `GDN` 线性注意力 + `HC4` 超连接 + **原生 BF16 27L ViT 多模态视觉** + `DFlash2-Agent + Pairwise-DDTree + 在线后缀自动机`，支持 `4×`～`8×262K` 连续批处理、可选 `OpenUncensored` 正交消融 LoRA（`416 KiB` 显存）、零写盘 L2 GPU-RAM 前缀缓存与内置纯 GPU Web 监控/并发测速台。
2. **`Muse-Glimmer-1.5-30B-NVFP4`（`build/pico-muse` · `./serve-muse.sh`）**：Meta 52 层全稠密（30B 全激活，`39` 层 SWA-2048 + `13` 层 Full GQA-16 + Sandwich RMSNorm + Gated Attention）+ **`1M（1,048,576）` 100% BF16 KV 缓存** + `Wave-5b tcgen05` 预填充（`o_proj` 达硅片峰值 **`99.44%`**）+ `5L DFlash-2 + 0-Bit Pairwise-DDTree + 在线后缀自动机`（`B=16/32/48` 动态 CUDA Graph）+ **免 LoRA 原生融合 `OpenUncensored` 52 层残差正交消融（`abliteration_edit.safetensors`）** + 原生 `<atem:function_calls>` 并行多工具调用。

两套引擎全程严守 **在各自官方 NVFP4 权重基础上一点精度都不降**（100% 贪心逐位一致 `0.000000`），Release `v0.11.0` 同时内置 **`pico-qwen4` 与 `pico-muse` 双预编译 `sm_110a` 二进制 + 用户态 CUDA 13.5.1 运行时**，哪怕没有 `g++` / `nvcc` 的原厂 CUDA 12.x 车机也能免编译一键启动，并同时原生暴露 **OpenAI Chat / Completions** 与 **Anthropic Claude Code `/v1/messages`** 全协议接口。

| 引擎目标 | 模型架构与原生精度 | 单卡 Thor 上下文与显存占用 | 实测冷 Prefill 速度 | 实测 Decode / Agent 吞吐 |
| :--- | :--- | :--- | :--- | :--- |
| **`pico-qwen4`**<br>(`src/`) | **Qwen4-35B-A3B-NVFP4** (MoE 3B act)<br>FP8 Dense/KV · BF16 QSA · 27L BF16 ViT | **`4×262K`** (`36.9G`) / **`6×262K`** (`42.6G`)<br>可选 `L2` 显存前缀缓存 + `27L` 视觉 | **`8,966 → 8,089 tok/s`**<br>`24K → 256K`（256K 仅 `32.16s`） | **`417.9 tok/s`** 单流代码编辑 · **`213.9`** 工具调用<br>**`561.2 tok/s`** 6 路 Agent · **`675.4`** 6 路 JSON |
| **`pico-muse`**<br>(`muse/`) | **Muse-Glimmer-1.5-30B-NVFP4** (30B Dense)<br>W4A16 Attn · W4A4 MLP · **100% BF16 KV** | **`1×1M (1,048,576)`** (`41.10 / 48.57G`)<br>含 `13.19G` BF16 KV + `8.79G` BF16 预填充缓存 | **`3,668 → 2,207 tok/s`**<br>`1K → 64K`（热前缀缓存 `>50,000+ tok/s`） | **裸解码 `16.24`（`96.2%` 带宽）→ 树投机 `53–111`**<br>多轮 Agent / 工具调用流 **`133–165+ tok/s`** (`AL 12.7`) |

---

## 一句话交给你的 Coding Agent 全自动部署（免刷机 · 免编译开箱即用）

如果你手上有一台 NVIDIA DRIVE Thor / Jetson Thor（含原厂 CUDA 12.x 车机），直接把下面对应模型的一段话复制给你的 **Claude Code / Codex / OpenClaw / Cursor / OpenCode / Pi**，你的 Agent 读完 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md) 就会自动把环境、权重、消融、HugePages、`systemd` 服务与协议自检全部一次办妥：

### 方案 A：让你的 Agent 全自动部署 `Muse-Glimmer-1.5-30B`（`1M` 全 BF16 上下文 + 免 LoRA 消融）

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md 中的「Track B — Muse-Glimmer-1.5-30B」步骤，在这台 NVIDIA DRIVE Thor 上全自动部署并验收 pico-muse：先屏蔽原厂自动清理分区的守护服务，拉取 Release v0.11.0 免编译用户态 CUDA 13.5.1 运行时与预编译 pico-muse 二进制，直连或经 hf-mirror.com（禁用代理）下载 meta-models/Muse-Glimmer-1.5-30B-NVFP4 主模型、meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant DFlash-2 草稿模型以及 OpenUncensored 的单文件 abliteration_edit.safetensors（6.7MB 免 LoRA 52L 正交消融权重），按 1×1M（1048576）全 BF16 KV 档配置 HugePages（24870 页）并安装启动 muse.service，最后实测验证 /health、OpenAI 工具调用、Anthropic /v1/messages 与推理速度并向我汇报接入配置。
```

### 方案 B：让你的 Agent 全自动部署 `Qwen4-35B-A3B`（多并发 `262K` + 原生视觉 + Web 控制台）

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor/main/DEPLOY_AGENT.md 中的「Track A — Qwen4-35B-A3B」步骤，在这台 NVIDIA DRIVE Thor 上全自动部署并验收 pico-qwen4：先屏蔽原厂自动清理分区的守护服务，拉取 Release v0.11.0 免编译用户态 CUDA 13.5.1 运行时与预编译 pico-qwen4 二进制，直连或经 hf-mirror.com（禁用代理）下载 RadixArk/Qwen4-35B-A3B-NVFP4 主模型、dari-ai/Qwen4-35B-A3B-DFlash2-Agent 草稿模型（如我需要无审查消融版则一并拉取 OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA），默认按 4×262K 甜点档（或我指定的 6×262K / 8×262K）配置 HugePages 并安装启动 qwen4.service，验证 http://<本机IP>:8000/ 面板、/v1/messages 与实测速度后向我汇报。
```

---

## 全部模型、投机草稿与消融权重官方下载地址总表（实测 `HTTP 200`）

> **下载铁律**：下载大权重前请先清空代理环境变量（`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY` 并加 `--noproxy '*'`），国内网络建议设置 `export HF_ENDPOINT="https://hf-mirror.com"` 跑满带宽。

| 所属方案 | 权重角色 | 是否必装 | 体积 / 显存开销 | Hugging Face 官方地址 | 国内镜像地址 (`hf-mirror.com`) | 对应启动参数 / 环境变量 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Muse 1.5** | **30B NVFP4 主模型** | **必装** | `~15.8 GB` 磁盘 | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `--model` / `PICO_MUSE_MODEL_DIR` |
| **Muse 1.5** | **5L DFlash-2 投机草稿** | **强烈推荐** (`3.8×–10×` 零损提速) | `~1.74 GB` 磁盘 | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | `https://hf-mirror.com/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `--dflash2` / `PICO_MUSE_DFLASH2_DIR` |
| **Muse 1.5** | **52L 免 LoRA 正交消融张量** | **可选推荐** (`99%→5%` 拒答，`MMLU` 零损) | **单文件 `6.7 MB`** / **`2.64 MiB` 显存** | [`OpenUncensored/.../abliteration_edit.safetensors`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors)<br>*(仅下该 6.7MB 单文件，勿拉整仓 60GB BF16！)* | `https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors` | `--subspace` / `PICO_MUSE_SUBSPACE` |
| **Qwen4** | **35B-A3B NVFP4 主模型** | **必装** | `~23 GB` 磁盘 | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-NVFP4` | `--model` / `PICO_MODEL_DIR` |
| **Qwen4** | **DFlash2-Agent v3 草稿** | **强烈推荐** (`+115%` Agent 提速) | `~754 MB` 磁盘 | [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) | `https://hf-mirror.com/dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | `--dflash2` / `PICO_DFLASH2_DIR` |
| **Qwen4** | **Rank-2 正交消融 LoRA** | **可选**（无审查版开启） | `138 MB` 磁盘 / **`416 KiB` 显存** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA) | `https://hf-mirror.com/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA` | `--lora` / `PICO_LORA_DIR` |

---

## 手动 3 步极速部署（两套模型完整命令）

### 第一步：拉取仓库 & 一键安装免编译 CUDA 13.5.1 运行时 + 双预编译二进制（`v0.11.0`）

```bash
git clone https://github.com/tu95/pico-thor.git && cd pico-thor

# 免刷机、免编译：自动下载并校验 ./cuda13/ 运行时 + 预编译好的 ./build/pico-qwen4 与 ./build/pico-muse！
./scripts/setup_cuda13_thor.sh

# （可选：仅当你需要修改 C++/CUDA 源码本地重编时，追加 --with-toolkit 拉取离线 nvcc 13.5 并执行 make -j1）
```

### 第二步（跑法 A）：启动 `Muse-Glimmer-1.5-30B`（`1M` 全 BF16 KV + 免 LoRA 正交消融）

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# 国内网络可取消下一行注释启用镜像加速：
# export HF_ENDPOINT="https://hf-mirror.com"

# 1. 下载 Meta 官方 NVFP4 主模型 + DFlash-2 草稿模型 + OpenUncensored 6.7MB 单文件消融张量
mkdir -p models/muse-glimmer-1.5
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4-assistant
curl --noproxy '*' -fSL \
  "${HF_ENDPOINT:-https://huggingface.co}/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main/abliteration_edit.safetensors" \
  -o models/muse-glimmer-1.5/abliteration_edit.safetensors

# 2. 一键配置 1M 上下文 HugePages（24870 页 = 48.57 GiB）并安装启动 muse.service（自动探测草稿与消融文件，并与 qwen4.service 自动互斥切换）
PICO_MUSE_ROOT="$PWD/models/muse-glimmer-1.5" \
PICO_EFFORT=low PICO_MAX_CONTEXT=1048576 PICO_HUGEPAGES=24870 \
./install_service.sh --muse
# （或前台手动启动：sudo PICO_HUGEPAGES=24870 ./ensure_hugepages.sh && ./serve-muse.sh）
```

### 第二步（跑法 B）：启动 `Qwen4-35B-A3B`（`4×`～`8×262K` 多并发 + 原生视觉 + Web 控制台）

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# export HF_ENDPOINT="https://hf-mirror.com"

# 1. 下载 NVFP4 主模型 + DFlash2-Agent 草稿 + 可选 OpenUncensored 正交消融 LoRA
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download dari-ai/Qwen4-35B-A3B-DFlash2-Agent --local-dir models/Qwen4-35B-A3B-DFlash2-Agent
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA

# 2. 零损内核自测 + 一键安装启动 qwen4.service（默认 4×262K 甜点档；若不启用消融 LoRA 可去掉 PICO_LORA_DIR）
./build/pico-qwen4 --test-kernels
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-DFlash2-Agent" \
PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh --qwen4
```

---

## 第三步：各类 Coding Agent 直连配置模板（`Muse-Glimmer-1.5` 与 `Qwen4` 通用）

`pico-muse`（模型 ID `muse-glimmer-1.5-30b`，`1048576` 上下文）与 `pico-qwen4`（模型 ID `qwen4-35b-a3b`，`262144` 上下文）在 `:8000` 端口**同时原生实现 OpenAI `/v1/chat/completions` 与 Anthropic Claude Code `/v1/messages` + `/v1/messages/count_tokens`**，无需任何第三方中转即可直连全主流 Agent：

### 1. Claude Code（零中转原生直连！）
```bash
# 直连 Muse-Glimmer-1.5-30B（1M 上下文）：
export ANTHROPIC_BASE_URL="http://<THOR_IP>:8000"
export ANTHROPIC_AUTH_TOKEN="pico-thor"
export ANTHROPIC_MODEL="muse-glimmer-1.5-30b"
export ANTHROPIC_SMALL_FAST_MODEL="muse-glimmer-1.5-30b"
claude

# 或直连 Qwen4-35B-A3B（262K 上下文 + 视觉）：把上面两个 MODEL 改为 "qwen4-35b-a3b" 即可
```

### 2. OpenAI Codex CLI（`~/.codex/config.toml`）
```toml
model = "muse-glimmer-1.5-30b" # 或 "qwen4-35b-a3b"
model_provider = "pico-thor"
model_reasoning_effort = "low" # 可选 "low" | "medium" | "high" | "xhigh"

[model_providers.pico-thor]
name = "pico-thor"
base_url = "http://<THOR_IP>:8000/v1"
env_key = "PICO_API_KEY"
wire_api = "chat"
```

### 3. Pi Coding Agent（`~/.pi/agent/models.json`）
```json
{
  "providers": {
    "pico-thor": {
      "baseUrl": "http://<THOR_IP>:8000/v1",
      "apiKey": "pico-thor",
      "api": "openai-completions",
      "models": [
        {
          "id": "muse-glimmer-1.5-30b",
          "name": "Muse Glimmer 1.5 30B (Thor 1M BF16)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 1048576,
          "maxTokens": 32768
        },
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4 35B A3B (Thor 262K + Vision)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 262144,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

### 4. OpenCode / Cursor / Cline / Roo Code & 动态消融 API 参数
- **Cursor / Cline / Roo Code**：选择 `OpenAI Compatible`，Base URL 填 `http://<THOR_IP>:8000/v1`，Model 填 `muse-glimmer-1.5-30b`（或 `qwen4-35b-a3b`）。
- **`pico-muse` 单请求动态消融开关（无需重启或重录 CUDA Graph）**：在请求 JSON 中传 `"ablate": false` 即可单次请求 100% 还原 Meta 原厂对齐权重，传 `"ablate": true`（默认）或 `"ablate_alpha": 1.0` 开启 `OpenUncensored` 52 层残差正交消融。

---

## 引擎二：`Muse-Glimmer-1.5-30B-NVFP4` 架构突破与 Thor `sm_110a` 实测性能

`pico-muse`（`muse/`）针对 Meta `Muse-Glimmer-1.5-30B-NVFP4`（52 层全稠密 30B，`hidden=5120`，`inter=17408`，GQA `32Q/2KV × head_dim=256`，`39` 层 SWA-2048 局部窗口 + `13` 层全局注意力，`o200k` 20 万词表）与 `5L DFlash-2` 草稿器做了全栈 `sm_110a` 原生 PTX 重构，**全核 `0` 寄存器溢出（`0 bytes spill stores/loads`）**：

1. **`1M（1,048,576）` 100% 无损 BF16 KV 池 + `8.79 GiB` 记忆化 BF16 Prefill 权重缓存**：利用 `39` 层 SWA 环形槽与 `13` 层全长 KV 精确布局，仅用 **`13.19 GiB`** 即可装下完整 **`1M` 上下文纯 BF16 KV**（零 FP8 KV 量化），同时常驻反量化 BF16 `qkvg_proj / o_proj / dflash` 预填充权重（总占用 `41.10 / 48.57 GiB`，余 `7.5 GiB`），使 `Wave-5b` `o_proj` 实测达 **`109.05 TFLOPS`（硅片 BF16 峰值的 `99.44%`）**、`mlp_down` 达 **`381.8 TFLOPS`（NVFP4 峰值 `87.0%`）**，冷 Prefill 提速 **`+60% ~ +82.5%`**。
2. **`0-Bit Pairwise-DDTree + 在线后缀自动机（SAM）` + 动态 `B=16/32/48` CUDA Graph**：GPU `11 µs` 算出 `15×16×16` DFlash-2 转移矩阵（`df_pw=10.99ms`，`tree16=64.85ms`），贪心输出与 `M=1` **100% 逐位一致**，多轮 Agent / 工具调用流冲上 **`133–165+ tok/s`（`AL 11.5–12.7`，真实 `158K` 超长会话验证 `91.8%` 缓存命中与 `132.3 tok/s` 工具流解码）**。
3. **免 LoRA、零权重修改的 `OpenUncensored` 52 层残差正交投影消融**：直接加载 `abliteration_edit.safetensors`（`rmean28_s1.0`，104 个单位向量，`2.64 MiB` 显存，官方评测拒答率 `99/100 → 5/100`、`MMLU 87.7% → 87.7%` 零损、`KL=0.017`），在 `post_attention_layernorm` 与 `post_feedforward_layernorm` **之前**直接寄存器内联融合。

### 1. `Muse-Glimmer-1.5-30B-NVFP4` 冷 Prefill 实测（`1K → 64K`，文首捞针 `7/7` 100% 命中）

| 上下文规模 | 实测 Prompt | Wave-4 基线 | **Wave-5b 实测（冷启动）** | **开启 52L 正交消融** | 冷 Prefill 提升 | 命中后长上下文 Decode | 捞针校验 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`1K`** | `1,021 tok` | `2,010 tok/s` | **`3,668 tok/s`** (`278.4 ms`) | **`3,626 tok/s`** | **`+82.5%`** | **`165.19 tok/s`** | HIT |
| **`2K`** | `1,922 tok` | — | **`3,281 tok/s`** (`585.8 ms`) | **`3,215 tok/s`** | — | **`131.11 tok/s`** | HIT |
| **`4K`** | `3,642 tok` | `2,014 tok/s` | **`3,224 tok/s`** (`1,129.6 ms`) | **`3,195 tok/s`** | **`+60.1%`** | **`88.85 tok/s`** | HIT |
| **`8K`** | `7,082 tok` | — | **`3,267 tok/s`** (`2,168.0 ms`) | **`3,241 tok/s`** | — | **`96.66 tok/s`** | HIT |
| **`16K`** | `13,982 tok` | `1,858 tok/s` | **`3,060 tok/s`** (`4,569.6 ms`) | **`3,033 tok/s`** | **`+64.7%`** | **`83.88 tok/s`** | HIT |
| **`32K`** | `27,782 tok` | `1,615 tok/s` | **`2,730 tok/s`** (`10,176.4 ms`) | **`2,712 tok/s`** | **`+69.0%`** | **`79.71 tok/s`** | HIT |
| **`64K`** | `55,382 tok` | `1,847 tok/s` | **`2,207 tok/s`** (`25,090.2 ms`) | **`2,195 tok/s`** | **`+19.5%`** (`-4.9s`) | **`~58–77 tok/s`** (`103K` 实测) | HIT |

### 2. `Muse-Glimmer-1.5-30B-NVFP4` 单流 Decode 与 Agent 工具调用实测（100% 贪心逐位一致）

| 测试工作负载（30B 全稠密 · 14-SM Thor-U） | 裸 `M=1` 解码 | 线性 `DFlash-2` | **`Pairwise-DDTree + SAM`** | 接受长度 (`AL`) | 较裸解码加速比 | 逐位一致性 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **裸单步带宽基准 / C++ Dijkstra 算法** | `16.24 tok/s` (`96.2%` BW) | `54.7 tok/s` | **`62.45 tok/s`** | `4.98` | **`3.86×`** | **100% BIT-EXACT** |
| **代码生成（Greedy `T=0` / 随机 `T=1.0`）** | `16.24 tok/s` | `42.5` / `50.0 tok/s` | **`53.33`** / **`63.30 tok/s`** | `4.39` / `5.33` | **`3.28×` / `3.90×`** | **100% BIT-EXACT** |
| **技术散文分析（Greedy `T=0`）** | `16.24 tok/s` | `32.0 tok/s` | **`38.17 tok/s`** | `3.12` | **`2.35×`** | **100% BIT-EXACT** |
| **结构化 JSON Schema 输出（Greedy `T=0`）** | `16.24 tok/s` | `91.2 tok/s` | **`111.45 tok/s`** | `9.38` | **`6.86×`** | **100% BIT-EXACT** |
| **深度推理模式（`reasoning_effort="high"`）** | `16.24 tok/s` | `65.8 tok/s` | **`79.63 tok/s`** | `6.64` | **`4.90×`** | **100% BIT-EXACT** |
| **Agent 多轮并行工具调用（Claude / Codex / Pi）** | `16.24 tok/s` | — | **`135.6 – 162.4 tok/s`** | **`11.0 – 12.7`** | **`8.3× – 10.0×`** | **全协议 HTTP 200** |

---

## 引擎一：`Qwen4-35B-A3B-NVFP4` 内置纯 GPU Web 控制台 & 实测性能

启动 `pico-qwen4` 后浏览器直接访问 `http://<thor-ip>:8000/`（与 API 共用 8000 端口，零额外进程，中/英切换，全尺寸响应式布局）：

![pico-thor Web Dashboard](assets/ui-dashboard.png)

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui-benchmark.png" alt="Built-in Benchmark Tab" />
      <p align="center"><b>一键测速台（快捷键 <code>B</code>）</b>：浏览器内直测 Decode 并发（<code>×1</code>～<code>×16</code>，支持 4 档思考强度）与 Prefill 冷启动（<code>4K</code>～<code>256K</code>）</p>
    </td>
    <td width="50%">
      <img src="assets/ui-monitor.png" alt="Request Monitor (/api-monitor)" />
      <p align="center"><b>请求抓包视图（<code>/api-monitor</code>）</b>：实时查看每条请求的输入、思考链、工具调用、回复与耗时明细</p>
    </td>
  </tr>
</table>

### 1. `Qwen4-35B-A3B` 零损草稿全栈提速（`DFlash2-Agent` + P1–P3）

| Thor `6×262K` 热态实测场景 | 原 `RadixArk` 草稿 | **`DFlash2-Agent` + P1–P3** | 提升 |
| --- | ---: | ---: | ---: |
| **单路 Agent 回合 / 工具调用（端到端 wall）** | `72.8` / `95.2 tok/s` | **`156.6`** / **`213.9 tok/s`** | **`+115.1%`** / **`+124.7%`** |
| **单路代码编辑（纯解码 / wall）** | `287.3` / `226.0 tok/s` | **`417.9`** / **`329.3 tok/s`** | **`+45.5%`** |
| **单路散文 / 中文问答 / 中文思考 / JSON** | `108.8` / `139.9` / `101.0` / `200.1` | **`153.6`** / **`158.8`** / **`149.3`** / **`231.8 tok/s`** | **`+13.5% ~ +47.8%`** |
| **单路随机 `T=1.0`（Agent / 代码编辑 / 散文）** | `96.6` / `165.3` / `101.2` | **`111.4`** / **`214.6`** / **`107.9 tok/s`** | **`+6.6% ~ +29.8%`** |
| **6 路并发（Agent wall / 代码 / 散文 / JSON）** | `271.3` / `317.2` / `334.2` / `636.5` | **`561.2`** / **`360.4`** / **`359.3`** / **`675.4 tok/s`** | **`+6.1% ~ +106.9%`** |

### 2. `Qwen4-35B-A3B` 高并发多路、多模态视觉与全长度 `24K → 256K` 冷 Prefill

![pico-thor benchmark overview](assets/benchmarks.png)

| 测试场景（Thor `6×262K` + FP8 DFlash2 + DDTree + 27L BF16 ViT） | 关闭思考（`t=0`） | 开启思考（`t=0`） | 生产随机（`temp=1.0`） |
| --- | ---: | ---: | ---: |
| **单流 Code / 散文 / JSON** | **`175.8`** / **`92.6`** / **`199.4`** `tok/s` | **`158.8`** / **`104.2`** / **`237.1`** `tok/s` | **`160.6`** / **`90.6`** / **`229.3`** `tok/s` |
| **2 路 / 4 路 / 6 路纯 Code 聚合** | **`242.7`** / **`336.7`** / **`414.7`** `tok/s` | — / **`252.9`** / **`315.7`** `tok/s` | 4 路 **`253.7`** / 6 路 **`313.0`** `tok/s` |
| **4 / 6 路多轮 Pi Agent**（`26K` ctx + 6 工具，`99.76%` 缓存） | **`397.4`**（`97.7`/路）/ **`489.5`**（`81.3`/路） | TTFT **`0.15s / 0.17s`** | 6 路 `T=1.0` **`429.6`** · 工具 `100%` 命中 |
| **`2 × 146K` 同步双并发（Code / 长文）** | **`203.3 agg`**（`87.8 + 115.5`）/ **`106.1 agg`** | 冷装载 **`8,505 tok/s` (`17.2s`)** | 146K 下突破 200+ tok/s |
| **原生多模态视觉（`banner.png` / `benchmarks.png`）** | TTFT **`2.69s`** / **`12.66s`** | Decode **`200.9`** / **`153.5 tok/s`** | BF16 27L ViT (`852 MiB`) |
| **冷 Prefill `24K / 34K / 136K / 205K / 256K`（10/10 捞针全中）** | **`8,966 / 8,865 / 8,488 / 8,297 / 8,089 tok/s`** | `256K` 冷 TTFT **`32.16 s`** | `256K` Decode **`109.3 tok/s`** |

---

## 技术细节（点击展开）

<details>
<summary><b>⚙️ Thor HugePages 统一内存档位表（Qwen4 1×～8×262K & Muse 1×1M）</b></summary>

| 引擎与挡位 | 并发 × 上下文 | `vm.nr_hugepages` | GPU 分区 | 引擎 GPU 占用 | GPU 安全余量 | 说明 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen4 轻量单路** | `1 × 262K` | `16384` | `32.00 GiB` | `~27.5 GiB` | `~4.5 GiB` | `2 Tip + 4 Anchor` |
| **Qwen4 推荐甜点（默认）** | **`4 × 262K`** | **`21760`** | **`42.50 GiB`** | `~36.9 GiB` | **`~5.6 GiB`** | 兼顾高单流速度与充裕主机内存 |
| **Qwen4 多 Agent 推荐** | **`6 × 262K`** | **`24576`** | **`48.00 GiB`** | **`42.56 GiB`** | **`5.44 GiB`** | 可选 `--kv-ram-cache-gb 3.0` 零写盘 L2 缓存 |
| **Qwen4 满载极限** | `8 × 262K` | `24576` | `48.00 GiB` | `47.41 GiB` | `0.59 GiB` | 总池 `2.1M` tokens |
| **Muse 满血百万上下文（默认）** | **`1 × 1M (1,048,576)`** | **`24870`** | **`48.57 GiB`** | **`41.10 GiB`** | **`7.48 GiB`** | **100% BF16 KV (`13.19G`)** + `8.79G` BF16 预填充缓存 |
| **Muse 轻量档** | `1 × 262K` | `18432` | `36.00 GiB` | `31.30 GiB` | `4.70 GiB` | 100% BF16 KV (`3.39G`) + `8.79G` BF16 预填充缓存 |

</details>

<details>
<summary><b>📁 仓库目录结构（双引擎单仓库）</b></summary>

```text
pico-thor/
├── DEPLOY_AGENT.md            # 新机免刷机免编译全自动部署、双模型切换与客户端配置手册（Qwen4 & Muse）
├── Makefile                   # sm_110a 双目标构建（make 一键编译 build/pico-qwen4 与 build/pico-muse）
├── serve-qwen4.sh             # Qwen4-35B-A3B 一键启动脚本
├── serve-muse.sh              # Muse-Glimmer-1.5-30B 1M 上下文一键启动脚本
├── install_service.sh         # 双引擎 systemd 服务安装器（--qwen4 / --muse，自动互斥防显存冲突）
├── ensure_hugepages.sh        # DRIVE OS HugePages 与分区自动清理守护屏蔽脚本
├── src/                       # 引擎一：Qwen4-35B-A3B-NVFP4 + DFlash2-Agent + 27L ViT + HTTP/WebUI
├── muse/                      # 引擎二：Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 + 1M BF16 KV + 原生双协议
├── web/                       # 内置零构建纯 GPU 监控面板、/api-monitor 与一键测速台
├── scripts/                   # setup_cuda13_thor.sh（v0.11.0 免编译双引擎安装器）与 thor_bench.py
└── tests/                     # test_antiloop / test_spec_tree / test_muse (2279 万项 ASan+UBSan 断言) / test_sglang_api.py
```

</details>

---

## 致谢与协议

- 特别致谢 [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) 的纯 CUDA 零框架设计理念；感谢 [`RadixArk`](https://huggingface.co/RadixArk)、[`dari-ai`](https://huggingface.co/dari-ai)、[`meta-models`](https://huggingface.co/meta-models) 与 [`OpenUncensored`](https://huggingface.co/OpenUncensored) 开源权重。
- 内置 Web 控制台改造并启发自 MIT 开源项目 [`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)，完整许可见 [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)。
- License: [MIT](LICENSE)
