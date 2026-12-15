# NOT-REDISTRIBUTED / 外部自备件清单

本发布物刻意不打包下列工件（许可、体量或来源性质不适合随仓分发）。
按 `DEPLOY-RECORD-PICO-MM-V021-20261207.md` 获取并就位后，验收流程即可复现。

| 类别 | 状态 | 原因 / 获取方式 |
|---|---|---|
| `pico-thor-qwen4` 上游源码 | 公开上游 | <https://github.com/tu95/pico-thor-qwen4>（MIT），基线 commit `d652f99`；本仓 `patches/pico-v021-mm-source.patch` 为完整增量 |
| 主模型权重 `Qwen4-35B-A3B-NVFP4`（safetensors，11 分片约 46.9 GB）+ tokenizer | **Hugging Face 开源** | [https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)（Apache-2.0），逐件校验 SHA256 后就位 |
| DFlash2 草稿器（BF16 safetensors，板上加载期转 FP8） | **Hugging Face 开源** | [https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（RadixArk 官方发布） |
| ViT 视觉引擎（`visual.engine` + configs） | 不随仓分发 | 板上大件；可用 TensorRT-Edge-LLM 从权重建出（本仓 `qwen4-vision-worker` 只消费不重发） |
| TensorRT 11.5.0.63 / CUDA 13 运行库 / compat | 不随仓分发 | NVIDIA SDK 条款；从 NVIDIA 官方渠道取对应 AArch64 SBSA 包 |
| LLM/TRT 引擎产物 | 不随仓分发 | 板机特定重建产物，跨板复用有陈旧几何与插件错配风险 |

## 溯源链

- 上游引擎：`tu95/pico-thor-qwen4` v0.2.1（commit `d652f99`），MIT License（本仓保留其 LICENSE 副本于 `src/LICENSE`）。
- 本仓增量（相对上游）：M-RoPE 3D 位置编码、`inject_image_embeds_bf16` 图像嵌入注入、`MMREQ` 多模态二进制 IPC、prefill 首块上限 512 防 cuBLASLt heuristic 失效、CUDA 13.5 运行库链接修复 —— 全量 diff 见 `patches/pico-v021-mm-source.patch`。
- 自研组件：`qwen4-vision-worker`（封装 TensorRT `Qwen3VLViTRunner` 的独立视觉编码守护进程）与 `server.py` 的多模态扩展（`VisionWorkerClient`、`expand_mm_tokens_and_mrope`、OpenAI/Anthropic 双格式）——**非上游组件**，随本仓同 License 分发。
- 测试环境：Thor（sm_110a）主机，2026-12-07 完成验收（8 项多模态 + 纯文本/并发基线，见部署档案）。
