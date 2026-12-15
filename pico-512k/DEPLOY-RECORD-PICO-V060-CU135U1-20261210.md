# Thor `pico-qwen4 v0.6.0` + CU13.5U1 全栈生产部署档案（2026-12-10）

> **现役形态**：Thor（sm_110a）上 **pico-qwen4 v0.6.0 单原生 C++20 二进制**
> （CUDA 引擎 + HTTP/SSE API + 内置 Web 测速/基准 UI，零 Python）+
> **CU13.5U1 全栈**（cudart 13.5.76 / cuBLAS(Lt) 13.11.0.59 / compat 620.52）+
> **FP8 DFlash2 投机** + **27L BF16 ViT**，4 slots × 262,144 ctx，`:8080` 对外。
> 本文替代 `DEPLOY-RECORD-PICO-MM-V021-20261207.md`（v0.2.1 三进程形态）成为
> **当前最新部署线**；v0.2.1 档案保留为历史对照。
>
> **上游**：[tu95/pico-thor-qwen4](https://github.com/tu95/pico-thor-qwen4) v0.6.0
> （2026-12-10 发布，Prefill Wave-6 + Pure-C++ 单二进制 + 内置 Web UI）。
> 上游渊源链不变：blaesus/dsgx10 → Picom-code/pico-dgx-ds4 → tu95/pico-thor-qwen4。
>
> **★ 预构建引擎 Release（2026-12-11 新增）**：本仓
> [Release `v0.6.0-cu135u1-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.6.0-cu135u1-thor)
> 挂有引擎二进制 + Web UI + 部署脚本打包件
> `pico-v060-cu135u1-engine-web-scripts.tar.gz`（43,511,881 B，sha256
> `10f638dac2b332935f72525e1cff52bcd4addc04fa3a271d6c029c6d098c2bfd`；
> 内含 `build/pico-qwen4` sha256 `fb412df9…` 与板上现役件逐字节一致，
> 另附上游官方构建 `build/pico-qwen4.official` 作对照）。
> 按 `NOT-REDISTRIBUTED.md` 口径，CUDA 运行库/compat 不随 Release 分发。

---

## 一、与 v0.2.1 形态的关键差异（读旧档案前必看）

| 维度 | v0.2.1（2026-12-07 档案） | **v0.6.0 + CU13.5U1（本文，现役）** |
|---|---|---|
| 进程形态 | 三进程（server.py + vision-worker + pico-qwen4） | **单原生 C++20 二进制**（HTTP/SSE + Web UI 内置，零 Python） |
| 视觉方案 | 自研 `qwen4-vision-worker`（TRT `Qwen3VLViTRunner` 守护进程） | **上游原生 27L BF16 ViT**（引擎内置，无 TRT 依赖） |
| 文本引擎栈 | cu135lib 交叉编译（13.5 GA 期） | **CU13.5U1 全套**（13.5.76/13.11.0.59/compat 620.52，自包含 bundle） |
| 启动方式 | `scripts/start-pico.sh` 手工三进程 | **systemd unit + restore 恢复链自启** |
| 关键环境变量 | 无特殊 | **`PICO_HC4_L2_PIN=0` 必设**（见第四节） |
| 二进制 SHA256 | `537b6f74…`（v0.2.1+MM 补丁） | `fb412df950876bf4731901190cb9abe40d5d28b29eae8a2b56d9b1ab1cdbaae4`（v0.6.0 官方构建） |

**v0.6.0 起视觉不再走 TRT**：现役二进制 `ldd` 零 `nvinfer`/TensorRT 依赖
（实测只链 libcublas/Lt 13.11 + compat libcuda + cudart 13.5.76），
视觉编码由引擎内置 27L BF16 ViT 完成。TRT 11.4.1/11.5.0 只存在于本仓
Edge-LLM 评测线（APEX 35B / 256K-IFB 变体），与 pico 现役线无关。

---

## 二、组件与版本清单（板上实测）

| 组件 | 版本 / 内容 | 落点（板内） |
|---|---|---|
| 引擎二进制 | `pico-qwen4 v0.6.0`（上游官方构建，SHA `fb412df9…`） | `<deploy>/build/pico-qwen4` |
| 主模型 | Qwen4-35B-A3B-NVFP4（HF `RadixArk/Qwen4-35B-A3B-NVFP4`，11 分片 safetensors，44G） | `<board-data>/models/qwen4-edgellm/ckpt` |
| 投机草稿 | FP8 DFlash2（HF `RadixArk/Qwen4-35B-A3B-Dflash2`，BF16 ckpt + config，SHA `50dd263e…`） | `<board-map>/qwen4-dflash2` |
| 视觉 | 引擎内置 27L BF16 ViT（无独立组件） | — |
| CUDA 底座 | CU13.5U1：cudart 13.5.76 + cuBLAS(Lt) 13.11.0.59 + compat 620.52（自包含，见 `cuda13-stack/versions/13.5.76-13.11.0.59-cu135u1/README.md`） | `<deploy>/cuda13/{rt,cublas,compat}/lib` |
| Web UI | 引擎内置（`--web-dir` 指向静态目录） | `<deploy>/web` |
| 服务单元 | `thor-qwen4-35b-cu135u1.service`（systemd，Restart=always） | `/etc/systemd/system/`（由 restore 链重装） |
| 大页 | `vm.nr_hugepages = 25600`（50 GiB） | `/etc/sysctl.d/99-zz-hugepages.conf` |

现役进程命令行（板上 `ps` 实测）：

```text
<deploy>/build/pico-qwen4 --model <board-data>/models/qwen4-edgellm/ckpt \
  --dflash2 <board-map>/qwen4-dflash2 --dense-dtype fp8 --kv-dtype fp8 \
  --max-slots 4 --max-context 262144 --serve-http --host 0.0.0.0 --port 8080 \
  --alias qwen4-35b --web-dir <deploy>/web
```

---

## 三、加载方式（systemd unit 关键环境变量）

```ini
Environment=PICO_MODEL_DIR=<board-data>/models/qwen4-edgellm/ckpt
Environment=PICO_DFLASH2_DIR=<board-map>/qwen4-dflash2
Environment=PICO_DENSE_DTYPE=fp8
Environment=PICO_KV_DTYPE=fp8
Environment=PICO_MAX_SLOTS=4
Environment=PICO_MAX_CONTEXT=262144
Environment=PICO_ALIAS=qwen4-35b
Environment=PICO_HOST=0.0.0.0
Environment=PICO_PORT=8080
Environment=PICO_WEB_DIR=<deploy>/web
Environment=PICO_DEFAULT_TEMPERATURE=0.25
Environment=PICO_DEFAULT_EFFORT=high
Environment=PICO_HUGEPAGES=25600
Environment=PICO_HC4_L2_PIN=0          # ★ 必设，见第四节
ExecStartPre=+<deploy>/prestart-thor.sh   # 大页准备（含碎片兜底）
ExecStart=<deploy>/serve-qwen4.sh
Restart=always
```

`serve-qwen4.sh` 自动探测 bundle 内 `cuda13/` 三目录并拼 RPATH/LD 路径，
二进制产物自带 `$ORIGIN` RPATH，`env -i` 零环境变量可启动。

**开机自启固化**：OverlayFS 根目录保护的板子，unit 与 sysctl 必须并入板的
restore 恢复脚本（本案例恢复脚本第 ⑧ 段 `Q4_ROOT=<deploy>`，断电重启后自动
重装 unit + 拉起服务）。恢复链版本演进留有多份 `.bak-日期` 备份。

**验收**：`curl -s localhost:8080/health` → `{"status":"ok","model":"qwen4-35b"}`。

---

## 四、踩坑实录（升级 v0.6.0 + CU13.5U1 全过程）

### 坑 1（最大坑）：Prefill 腰斩 —— 620.52 compat × 18 MiB Persisting L2 Cache 冲突

**现象**：v0.6.0 默认参数启动，20K Prefill 从 ~8,200 tok/s 腰斩到
**~3,450–3,840 tok/s**，Decode 也从 87 掉到 79 tok/s。

**排查**（逐项对照，全部实测）：
1. 排除热降频：GPU 锁频 1.53 GHz、温度 ~40.8°C 无降频；
2. 排除编译差异：GitHub 官方 v0.6.0 预构建二进制与自编译产物（nvcc 13.5.79）
   在 cu135u1 compat 下跑出同样的腰斩数字——与编译器无关；
3. 锁定根因：v0.6.0 源码 `hc4.cu` 的 `PICO_HC4_L2_PIN` **默认为 5**，会调用
   `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 18 MiB)` 把 24 MiB L2
   中的 18 MiB 设为 persisting cache，并每层循环 `cudaCtxResetPersistingL2Cache()`。
   **620.52 compat 垫片与该 API 不兼容**——一旦开启，全链路所有算子被拖慢
   （embed 0.24→0.70ms、PLE 1.6→4.8ms、GDN30 62→175ms、MoE40 88→195ms）。

**对照验证**：
- `PICO_HC4_L2_PIN=1`（保留 limit、去掉 ctxReset）：仍只有 ~4,000 tok/s →
  触发点是 `cudaLimitPersistingL2CacheSize` 本身，不是 ctxReset；
- **`PICO_HC4_L2_PIN=0`（关 L2 持久化窗口）：全部算子恢复正常**，
  20K Prefill 9,307 tok/s、Decode 87.2 / 230.9 agg——修复生效；
- 换官方 v0.6.0 自带 13.2 compat（595.48）：默认 `L2_PIN=5` 可正常生效，
  但用的是旧运行时且 4 并发 Decode 略低（-3.5%），不采纳。

**结论（生产配置）**：保留全套 CU13.5U1 最新版 + **`PICO_HC4_L2_PIN=0`**。
升级净收益：Decode 持平（87.2 vs 87.1），长文 Prefill **+11%~+20%**
（20K 分块 8,521–9,307 tok/s；HTTP 端到端 24K 8,693.9 / 96K 8,664.3 tok/s；
145K 全冷启动 8,187.6 tok/s，捞针全中）。

### 坑 2：板端原生驱动不满足 13.5

12-09 基线曾假设"原生驱动已满足、compat 可留空"——实机报
`CUDA driver version is insufficient`。**运行期 `cuda13/compat/` 必配 620.52**
（推翻先验假设，已写入底座 README 修正 1）。

### 坑 3：大页池是性能前提，不是可选项

`vm.nr_hugepages=0` 时 `cudaMalloc` 不走大页池，全链路掉速 ~16%。
必须 25600 页（50 GiB）写入 sysctl 后**干净重启**分配；启动脚本带碎片兜底
（可用页 < 19000 则回退 0，避免 4×262K OOM）。

### 坑 4：OverlayFS 根保护 → unit 重启即丢

`/etc/systemd/system/` 的 unit 断电重启即丢，必须并入 restore 恢复链
（第 ⑧ 段 Q4_ROOT 模式）。板上 restore 脚本保留多份 `.bak-日期` 可回滚。

### 坑 5：原厂守护链不可停

`nv_virtual_shutdown` / `nv_fsicom_daemon` / `bootmgr` / `nv_nvlog_mgr_daemon`
等必须保持运行，否则 `sudo reboot` 必卡死。

### 坑 6：SMB/CIFS 分发丢软链与可执行位

底座经 CIFS 共享分发时 `*.so` 软链与 `nvcc` 可执行权丢失——以 tar.gz
Linux 解包为准（见底座 README 第 4 节警告）。

---

## 五、实测数据摘要（2026-12-10 上线验收）

| 档位 | v0.5.0 基线 | **v0.6.0 + CU13.5U1 + L2_PIN=0** | 变化 |
|---|---|---|---|
| 纯引擎 Decode T1 | 87.1 tok/s | **87.2 tok/s** | 持平 |
| 4 并发聚合 | 230.9 agg | **230.9 agg** | 持平 |
| 20K Prefill（T=20480） | — | **9,307 tok/s** | — |
| HTTP code_1x（no-thinking） | 158.2 | **161.9 tok/s** | +2.3% |
| HTTP code_4x 聚合 | 217.4 | **245.2 tok/s** | +12.8% |
| HTTP prefill_24k | 7,563 | **8,693.9 tok/s** | +15.0% |
| HTTP prefill_96k | 7,193 | **8,664.3 tok/s** | +20.5% |
| 纯引擎长文 Prefill 24K / 128K / 256K | 8,218 / 7,969 / 7,685 | **9,307 / 8,935 / 8,521 tok/s** | +13.3% / +12.1% / +10.9% |
| 145K 全冷启动（/flush_cache） | — | **8,187.6 tok/s**（捞针中） | — |

离线正确性自检（`env -i` 零环境变量）：`--test-kernels` 63/63 PASS、
`--test-prefix-cache` 7/7 PASS、`--test-parity` 11/11 bit-exact、
`--test-batch4` 4/4 PASS（DFlash2 ON 122.3 vs OFF 71.6 tok/s）。

完整报告（算子级 profile 分解、六组对照表）见模型库交付文档
`THOR05-V060-L2-DIAGNOSIS-AND-BENCHMARKS.md`（内部归档，不入本仓）。

---

## 六、复现要点（从交付包到上线）

1. 底座：`cu135u1-base-latest-20261210.tar.gz` 解包 + `verify_base.sh` 全检；
2. 引擎：上游 v0.6.0 官方构建（或按底座六条硬规交叉编译，产物 SHA 对照 `BIN.sha256`）；
3. bundle 布局：`build/` + `cuda13/{rt,cublas,compat}/lib`（软链齐全）+ `web/`；
4. 权重：HF 开源直链（主模型 Apache-2.0 + DFlash2 草稿）；
5. unit + sysctl + restore 链第 ⑧ 段固化；
6. **`PICO_HC4_L2_PIN=0` 写进 unit**（缺了就是坑 1）；
7. 验收：`/health` ok + 捞针 + `--test-parity` 全绿。