"use strict";
/* Built-in sparkDash-inspired Decode & Prefill Benchmark Runner for pico-thor.
   Streams live progress over a single POST /api/bench SSE connection while the C++ server
   submits true concurrent in-process batches (bypassing browser HTTP/1.1 connection caps
   and pre-warming KV slots cleanly when startCtx > 0), keeping hero charts & Slots live. */
(function () {
  const STORAGE_KEY = "pico-qwen4-bench-history-v1";
  const MAX_HISTORY = 20;

  const CONCURRENCY_OPTIONS = [1, 2, 3, 4, 6, 8, 16];
  const THINKING_LEVELS = ["off", "low", "high", "xhigh"];
  const PI_CONCURRENCY_OPTIONS = [1, 2, 4, 6, 8];
  const PREFILL_SIZES_DEFAULT = [4096, 8192, 16384, 32768, 65536, 131072, 262144];
  const START_CTX_PRESETS = [0, 4096, 16384, 32768, 65536, 131072];

  const PI_DEFAULT_TASKS = [
    {
      title: "异步 HTTP 连接池与限流器",
      prompt: "请直接编写约 200 行完整、可直接运行的纯标准库 Python 3 代码（不要调用任何工具，不要省略任何方法实现，包含类型注解与 __main__ 自测）：实现一个基于 asyncio 的 HTTP/1.1 Keep-Alive 连接池，支持按主机最大连接数限制、令牌桶限流、空闲连接超时回收、指数退避重试以及统计指标导出。",
    },
    {
      title: "SQLite/WAL 持久化 KV 引擎",
      prompt: "请直接编写约 200 行完整、可直接运行的纯标准库 Python 3 代码（不要调用任何工具，不要省略任何方法实现，包含类型注解与 __main__ 自测）：实现一个带预写日志（WAL）和内存索引的轻量级 KV 存储引擎，支持原子写入、快照回滚、TTL 过期清理、前缀范围扫描、日志压缩（compaction）与崩溃恢复校验。",
    },
    {
      title: "异步 DAG 任务调度引擎",
      prompt: "请直接编写约 200 行完整、可直接运行的纯标准库 Python 3 代码（不要调用任何工具，不要省略任何方法实现，包含类型注解与 __main__ 自测）：实现一个基于 asyncio 的 DAG 工作流调度器，支持环检测与拓扑验证、最大并发度控制、节点超时取消、失败重试策略、上游结果传递以及执行耗时甘特摘要输出。",
    },
    {
      title: "实时日志流解析与告警器",
      prompt: "请直接编写约 200 行完整、可直接运行的纯标准库 Python 3 代码（不要调用任何工具，不要省略任何方法实现，包含类型注解与 __main__ 自测）：实现一个实时结构化日志流解析与监控告警引擎，支持 JSON/KV 日志解析、滑动时间窗 P50/P95/P99 延迟分位计算、错误率突增检测、告警去重静默窗口与统计报告输出。",
    },
    {
      title: "分块 LRU-K 缓存管理器",
      prompt: "请直接编写约 200 行完整、可直接运行的纯标准库 Python 3 代码（不要调用任何工具，不要省略任何方法实现，包含类型注解与 __main__ 自测）：实现一个线程安全的固定块大小（chunked）内存 LRU-K 缓存池，支持零碎片块分配、引用计数固定（pin/unpin）、前缀哈希索引、淘汰回调与命中率统计。",
    },
    {
      title: "递归下降表达式求值器",
      prompt: "请直接编写约 200 行完整、可直接运行的纯标准库 Python 3 代码（不要调用任何工具，不要省略任何方法实现，包含类型注解与 __main__ 自测）：实现一个完整的词法分析器 + 递归下降语法解析器与安全求值引擎，支持变量绑定、算术与布尔运算、三元条件、内置数学函数、AST 打印与精准行列报错定位。",
    },
  ];

  const piPrefixMemo = {};

  function makePiAgentBaseSystem(noTools) {
    const toolSpecs = [
      "Read(path, start_line?, end_line?): Read UTF-8 file contents with 1-based line numbers.",
      "Write(path, content): Atomically create or overwrite a file within the authorized workspace.",
      "Edit(path, old_string, new_string, replace_all?): Apply exact contextual replacements with strict uniqueness verification.",
      "Bash(command, timeout_ms?, cwd?): Execute non-interactive shell commands and capture stdout/stderr/exit_code.",
      "Grep(pattern, path?, glob?, context_lines?): Ripgrep-compatible regex search across workspace source trees.",
      "Glob(pattern, path?): Match files by glob pattern sorted by modification timestamp.",
      "ListDir(path, depth?): Enumerate directory entries with type and byte sizes.",
      "GitStatus(repo_path?): Inspect staged, unstaged, and untracked changes without mutating index state.",
      "GitDiff(repo_path?, ref?, paths?): Generate unified diffs for code review and patch verification.",
      "RunTests(command, filter?, parallel?): Execute unit/integration test suites and parse structured pass/fail summaries.",
      "TypeCheck(paths?, strict?): Run static type analysis and report diagnostics with file/line spans.",
      "LintCheck(paths?, fix?): Verify formatting, style compliance, and static security rules.",
      "WebFetch(url, headers?): Retrieve read-only documentation pages when explicitly requested.",
      "SearchDocs(query, scope?): Query indexed engineering runbooks and API contracts.",
      "TodoRead(): Inspect structured task checklist for multi-step engineering sessions.",
      "TodoWrite(items): Update task checklist states (pending, in_progress, completed).",
      "InspectProcess(pid?, port?): Read-only inspection of local service health and resource usage.",
      "PatchVerify(diff_text): Dry-run validate patch cleanliness and line integrity.",
    ].join("\n- ");

    return [
      "You are Pi Code Agent, an autonomous senior systems & software engineering assistant operating inside a multi-session terminal harness.",
      noTools
        ? "CRITICAL SESSION OVERRIDE: Tool execution is STRICTLY DISABLED for this session (tool_choice=none). You MUST NOT invoke any tool, MUST NOT emit any <tool_call> or function call markup, and MUST answer directly with complete, self-contained, runnable Python code."
        : "Follow strict engineering verification discipline before modifying files or running commands.",
      "",
      "## Registered Agent Tool Reference (Reference Only — Disabled When tool_choice=none)",
      "- " + toolSpecs,
      "",
      "## Core Engineering & Code Quality Standards",
      "1. Write clean, idiomatic Python 3.10+ using only the standard library unless external packages are explicitly requested.",
      "2. Include precise type annotations, explicit error handling, bounded resource cleanup, and clear docstrings on public interfaces.",
      "3. Never emit placeholder ellipsis (`...`), stubbed `pass` bodies, or truncated functions; every requested feature must be genuinely implemented.",
      "4. Ensure deterministic behavior in unit self-tests (`if __name__ == '__main__':`), covering normal paths, edge conditions, and failure handling.",
      "5. Keep reasoning concise and focused (reasoning_effort=low): plan key data structures and invariants briefly, then emit the complete implementation cleanly.",
    ].join("\n");
  }

  function buildPiReferenceBlock(idx) {
    const domains = [
      ["networking", "connection lifecycle, backpressure watermarks, half-open TCP detection, keep-alive timeout eviction, DNS cache TTL"],
      ["storage", "write-ahead logging, CRC32 frame verification, fsync batching, crash recovery replay, tombstone compaction, snapshot isolation"],
      ["scheduling", "topological dependency validation, bounded semaphore fan-out, cancellation propagation, jittered retry policy, deadline enforcement"],
      ["observability", "structured JSON log ingestion, reservoir/exact sliding quantiles, EWMA anomaly thresholds, alert deduplication, metric cardinality guards"],
      ["memory", "fixed-block slab allocation, pin/unpin reference counting, clock/LRU-K eviction ordering, prefix hash indexing, zero-fragmentation reuse"],
      ["parsing", "zero-copy lexer tokens, precedence climbing, AST node spans, strict numeric overflow guards, deterministic error diagnostics"],
    ];
    const [dom, topics] = domains[idx % domains.length];
    return [
      `### Workspace Engineering Guideline #${String(idx + 1).padStart(2, "0")} [${dom}]`,
      `Scope: ${topics}.`,
      `Contract: In module group ${idx + 1}, all state transitions must preserve invariants under concurrent async tasks or worker threads.`,
      `Validation checklist ${idx + 1}.A: verify boundary inputs (empty payloads, zero timeouts, duplicate keys, stale epochs, malformed frames) raise typed exceptions rather than corrupting internal tables.`,
      `Validation checklist ${idx + 1}.B: bound every queue, buffer, ring, and cache structure with explicit high-water limits and deterministic eviction counters so telemetry can audit steady-state behavior.`,
      `Validation checklist ${idx + 1}.C: separate pure state transitions from I/O side effects so self-test harnesses execute reliably within 200ms with zero network or external filesystem dependencies.`,
      `Reference schema ${idx + 1}: {"module":"${dom}_${idx + 1}","strict_types":true,"max_inflight":${16 + (idx % 8) * 4},"retry_cap":${2 + (idx % 3)},"window_sec":${30 + (idx % 6) * 10},"checksum":"crc32c"}`,
    ].join("\n");
  }

  async function buildPiSystemPrompt(prefixMode, noTools, signal) {
    if (prefixMode === "zero") {
      return noTools
        ? "你是一名资深 Python 工程师。严禁调用任何工具，不得输出任何工具调用标签，直接输出完整可运行的 Python 代码。"
        : "你是一名资深 Python 工程师，直接输出完整可运行的 Python 代码。";
    }
    const cacheKey = `${prefixMode}|${noTools ? 1 : 0}`;
    if (piPrefixMemo[cacheKey]) return piPrefixMemo[cacheKey];

    const targetToks = prefixMode === "realistic20k" ? 19600 : 1900;
    const parts = [makePiAgentBaseSystem(noTools), "", "## Repository Architecture & Engineering Playbook"];
    // Rough initial fill (~155 tokens per reference block)
    const estBlocks = prefixMode === "realistic20k" ? 122 : 10;
    for (let i = 0; i < estBlocks; i++) parts.push(buildPiReferenceBlock(i));
    let text = parts.join("\n\n");

    // Calibrate cleanly with server /tokenize so realistic20k lands right near ~19.8K tokens
    try {
      const tokCount = async str => {
        const r = await fetch("tokenize", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({ prompt: str, add_special_tokens: false }),
          signal,
        });
        if (!r.ok) return 0;
        const j = await r.json();
        return Array.isArray(j.tokens) ? j.tokens.length : (j.count || 0);
      };
      let n = await tokCount(text);
      if (n > 0) {
        let nextIdx = estBlocks;
        for (let iter = 0; iter < 6 && Math.abs(n - targetToks) > 450; iter++) {
          if (n < targetToks) {
            const perBlk = Math.max(80, Math.round(n / Math.max(1, parts.length - 2)));
            const add = Math.max(1, Math.min(40, Math.round((targetToks - n) / perBlk)));
            for (let k = 0; k < add; k++) parts.push(buildPiReferenceBlock(nextIdx++));
          } else if (parts.length > 4) {
            const perBlk = Math.max(80, Math.round(n / Math.max(1, parts.length - 2)));
            const drop = Math.max(1, Math.min(parts.length - 4, Math.round((n - targetToks) / perBlk)));
            parts.splice(parts.length - drop, drop);
          } else {
            break;
          }
          text = parts.join("\n\n");
          n = await tokCount(text);
        }
      }
    } catch (_) {}

    piPrefixMemo[cacheKey] = text;
    return text;
  }

  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
  const t = (k, p) => (window.BTI18N ? window.BTI18N.t(k, p) : k);

  function fmtSize(n) {
    if (!n) return t("bench.empty");
    if (n >= 1048576) return `${+(n / 1048576).toFixed(1)}M`;
    if (n >= 1024) return `${Math.round(n / 1024)}K`;
    return String(n);
  }

  function parseSize(raw, maxCtx) {
    const m = /^(\d+(?:\.\d+)?)\s*([km])?$/i.exec(String(raw || "").trim());
    if (!m) return null;
    const u = (m[2] || "").toLowerCase();
    const n = Math.round(Number(m[1]) * (u === "m" ? 1048576 : u === "k" ? 1024 : 1));
    if (!Number.isFinite(n) || n < 256 || n > maxCtx) return null;
    return n;
  }

  function fmtTtft(ms) {
    if (!Number.isFinite(ms) || ms <= 0) return "-";
    return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
  }

  function fmtTime(ts) {
    const d = new Date(ts);
    const p2 = x => String(x).padStart(2, "0");
    return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`;
  }

  function authHeaders() {
    let k = "";
    try { k = sessionStorage.getItem("basalt.key") || ""; } catch (_) {}
    return {
      "Content-Type": "application/json",
      ...(k ? { Authorization: `Bearer ${k}` } : {}),
    };
  }

  function loadHistory() {
    try {
      const arr = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(arr) ? arr : [];
    } catch (_) {
      return [];
    }
  }

  function saveHistory(arr) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(arr.slice(0, MAX_HISTORY))); } catch (_) {}
  }

  const state = {
    mounted: false,
    root: null,
    serverModel: "qwen4-35b-a3b",
    maxSlots: 4,
    maxContext: 262144,

    mode: "decode", // "decode" | "prefill" | "pi"
    // Decode config
    concurrency: [1, 2, 4, 8],
    promptType: "code", // "code" | "structured" | "prose" | "json"
    maxTokens: 256,
    temperature: 0,
    thinkingLevel: "off", // "off" | "low" | "high" | "xhigh"
    startCtx: 0,
    flushCache: true,

    // Prefill config
    prefillOptions: [...PREFILL_SIZES_DEFAULT],
    prefillSizes: [4096, 16384, 65536],

    // Pi Agent Real-World Burst config (default: 4x realistic 200-line Python low-thinking no-tools 16384 spec)
    piConcurrency: 4,
    piReasoning: "low",        // "low" | "medium" | "high" | "off"
    piMaxTokens: 16384,
    piTemperature: 0.6,
    piNoTools: true,
    piPrefixMode: "realistic20k", // "realistic20k" | "light2k" | "zero"
    piCacheMode: "cold_shared",   // "cold_shared" | "warm_shared" | "keep"
    piPrompt: "",
    piRenderTimer: null,

    // Active / displayed run
    running: false,
    abortCtrl: null,
    statusText: "",
    liveText: "",
    progressPct: 0,
    activeJob: null,
    history: loadHistory(),
    copiedUntil: 0,
  };

  if (state.history.length && !state.activeJob) {
    state.activeJob = state.history[0];
  }

  async function runServerBench(payload, job, ctrl) {
    const res = await fetch("api/bench", {
      method: "POST",
      headers: { ...authHeaders(), Accept: "text/event-stream" },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    if (!res.ok || !res.body) {
      let msg = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        if (res.status === 409 || j.error?.code === "bench_busy") {
          msg = t("bench.busy");
        } else if (j.error?.message) {
          msg = j.error.message;
        }
      } catch (_) {
        if (res.status === 409) msg = t("bench.busy");
      }
      throw new Error(msg);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    let doneStatus = null;

    const handleFrame = frame => {
      let evName = "message";
      const dataLines = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          evName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) return;
      let obj;
      try { obj = JSON.parse(dataLines.join("\n")); } catch (_) { return; }

      if (evName === "status") {
        if (typeof obj.progressPct === "number") state.progressPct = obj.progressPct;
        const label = obj.label || "";
        if (obj.phase === "flushing") {
          state.statusText = t("bench.flushing");
        } else if (obj.phase === "sizing") {
          state.statusText = t("bench.sizing", { label });
        } else if (obj.phase === "warming") {
          state.statusText = t("bench.warming", { label });
        } else if (obj.phase === "running") {
          state.statusText = t("bench.runningWave", {
            label,
            done: (obj.index || 0) + 1,
            total: obj.total || 1,
          });
        }
        if (obj.liveRate > 0) {
          state.liveText = t("bench.liveAgg", {
            rate: Number(obj.liveRate).toFixed(1),
            toks: obj.liveToks || 0,
          });
        } else if (obj.elapsedSec > 0) {
          state.liveText = `${label} · ${Number(obj.elapsedSec).toFixed(1)}s`;
        } else {
          state.liveText = "";
        }
        renderResultsOnly();
      } else if (evName === "result") {
        job.results.push(obj);
        if (typeof obj.progressPct === "number") state.progressPct = obj.progressPct;
        state.liveText = "";
        renderResultsOnly();
      } else if (evName === "done") {
        doneStatus = obj.status || "completed";
        if (obj.error) job.error = obj.error;
      }
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let idx;
        while ((idx = pending.indexOf("\n\n")) >= 0) {
          const frame = pending.slice(0, idx);
          pending = pending.slice(idx + 2);
          if (frame.trim()) handleFrame(frame);
        }
      }
      if (pending.trim()) handleFrame(pending);
    } finally {
      try { await reader.cancel(); } catch (_) {}
      reader.releaseLock();
    }
    return doneStatus;
  }

  async function startDecodeRun() {
    const levels = [...state.concurrency].sort((a, b) => a - b);
    if (!levels.length) return;
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    state.running = true;
    state.progressPct = 0;

    const job = {
      id: `dec-${Date.now()}`,
      kind: "decode",
      model: state.serverModel,
      startedAt: Date.now(),
      status: "running",
      config: {
        concurrency: levels,
        promptType: state.promptType,
        maxTokens: state.maxTokens,
        temperature: state.temperature,
        thinkingLevel: state.thinkingLevel,
        thinking: state.thinkingLevel !== "off",
        startCtx: state.startCtx,
      },
      results: [],
    };
    state.activeJob = job;
    render();

    try {
      const doneStatus = await runServerBench({
        mode: "decode",
        concurrency: levels,
        prompt_type: state.promptType,
        max_tokens: state.maxTokens,
        temperature: state.temperature,
        thinking_level: state.thinkingLevel,
        thinking: state.thinkingLevel !== "off",
        start_ctx: state.startCtx,
        flush_cache: state.flushCache,
      }, job, ctrl);
      job.status = ctrl.signal.aborted ? "cancelled" : (doneStatus || "completed");
    } catch (e) {
      job.status = ctrl.signal.aborted ? "cancelled" : "failed";
      job.error = String(e?.message || e);
    } finally {
      job.finishedAt = Date.now();
      state.running = false;
      state.abortCtrl = null;
      state.statusText = "";
      state.liveText = "";
      if (job.results.length) {
        state.history = [job, ...state.history.filter(x => x.id !== job.id)].slice(0, MAX_HISTORY);
        saveHistory(state.history);
      }
      render();
    }
  }

  async function startPrefillRun() {
    const sizes = [...state.prefillSizes].filter(n => n <= state.maxContext).sort((a, b) => a - b);
    if (!sizes.length) return;
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    state.running = true;
    state.progressPct = 0;

    const job = {
      id: `pre-${Date.now()}`,
      kind: "prefill",
      model: state.serverModel,
      startedAt: Date.now(),
      status: "running",
      config: { sizes },
      results: [],
    };
    state.activeJob = job;
    render();

    try {
      const doneStatus = await runServerBench({
        mode: "prefill",
        sizes,
      }, job, ctrl);
      job.status = ctrl.signal.aborted ? "cancelled" : (doneStatus || "completed");
    } catch (e) {
      job.status = ctrl.signal.aborted ? "cancelled" : "failed";
      job.error = String(e?.message || e);
    } finally {
      job.finishedAt = Date.now();
      state.running = false;
      state.abortCtrl = null;
      state.statusText = "";
      state.liveText = "";
      if (job.results.length) {
        state.history = [job, ...state.history.filter(x => x.id !== job.id)].slice(0, MAX_HISTORY);
        saveHistory(state.history);
      }
      render();
    }
  }

  function schedulePiRender() {
    if (state.piRenderTimer) return;
    state.piRenderTimer = setTimeout(() => {
      state.piRenderTimer = null;
      renderResultsOnly();
    }, 120);
  }

  async function runServerPiBench(payload, sessions, recomputeSummary, ctrl) {
    const res = await fetch("api/bench", {
      method: "POST",
      headers: { ...authHeaders(), Accept: "text/event-stream" },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    if (!res.ok || !res.body) {
      let msg = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        if (j?.error?.message) msg = j.error.message;
      } catch (_) {}
      throw new Error(msg);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    let doneStatus = "completed";
    let doneError = "";
    let tBurstStart = performance.now();

    const handleFrame = frame => {
      let evName = "message";
      const dataLines = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) evName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      let obj;
      try { obj = JSON.parse(dataLines.join("\n")); } catch (_) { return; }

      if (evName === "status") {
        if (obj.phase === "flushing") {
          state.statusText = t("bench.flushing");
        } else if (obj.phase === "warming") {
          state.statusText = t("bench.piWarming");
        } else if (obj.phase === "sizing") {
          state.statusText = t("bench.sizing", { label: "Pi" });
        }
        state.liveText = obj.elapsedSec > 0 ? `${Number(obj.elapsedSec).toFixed(1)}s` : "";
        renderResultsOnly();
      } else if (evName === "pi_start") {
        tBurstStart = performance.now();
        const pts = Array.isArray(obj.promptTokens) ? obj.promptTokens : [];
        for (let i = 0; i < sessions.length; i++) {
          sessions[i].phase = i < state.maxSlots ? "prefill" : "wait";
          if (typeof pts[i] === "number" && pts[i] > 0) sessions[i].promptTokens = pts[i];
        }
        recomputeSummary(tBurstStart, 0);
        renderResultsOnly();
      } else if (evName === "pi_state") {
        const slots = Array.isArray(obj.slots) ? obj.slots : [];
        for (const sl of slots) {
          const rec = sessions[sl.idx];
          if (!rec) continue;
          if (sl.phase) rec.phase = sl.phase;
          if (typeof sl.ttftMs === "number") rec.ttftMs = sl.ttftMs;
          if (typeof sl.ttfcMs === "number") rec.ttfcMs = sl.ttfcMs;
          if (typeof sl.promptTokens === "number" && sl.promptTokens > 0) rec.promptTokens = sl.promptTokens;
          if (typeof sl.cachedTokens === "number") rec.cachedTokens = sl.cachedTokens;
          if (typeof sl.prefillDone === "number") rec.prefillDone = sl.prefillDone;
          if (typeof sl.prefillTps === "number") rec.prefillTps = sl.prefillTps;
          if (typeof sl.completionTokens === "number") rec.completionTokens = sl.completionTokens;
          if (typeof sl.estTokens === "number") rec.estTokens = sl.estTokens;
          if (typeof sl.reasoningTokens === "number") rec.reasoningTokens = sl.reasoningTokens;
          if (typeof sl.contentTokens === "number") rec.contentTokens = sl.contentTokens;
          if (typeof sl.codeLines === "number") rec.codeLines = sl.codeLines;
          if (typeof sl.decodeTps === "number") rec.decodeTps = sl.decodeTps;
          if (typeof sl.serverPromptMs === "number") rec.serverPromptMs = sl.serverPromptMs;
          if (typeof sl.serverDecodeMs === "number") rec.serverDecodeMs = sl.serverDecodeMs;
          if (typeof sl.serverDecodeTps === "number") rec.serverDecodeTps = sl.serverDecodeTps;
          if (typeof sl.wallSec === "number") rec.wallSec = sl.wallSec;
          if (typeof sl.finishReason === "string") rec.finishReason = sl.finishReason;
          if (typeof sl.tail === "string") rec.tail = sl.tail;
          if (typeof sl.error === "string") rec.error = sl.error;
        }
        recomputeSummary(tBurstStart, typeof obj.wallSec === "number" ? obj.wallSec : 0);
        schedulePiRender();
      } else if (evName === "done") {
        doneStatus = obj.status || "completed";
        if (obj.error) doneError = obj.error;
      }
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let idx;
        while ((idx = pending.indexOf("\n\n")) >= 0) {
          const frame = pending.slice(0, idx);
          pending = pending.slice(idx + 2);
          if (frame.trim()) handleFrame(frame);
        }
      }
      if (pending.trim()) handleFrame(pending);
    } finally {
      try { await reader.cancel(); } catch (_) {}
      reader.releaseLock();
    }
    return { doneStatus, doneError, tBurstStart };
  }

  async function startPiRun() {
    const N = Math.max(1, Math.min(16, state.piConcurrency || 4));
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    state.running = true;
    state.progressPct = 2;

    const cfg = {
      concurrency: N,
      reasoning: state.piReasoning,
      maxTokens: state.piMaxTokens,
      temperature: state.piTemperature,
      noTools: state.piNoTools,
      prefixMode: state.piPrefixMode,
      cacheMode: state.piCacheMode,
      customPrompt: (state.piPrompt || "").trim(),
    };

    const sessions = [];
    for (let i = 0; i < N; i++) {
      const defTask = PI_DEFAULT_TASKS[i % PI_DEFAULT_TASKS.length];
      sessions.push({
        idx: i + 1,
        title: cfg.customPrompt ? `Session #${i + 1}` : `#${i + 1} ${defTask.title}`,
        phase: "wait",
        ttftMs: 0,
        ttfcMs: 0,
        promptTokens: 0,
        cachedTokens: 0,
        prefillDone: 0,
        prefillTps: 0,
        completionTokens: 0,
        estTokens: 0,
        reasoningTokens: 0,
        contentTokens: 0,
        codeLines: 0,
        decodeTps: 0,
        serverDecodeTps: 0,
        serverPromptMs: 0,
        serverDecodeMs: 0,
        wallSec: 0,
        finishReason: "",
        tail: "",
        error: "",
      });
    }

    const job = {
      id: `pi-${Date.now()}`,
      kind: "pi",
      model: state.serverModel,
      startedAt: Date.now(),
      status: "running",
      config: cfg,
      summary: {
        aggregateDecodeTps: 0,
        meanDecodeTps: 0,
        meanTtftMs: 0,
        maxTtftMs: 0,
        minTtftMs: 0,
        totalCompletionTokens: 0,
        totalReasoningTokens: 0,
        totalPromptTokens: 0,
        totalCachedTokens: 0,
        wallSec: 0,
        streamsOk: 0,
        streamsFailed: 0,
      },
      results: sessions,
    };
    state.activeJob = job;
    render();

    const recomputeSummary = (tStart, serverWallSec = 0) => {
      const s = job.summary;
      let ok = 0, fail = 0, done = 0;
      let sumTtft = 0, cntTtft = 0, maxTtft = 0, minTtft = Infinity;
      let sumRate = 0, cntRate = 0;
      let totComp = 0, totReas = 0, totPrompt = 0, totCached = 0;
      for (const r of sessions) {
        if (r.phase === "done") { ok++; done++; }
        else if (r.phase === "fail") { fail++; done++; }
        if (r.ttftMs > 0) {
          sumTtft += r.ttftMs;
          cntTtft++;
          if (r.ttftMs > maxTtft) maxTtft = r.ttftMs;
          if (r.ttftMs < minTtft) minTtft = r.ttftMs;
        }
        const toks = r.completionTokens || r.estTokens || 0;
        totComp += toks;
        totReas += r.reasoningTokens || 0;
        totPrompt += r.promptTokens || 0;
        totCached += r.cachedTokens || 0;
        if (r.decodeTps > 0) { sumRate += r.decodeTps; cntRate++; }
      }
      const wallSec = serverWallSec > 0 ? serverWallSec : Math.max(0.05, (performance.now() - tStart) / 1000);
      const activeDecodeSec = Math.max(0.05, wallSec - (minTtft < Infinity ? minTtft / 1000 : 0));
      s.streamsOk = ok;
      s.streamsFailed = fail;
      s.meanTtftMs = cntTtft ? sumTtft / cntTtft : 0;
      s.maxTtftMs = maxTtft;
      s.minTtftMs = minTtft < Infinity ? minTtft : 0;
      s.totalCompletionTokens = totComp;
      s.totalReasoningTokens = totReas;
      s.totalPromptTokens = totPrompt;
      s.totalCachedTokens = totCached;
      s.wallSec = wallSec;
      s.meanDecodeTps = cntRate ? sumRate / cntRate : 0;
      s.aggregateDecodeTps = totComp > 0 ? (totComp / activeDecodeSec) : 0;
      state.progressPct = Math.min(99, Math.max(8, Math.round((done / N) * 100)));
      state.statusText = t("bench.piRunning", { n: N, done });
      state.liveText = s.aggregateDecodeTps > 0
        ? t("bench.liveAgg", { rate: s.aggregateDecodeTps.toFixed(1), toks: totComp })
        : `${wallSec.toFixed(1)}s`;
    };

    try {
      state.statusText = t("bench.sizing", { label: cfg.prefixMode });
      renderResultsOnly();
      const sysPrompt = await buildPiSystemPrompt(cfg.prefixMode, cfg.noTools, ctrl.signal);

      const sessionPayloads = sessions.map((_, i) => {
        const defTask = PI_DEFAULT_TASKS[i % PI_DEFAULT_TASKS.length];
        const userPrompt = cfg.customPrompt
          ? `[会话 #${i + 1}] ${cfg.customPrompt}${cfg.noTools ? "\n（严格要求：禁止调用任何工具，直接输出完整答案。）" : ""}`
          : defTask.prompt;
        return { user_prompt: userPrompt };
      });

      const { doneStatus, doneError, tBurstStart } = await runServerPiBench({
        mode: "pi",
        system_prompt: sysPrompt || "",
        sessions: sessionPayloads,
        max_tokens: cfg.maxTokens,
        temperature: cfg.temperature,
        reasoning_effort: cfg.reasoning,
        no_tools: cfg.noTools,
        flush_cache: cfg.cacheMode === "cold_shared",
        warmup: cfg.cacheMode === "warm_shared" && Boolean(sysPrompt),
      }, sessions, recomputeSummary, ctrl);

      recomputeSummary(tBurstStart, job.summary.wallSec);
      if (state.piRenderTimer) { clearTimeout(state.piRenderTimer); state.piRenderTimer = null; }
      if (doneError) job.error = doneError;
      job.status = ctrl.signal.aborted
        ? "cancelled"
        : (doneStatus === "failed" ? "failed" : (job.summary.streamsOk > 0 ? "completed" : "failed"));
    } catch (e) {
      if (state.piRenderTimer) { clearTimeout(state.piRenderTimer); state.piRenderTimer = null; }
      job.status = ctrl.signal.aborted ? "cancelled" : "failed";
      job.error = String(e?.message || e);
    } finally {
      job.finishedAt = Date.now();
      state.running = false;
      state.abortCtrl = null;
      state.statusText = "";
      state.liveText = "";
      state.progressPct = 100;
      if (job.results.length) {
        const compact = {
          ...job,
          results: job.results.map(r => ({ ...r, tail: (r.tail || "").slice(-160) })),
        };
        state.history = [compact, ...state.history.filter(x => x.id !== job.id)].slice(0, MAX_HISTORY);
        saveHistory(state.history);
      }
      render();
    }
  }

  function buildShareText(job) {
    if (!job || !job.results || !job.results.length) return "";
    if (job.kind === "pi") {
      const cfg = job.config || {};
      const s = job.summary || {};
      const hitPct = s.totalPromptTokens > 0 ? ((s.totalCachedTokens / s.totalPromptTokens) * 100).toFixed(1) : "0.0";
      const head = `${job.model} | Pi Agent ×${cfg.concurrency} (effort=${cfg.reasoning}, max=${cfg.maxTokens}, prefix=${cfg.prefixMode}, cache=${cfg.cacheMode}, no_tools=${cfg.noTools ? 1 : 0}):`;
      const sumLine = `Summary: ${s.aggregateDecodeTps.toFixed(1)} agg tok/s · ${s.meanDecodeTps.toFixed(1)}/str · TTFT mean ${fmtTtft(s.meanTtftMs)} / max ${fmtTtft(s.maxTtftMs)} · cache ${hitPct}% · wall ${s.wallSec.toFixed(1)}s`;
      const lines = job.results.map(r => {
        if (r.phase === "fail") return `${r.title}: FAILED (${r.error})`;
        const cHit = r.promptTokens > 0 ? `${r.cachedTokens}/${r.promptTokens}` : `${r.cachedTokens}`;
        return `${r.title}  TTFT ${fmtTtft(r.ttftMs)} (code ${fmtTtft(r.ttfcMs)}) · ${r.decodeTps.toFixed(1)} tok/s · ${r.completionTokens} tok (think ${r.reasoningTokens} / out ${r.contentTokens}, ~${r.codeLines}L) · cache ${cHit} · ${r.finishReason || "done"}`;
      });
      return [head, sumLine, "", ...lines].join("\n");
    }
    if (job.kind === "decode") {
      const cfg = job.config || {};
      const ctx = cfg.startCtx ? `, ctx=${fmtSize(cfg.startCtx)}` : "";
      const tl = cfg.thinkingLevel || (cfg.thinking ? "high" : "off");
      const head = `${job.model} | decode tok/s (${cfg.promptType}, max=${cfg.maxTokens}, T=${cfg.temperature}, think=${tl}${ctx}):`;
      const lines = job.results.map(r => {
        if (r.streamsOk > 0) {
          const al = r.al > 0 ? ` · AL ${r.al.toFixed(2)}` : "";
          return `×${r.concurrency}  ${r.aggregateDecodeTps.toFixed(1)} agg  ${r.meanDecodeTps.toFixed(1)}/str  · TTFT ${fmtTtft(r.meanTtftMs)}${al}`;
        }
        return `×${r.concurrency}  failed — ${r.error || "error"}`;
      });
      return [head, "", ...lines].join("\n");
    }
    const head = `${job.model} | prefill tok/s (cold, cache flushed):`;
    const lines = job.results.map(r => {
      const lbl = fmtSize(r.targetTokens);
      if (r.error || !(r.prefillTps > 0)) return `${lbl}  failed — ${r.error || "no rate"}`;
      return `${lbl}  ${r.prefillTps.toFixed(1)} tok/s  · TTFT ${fmtTtft(r.ttftMs)}  · ${r.promptTokens.toLocaleString()} tok`;
    });
    return [head, "", ...lines].join("\n");
  }

  function copyText(txt) {
    if (!txt) return;
    const mark = () => {
      state.copiedUntil = Date.now() + 2000;
      renderResultsOnly();
      setTimeout(() => renderResultsOnly(), 2100);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(mark).catch(() => fallbackCopy(txt, mark));
    } else {
      fallbackCopy(txt, mark);
    }
  }

  function fallbackCopy(txt, done) {
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (_) {}
    ta.remove();
    done();
  }

  function renderResultsHtml() {
    const job = state.activeJob;
    let statusBar = "";
    if (state.running) {
      statusBar = `<div class="bn-stat run"><span>${esc(state.statusText)}</span><b>${esc(state.liveText)}</b></div>`
        + `<div class="bn-prog"><i style="width:${state.progressPct}%"></i></div>`;
    } else if (job) {
      const stLabel = job.status === "completed" ? t("bench.completed") : job.status === "cancelled" ? t("bench.cancelled") : t("bench.failed");
      const decThink = job.config?.thinkingLevel || (job.config?.thinking ? "high" : "off");
      const meta = job.kind === "pi"
        ? `Pi ×${job.config.concurrency} · effort=${job.config.reasoning} · max ${job.config.maxTokens} · ${job.config.prefixMode} · ${job.config.cacheMode}`
        : job.kind === "decode"
        ? `${job.config.promptType} · max ${job.config.maxTokens} · T=${job.config.temperature} · think=${decThink}${job.config.startCtx ? ` · ctx ${fmtSize(job.config.startCtx)}` : ""}`
        : `${(job.config.sizes || []).map(fmtSize).join(" / ")}`;
      const copied = Date.now() < state.copiedUntil;
      statusBar = `<div class="bn-stat"><span>${esc(stLabel)} · ${esc(meta)}</span>`
        + `<button type="button" class="bn-btn" id="bn-copy">${esc(copied ? t("bench.copied") : t("bench.copy"))}</button></div>`
        + (job.status === "failed" && job.error ? `<div class="bn-hint" style="color:var(--err);margin-bottom:8px">${esc(job.error)}</div>` : "");
    }

    if (!job || !job.results || !job.results.length) {
      return statusBar + `<div class="empty">${esc(t("bench.noRuns"))}</div>`;
    }

    if (job.kind === "pi") {
      const s = job.summary || {};
      const hitPct = s.totalPromptTokens > 0 ? `${((s.totalCachedTokens / s.totalPromptTokens) * 100).toFixed(0)}%` : "-";
      const maxTtftCls = s.maxTtftMs >= 5000 ? " warn" : "";
      const sumHtml = `<div class="bn-pi-sum">`
        + `<div class="bn-pi-kpi"><span>${esc(t("bench.aggregate"))}</span><b class="hot">${s.aggregateDecodeTps > 0 ? s.aggregateDecodeTps.toFixed(1) : "-"} <small>tok/s</small></b></div>`
        + `<div class="bn-pi-kpi"><span>${esc(t("bench.perStream"))}</span><b>${s.meanDecodeTps > 0 ? s.meanDecodeTps.toFixed(1) : "-"} <small>tok/s</small></b></div>`
        + `<div class="bn-pi-kpi"><span>${esc(t("bench.piMaxTtft"))} / ${esc(t("bench.piMeanTtft"))}</span><b class="${maxTtftCls.trim()}">${fmtTtft(s.maxTtftMs)} <small>/ ${fmtTtft(s.meanTtftMs)}</small></b></div>`
        + `<div class="bn-pi-kpi"><span>${esc(t("bench.cached"))} · ${s.wallSec > 0 ? `${s.wallSec.toFixed(1)}s` : "-"}</span><b>${hitPct} <small>${s.totalCompletionTokens ? `${s.totalCompletionTokens} tok` : ""}</small></b></div>`
        + `</div>`;
      const maxRate = Math.max(1, ...job.results.map(r => r.decodeTps || 0));
      const phaseLabel = p => p === "wait" ? t("bench.piPhaseWait")
        : p === "prefill" ? t("bench.piPhasePrefill")
        : p === "think" ? t("bench.piPhaseThink")
        : p === "write" ? t("bench.piPhaseWrite")
        : p === "done" ? t("bench.piPhaseDone") : t("bench.piPhaseFail");
      const cards = job.results.map(r => {
        const failed = r.phase === "fail";
        const pfPct = (r.phase === "prefill" && r.promptTokens > 0)
          ? Math.max(3, Math.min(100, Math.round(((r.prefillDone || 0) / r.promptTokens) * 100)))
          : 0;
        const pct = failed ? 0 : (r.phase === "prefill" ? pfPct : Math.max(3, Math.round(((r.decodeTps || 0) / maxRate) * 100)));
        const toks = r.completionTokens || r.estTokens || 0;
        const hitPctSlot = r.promptTokens > 0 ? Math.round(((r.cachedTokens || 0) / r.promptTokens) * 100) : 0;
        const cacheInfo = r.promptTokens > 0
          ? `<span>${esc(t("bench.cached"))} <strong>${(r.cachedTokens || 0).toLocaleString()}/${r.promptTokens.toLocaleString()} (${hitPctSlot}%)</strong></span>`
          : "";
        const pfProgInfo = (r.phase === "prefill" && r.promptTokens > 0 && r.prefillDone > 0)
          ? `<span>${esc(t("bench.prefillRate"))} <strong>${r.prefillDone.toLocaleString()}/${r.promptTokens.toLocaleString()}</strong></span>`
          : "";
        const tokInfo = toks > 0
          ? `<span><strong>${toks}</strong> tok (${esc(t("bench.piThinkTok"))} ${r.reasoningTokens || 0} / ${esc(t("bench.piContentTok"))} ${r.contentTokens || 0}${r.codeLines > 0 ? ` · ~${r.codeLines}${esc(t("bench.piLines"))}` : ""})</span>`
          : "";
        const finHtml = r.finishReason ? `<span><strong>${esc(r.finishReason)}</strong></span>` : "";
        const pfComputed = Math.max(0, (r.prefillDone || r.promptTokens || 0) - (r.cachedTokens || 0));
        const preSpeedHtml = (r.prefillTps > 0 && pfComputed >= 256)
          ? `<div class="bn-met"><span>${esc(t("bench.prefillRate"))}</span><b>${Math.round(r.prefillTps).toLocaleString()}<small>tok/s</small></b></div>`
          : "";
        return `<article class="bn-card${failed ? " fail" : ""}">`
          + `<div class="bn-card-top">`
          + `<div class="bn-load"><span class="bn-pi-tag ${esc(r.phase)}">${esc(phaseLabel(r.phase))}</span><div class="bn-facts">`
          + `<span><strong>${esc(r.title)}</strong></span>`
          + `<span>${esc(t("bench.ttft"))} <strong${r.ttftMs >= 5000 ? ' style="color:var(--err)"' : ""}>${fmtTtft(r.ttftMs)}</strong></span>`
          + (r.ttfcMs > 0 ? `<span>${esc(t("bench.piTtfc"))} <strong>${fmtTtft(r.ttfcMs)}</strong></span>` : "")
          + `${pfProgInfo}${cacheInfo}${tokInfo}${finHtml}`
          + `</div></div>`
          + `<div class="bn-speeds">`
          + `${preSpeedHtml}`
          + `<div class="bn-met"><span>${esc(t("bench.perStream"))}</span><b class="hot">${r.decodeTps > 0 ? r.decodeTps.toFixed(1) : "-"}<small>tok/s</small></b></div>`
          + `</div></div>`
          + (failed ? `<div class="bn-hint" style="color:var(--err)">${esc(r.error || "failed")}</div>` : `<div class="bn-bar"><i style="width:${pct}%"></i></div>`)
          + (r.tail && !failed ? `<pre class="bn-pi-tail">${esc(r.tail)}</pre>` : "")
          + `</article>`;
      }).join("");
      return statusBar + sumHtml + `<div class="bn-list">${cards}</div>`;
    }

    if (job.kind === "decode") {
      const maxRate = Math.max(1, ...job.results.map(r => r.aggregateDecodeTps || 0));
      const cards = job.results.map(r => {
        const failed = r.streamsOk === 0;
        const pct = failed ? 0 : Math.max(3, Math.round((r.aggregateDecodeTps / maxRate) * 100));
        const alHtml = r.al > 0 ? `<span>AL <strong>${r.al.toFixed(2)}</strong></span>` : "";
        const ctxHtml = r.contextTokens > 0
          ? `<span>ctx <strong>${fmtSize(r.contextTokens)}</strong>${r.warmed && r.cachedTokens > 0 ? ` · ${esc(t("bench.cached"))}` : ""}</span>`
          : "";
        return `<article class="bn-card${failed ? " fail" : ""}">`
          + `<div class="bn-card-top">`
          + `<div class="bn-load"><span class="bn-badge">×${r.concurrency}</span><div class="bn-facts">`
          + `${ctxHtml}<span>${esc(t("bench.ttft"))} <strong>${fmtTtft(r.meanTtftMs)}</strong></span>`
          + `<span><strong>${r.streamsOk}/${r.streamsOk + r.streamsFailed}</strong> ${esc(t("bench.streams"))}</span>${alHtml}`
          + `</div></div>`
          + `<div class="bn-speeds">`
          + `<div class="bn-met"><span>${esc(t("bench.aggregate"))}</span><b class="hot">${failed ? "-" : r.aggregateDecodeTps.toFixed(1)}<small>tok/s</small></b></div>`
          + `<div class="bn-met"><span>${esc(t("bench.perStream"))}</span><b>${failed ? "-" : r.meanDecodeTps.toFixed(1)}<small>tok/s</small></b></div>`
          + `</div></div>`
          + (failed ? `<div class="bn-hint" style="color:var(--err)">${esc(r.error || "failed")}</div>` : `<div class="bn-bar"><i style="width:${pct}%"></i></div>`)
          + `</article>`;
      }).join("");
      return statusBar + `<div class="bn-list">${cards}</div>`;
    }

    const maxPre = Math.max(1, ...job.results.map(r => r.prefillTps || 0));
    const cards = job.results.map(r => {
      const failed = Boolean(r.error) || !(r.prefillTps > 0);
      const pct = failed ? 0 : Math.max(3, Math.round((r.prefillTps / maxPre) * 100));
      return `<article class="bn-card${failed ? " fail" : ""}">`
        + `<div class="bn-card-top">`
        + `<div class="bn-load"><span class="bn-badge">${esc(fmtSize(r.targetTokens))}</span><div class="bn-facts">`
        + `<span><strong>${r.promptTokens ? r.promptTokens.toLocaleString() : "-"}</strong> tok</span>`
        + `<span>cached <strong>${r.cachedTokens || 0}</strong></span>`
        + `</div></div>`
        + `<div class="bn-speeds">`
        + `<div class="bn-met"><span>${esc(t("bench.prefillRate"))}</span><b class="hot">${failed ? "-" : r.prefillTps.toFixed(1)}<small>tok/s</small></b></div>`
        + `<div class="bn-met"><span>${esc(t("bench.ttft"))}</span><b>${fmtTtft(r.ttftMs)}</b></div>`
        + `</div></div>`
        + (failed ? `<div class="bn-hint" style="color:var(--err)">${esc(r.error || "failed")}</div>` : `<div class="bn-bar"><i style="width:${pct}%"></i></div>`)
        + `</article>`;
    }).join("");
    return statusBar + `<div class="bn-list">${cards}</div>`;
  }

  function renderResultsOnly() {
    if (!state.root) return;
    const box = state.root.querySelector("#bn-res");
    if (!box) return;
    const st = box.scrollTop;
    box.innerHTML = renderResultsHtml();
    box.scrollTop = st;
    const copyBtn = box.querySelector("#bn-copy");
    if (copyBtn) copyBtn.onclick = () => copyText(buildShareText(state.activeJob));
  }

  function renderHistoryHtml() {
    const rows = state.history.map(h => {
      const peak = h.kind === "pi"
        ? (h.summary?.aggregateDecodeTps || 0)
        : h.kind === "decode"
        ? Math.max(0, ...(h.results || []).map(r => r.aggregateDecodeTps || 0))
        : Math.max(0, ...(h.results || []).map(r => r.prefillTps || 0));
      const label = h.kind === "pi"
        ? `×${h.config?.concurrency || 4} · ${h.config?.reasoning || "low"} · maxTTFT ${fmtTtft(h.summary?.maxTtftMs)}`
        : h.kind === "decode"
        ? `×${(h.config?.concurrency || []).join(",")}`
        : (h.config?.sizes || []).map(fmtSize).join(",");
      const kindTag = h.kind === "pi" ? "PI" : h.kind === "decode" ? "DEC" : "PRE";
      const active = state.activeJob && state.activeJob.id === h.id;
      return `<button type="button" class="bn-hrow" data-hid="${esc(h.id)}" aria-current="${active}">`
        + `<div class="bn-hrow-top"><span>${fmtTime(h.startedAt)} · ${kindTag}</span><b>${peak > 0 ? `${peak.toFixed(1)} tok/s` : "-"}</b></div>`
        + `<div class="bn-hrow-sub">${esc(label)}</div></button>`;
    }).join("");
    return `<h3>${esc(t("bench.history"))} <span>${state.history.length}</span></h3>`
      + (rows || `<div class="qnone">-</div>`)
      + (state.history.length ? `<button type="button" class="bn-btn" id="bn-clear-hist" style="margin-top:6px">${esc(t("bench.clearHistory"))}</button>` : "");
  }

  function render() {
    const root = state.root;
    if (!root) return;
    const dis = state.running ? " disabled" : "";

    let cfgBody = "";
    if (state.mode === "decode") {
      const cChips = CONCURRENCY_OPTIONS.map(c => {
        const on = state.concurrency.includes(c);
        return `<button type="button" class="bn-chip" data-c="${c}" aria-pressed="${on}"${dis}>×${c}</button>`;
      }).join("");
      const ctxChips = START_CTX_PRESETS.filter(n => n === 0 || n <= state.maxContext - 1024).map(n => {
        const on = state.startCtx === n;
        return `<button type="button" class="bn-chip" data-sctx="${n}" aria-pressed="${on}"${dis}>${esc(fmtSize(n))}</button>`;
      }).join("");
      const overSlots = state.concurrency.some(c => c > state.maxSlots);
      const thinkChips = THINKING_LEVELS.map(lv => {
        const on = state.thinkingLevel === lv;
        return `<button type="button" class="bn-chip" data-think="${lv}" aria-pressed="${on}"${dis}>${esc(lv)}</button>`;
      }).join("");
      cfgBody = `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.concurrency"))}</span><div class="bn-chips">${cChips}</div>`
        + (overSlots ? `<span class="bn-hint">${esc(t("bench.queueNote", { slots: state.maxSlots }))}</span>` : "")
        + `</div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-ptype">${esc(t("bench.promptType"))}</label>`
        + `<select class="bn-sel" id="bn-ptype"${dis}>`
        + `<option value="code"${state.promptType === "code" ? " selected" : ""}>${esc(t("bench.typeCode"))}</option>`
        + `<option value="structured"${state.promptType === "structured" ? " selected" : ""}>${esc(t("bench.typeStructured"))}</option>`
        + `<option value="prose"${state.promptType === "prose" ? " selected" : ""}>${esc(t("bench.typeProse"))}</option>`
        + `<option value="json"${state.promptType === "json" ? " selected" : ""}>${esc(t("bench.typeJson"))}</option>`
        + `</select></div>`
        + `<div class="bn-row2">`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-maxtok">${esc(t("bench.maxTokens"))}</label><input class="bn-in" id="bn-maxtok" type="number" min="32" max="4096" step="32" value="${state.maxTokens}"${dis}></div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-temp">${esc(t("bench.temperature"))}</label><input class="bn-in" id="bn-temp" type="number" min="0" max="2" step="0.1" value="${state.temperature}"${dis}></div>`
        + `</div>`
        + `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.thinkingLevel"))}</span><div class="bn-chips">${thinkChips}</div></div>`
        + `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.startCtx"))}</span><div class="bn-chips">${ctxChips}</div></div>`
        + `<div class="bn-grp"><label class="bn-check"><input type="checkbox" id="bn-flush"${state.flushCache ? " checked" : ""}${dis}><span>${esc(t("bench.flushCache"))}</span></label></div>`;
    } else if (state.mode === "pi") {
      const pChips = PI_CONCURRENCY_OPTIONS.map(c => {
        const on = state.piConcurrency === c;
        return `<button type="button" class="bn-chip" data-pic="${c}" aria-pressed="${on}"${dis}>×${c}</button>`;
      }).join("");
      const piOverSlots = state.piConcurrency > state.maxSlots;
      cfgBody = `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.piConcurrency"))}</span><div class="bn-chips">${pChips}</div>`
        + `<span class="bn-hint">${esc(piOverSlots ? t("bench.queueNote", { slots: state.maxSlots }) : t("bench.piBrowserNote"))}</span></div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-pi-prefix">${esc(t("bench.piPrefix"))}</label>`
        + `<select class="bn-sel" id="bn-pi-prefix"${dis}>`
        + `<option value="realistic20k"${state.piPrefixMode === "realistic20k" ? " selected" : ""}>${esc(t("bench.piPrefix20k"))}</option>`
        + `<option value="light2k"${state.piPrefixMode === "light2k" ? " selected" : ""}>${esc(t("bench.piPrefix2k"))}</option>`
        + `<option value="zero"${state.piPrefixMode === "zero" ? " selected" : ""}>${esc(t("bench.piPrefix0"))}</option>`
        + `</select></div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-pi-cache">${esc(t("bench.piCache"))}</label>`
        + `<select class="bn-sel" id="bn-pi-cache"${dis}>`
        + `<option value="cold_shared"${state.piCacheMode === "cold_shared" ? " selected" : ""}>${esc(t("bench.piCacheCold"))}</option>`
        + `<option value="warm_shared"${state.piCacheMode === "warm_shared" ? " selected" : ""}>${esc(t("bench.piCacheWarm"))}</option>`
        + `<option value="keep"${state.piCacheMode === "keep" ? " selected" : ""}>${esc(t("bench.piCacheKeep"))}</option>`
        + `</select></div>`
        + `<div class="bn-row2">`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-pi-eff">${esc(t("bench.piReasoning"))}</label>`
        + `<select class="bn-sel" id="bn-pi-eff"${dis}>`
        + `<option value="low"${state.piReasoning === "low" ? " selected" : ""}>${esc(t("bench.piEffortLow"))}</option>`
        + `<option value="medium"${state.piReasoning === "medium" ? " selected" : ""}>${esc(t("bench.piEffortMedium"))}</option>`
        + `<option value="high"${state.piReasoning === "high" ? " selected" : ""}>${esc(t("bench.piEffortHigh"))}</option>`
        + `<option value="off"${state.piReasoning === "off" ? " selected" : ""}>${esc(t("bench.piEffortOff"))}</option>`
        + `</select></div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-pi-maxtok">${esc(t("bench.maxTokens"))}</label><input class="bn-in" id="bn-pi-maxtok" type="number" min="256" max="32768" step="256" value="${state.piMaxTokens}"${dis}></div>`
        + `</div>`
        + `<label class="bn-check"><input type="checkbox" id="bn-pi-notools"${state.piNoTools ? " checked" : ""}${dis}><span>${esc(t("bench.piNoTools"))}</span></label>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-pi-prompt">${esc(t("bench.piPrompt"))}</label>`
        + `<textarea class="bn-ta" id="bn-pi-prompt" placeholder="${esc(t("bench.piPromptPh"))}"${dis}>${esc(state.piPrompt)}</textarea></div>`;
    } else {
      const sChips = state.prefillOptions.map(sz => {
        const fits = sz <= state.maxContext;
        const on = fits && state.prefillSizes.includes(sz);
        return `<button type="button" class="bn-chip" data-psz="${sz}" aria-pressed="${on}"${!fits || state.running ? " disabled" : ""}>${esc(fmtSize(sz))}</button>`;
      }).join("");
      cfgBody = `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.contextSizes"))}</span><div class="bn-chips">${sChips}</div></div>`
        + `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.customSize"))}</span>`
        + `<div class="bn-custom"><input class="bn-in" id="bn-custom-sz" type="text" placeholder="e.g. 96k, 200k"${dis}>`
        + `<button type="button" class="bn-btn" id="bn-add-sz"${dis}>${esc(t("bench.add"))}</button></div></div>`;
    }

    const canRun = state.mode === "pi" ? state.piConcurrency > 0
      : state.mode === "decode" ? state.concurrency.length > 0 : state.prefillSizes.length > 0;
    const actionBtn = state.running
      ? `<button type="button" class="bn-btn danger" id="bn-cancel">${esc(t("bench.cancel"))}</button>`
      : `<button type="button" class="bn-btn primary" id="bn-run"${canRun ? "" : " disabled"}>${esc(t("bench.run"))}</button>`;

    root.innerHTML = `<div class="bn">`
      + `<div class="bn-cfg">`
      + `<div class="bn-mode" role="group">`
      + `<button type="button" data-mode="decode" aria-pressed="${state.mode === "decode"}"${dis}>${esc(t("bench.decode"))}</button>`
      + `<button type="button" data-mode="prefill" aria-pressed="${state.mode === "prefill"}"${dis}>${esc(t("bench.prefill"))}</button>`
      + `<button type="button" data-mode="pi" aria-pressed="${state.mode === "pi"}"${dis}>${esc(t("bench.pi"))}</button>`
      + `</div>`
      + cfgBody
      + `<div class="bn-acts">${actionBtn}</div>`
      + `</div>`
      + `<div class="bn-res" id="bn-res">${renderResultsHtml()}</div>`
      + `<aside class="bn-hist" id="bn-hist">${renderHistoryHtml()}</aside>`
      + `</div>`;

    // Wire events cleanly
    root.querySelectorAll("[data-mode]").forEach(b => {
      b.onclick = () => { if (!state.running) { state.mode = b.dataset.mode; render(); } };
    });
    root.querySelectorAll("[data-c]").forEach(b => {
      b.onclick = () => {
        const c = Number(b.dataset.c);
        state.concurrency = state.concurrency.includes(c)
          ? state.concurrency.filter(x => x !== c)
          : [...state.concurrency, c].sort((a, b) => a - b);
        render();
      };
    });
    root.querySelectorAll("[data-sctx]").forEach(b => {
      b.onclick = () => { state.startCtx = Number(b.dataset.sctx); render(); };
    });
    root.querySelectorAll("[data-think]").forEach(b => {
      b.onclick = () => { state.thinkingLevel = b.dataset.think || "off"; render(); };
    });
    root.querySelectorAll("[data-psz]").forEach(b => {
      b.onclick = () => {
        const sz = Number(b.dataset.psz);
        state.prefillSizes = state.prefillSizes.includes(sz)
          ? state.prefillSizes.filter(x => x !== sz)
          : [...state.prefillSizes, sz].sort((a, b) => a - b);
        render();
      };
    });
    const pt = root.querySelector("#bn-ptype");
    if (pt) pt.onchange = () => { state.promptType = pt.value; };
    const mt = root.querySelector("#bn-maxtok");
    if (mt) mt.onchange = () => { state.maxTokens = Math.max(32, Math.min(4096, Math.round(Number(mt.value) || 256))); mt.value = state.maxTokens; };
    const tp = root.querySelector("#bn-temp");
    if (tp) tp.onchange = () => { state.temperature = Math.max(0, Math.min(2, Number(tp.value) || 0)); tp.value = state.temperature; };
    const fl = root.querySelector("#bn-flush");
    if (fl) fl.onchange = () => { state.flushCache = fl.checked; };

    const addCustom = () => {
      const inp = root.querySelector("#bn-custom-sz");
      if (!inp) return;
      const n = parseSize(inp.value, state.maxContext);
      if (!n) return;
      if (!state.prefillOptions.includes(n)) state.prefillOptions = [...state.prefillOptions, n].sort((a, b) => a - b);
      if (!state.prefillSizes.includes(n)) state.prefillSizes = [...state.prefillSizes, n].sort((a, b) => a - b);
      render();
    };
    const addBtn = root.querySelector("#bn-add-sz");
    if (addBtn) addBtn.onclick = addCustom;
    const custInp = root.querySelector("#bn-custom-sz");
    if (custInp) custInp.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); addCustom(); } };

    root.querySelectorAll("[data-pic]").forEach(b => {
      b.onclick = () => { state.piConcurrency = Number(b.dataset.pic); render(); };
    });
    const pipf = root.querySelector("#bn-pi-prefix");
    if (pipf) pipf.onchange = () => { state.piPrefixMode = pipf.value; };
    const picm = root.querySelector("#bn-pi-cache");
    if (picm) picm.onchange = () => { state.piCacheMode = picm.value; };
    const pief = root.querySelector("#bn-pi-eff");
    if (pief) pief.onchange = () => { state.piReasoning = pief.value; };
    const pimt = root.querySelector("#bn-pi-maxtok");
    if (pimt) pimt.onchange = () => { state.piMaxTokens = Math.max(256, Math.min(32768, Math.round(Number(pimt.value) || 16384))); pimt.value = state.piMaxTokens; };
    const pint = root.querySelector("#bn-pi-notools");
    if (pint) pint.onchange = () => { state.piNoTools = pint.checked; };
    const pipr = root.querySelector("#bn-pi-prompt");
    if (pipr) pipr.oninput = () => { state.piPrompt = pipr.value; };

    const runBtn = root.querySelector("#bn-run");
    if (runBtn) runBtn.onclick = () => (state.mode === "pi" ? startPiRun() : state.mode === "decode" ? startDecodeRun() : startPrefillRun());
    const cancelBtn = root.querySelector("#bn-cancel");
    if (cancelBtn) cancelBtn.onclick = () => state.abortCtrl?.abort();
    const copyBtn = root.querySelector("#bn-copy");
    if (copyBtn) copyBtn.onclick = () => copyText(buildShareText(state.activeJob));
    const clearBtn = root.querySelector("#bn-clear-hist");
    if (clearBtn) clearBtn.onclick = () => {
      state.history = [];
      saveHistory([]);
      if (!state.running) state.activeJob = null;
      render();
    };
    root.querySelectorAll("[data-hid]").forEach(b => {
      b.onclick = () => {
        if (state.running) return;
        const found = state.history.find(x => x.id === b.dataset.hid);
        if (found) { state.activeJob = found; render(); }
      };
    });
  }

  window.PICO_BENCH = {
    isRunning: () => state.running,
    sync: snapshot => {
      if (!snapshot) return;
      const eng = snapshot.engine || {};
      if (eng.model) state.serverModel = eng.model;
      if (eng.max_slots) state.maxSlots = eng.max_slots;
      if (eng.max_context) state.maxContext = eng.max_context;
    },
    mount: (el, snapshot) => {
      window.PICO_BENCH.sync(snapshot);
      state.root = el;
      if (!state.mounted) {
        state.mounted = true;
        render();
      }
    },
  };
})();
