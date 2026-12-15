from pathlib import Path

srv_path = Path("<build-host>/Thor-pico-v021-mm-20261207/server.py")
src = srv_path.read_text(encoding="utf-8")

def sub(old: str, new: str, expected: int = 1):
    global src
    cnt = src.count(old)
    if cnt != expected:
        raise RuntimeError(f"server.py match count={cnt} (expected {expected}) for:\n{old[:240]}")
    src = src.replace(old, new)

# 1. imports + vision special tokens
sub(
    "import socket\nimport sys\nimport time\nimport uuid",
    "import socket\nimport struct\nimport sys\nimport time\nimport urllib.request\nimport uuid",
)
sub(
    "TOK_ENDOFTEXT = 248044\nTOK_IM_START  = 248045\nTOK_IM_END    = 248046",
    "TOK_ENDOFTEXT    = 248044\nTOK_IM_START     = 248045\nTOK_IM_END       = 248046\nTOK_VISION_START = 248053\nTOK_VISION_END   = 248054\nTOK_IMAGE_PAD    = 248056",
)

# 2. VisionWorkerClient + image extractors + expand_mm_tokens_and_mrope before PicoEngineClient
mm_helpers = '''
class VisionWorkerClient:
    """Async client to qwen4-vision-worker Unix domain socket (TRT Qwen3VLViTRunner)."""

    def __init__(self, sock_path: str):
        self.sock_path = sock_path
        self._last_alive_ts: float = 0.0

    async def ping(self) -> bool:
        now = time.monotonic()
        if os.path.exists(self.sock_path) and (now - self._last_alive_ts) < 5.0:
            return True
        try:
            reader, writer = await asyncio.open_unix_connection(self.sock_path)
            writer.write(struct.pack("<I", 0))
            await writer.drain()
            raw = await asyncio.wait_for(reader.readexactly(4), timeout=5.0)
            writer.close()
            await writer.wait_closed()
            ok = struct.unpack("<i", raw)[0] == 0
            if ok:
                self._last_alive_ts = time.monotonic()
            return ok
        except Exception:
            return False

    async def encode_images(self, images_bytes: list[bytes]) -> tuple[list[tuple[int, int, int, int]], bytes]:
        reader, writer = await asyncio.open_unix_connection(self.sock_path, limit=64 * 1024 * 1024)
        try:
            writer.write(struct.pack("<I", len(images_bytes)))
            for img in images_bytes:
                writer.write(struct.pack("<I", len(img)))
                writer.write(img)
            await writer.drain()

            status = struct.unpack("<i", await reader.readexactly(4))[0]
            if status != 0:
                err_len = struct.unpack("<I", await reader.readexactly(4))[0]
                err_msg = (await reader.readexactly(err_len)).decode("utf-8", errors="replace") if err_len else "unknown vision error"
                raise RuntimeError(f"qwen4-vision-worker failed: {err_msg}")

            n_spans = struct.unpack("<I", await reader.readexactly(4))[0]
            spans: list[tuple[int, int, int, int]] = []
            for _ in range(n_spans):
                spans.append(struct.unpack("<4i", await reader.readexactly(16)))
            total_toks, hidden_size = struct.unpack("<II", await reader.readexactly(8))
            if hidden_size != 2048:
                raise RuntimeError(f"unexpected vision hidden_size={hidden_size}, expected 2048")
            embeds_bytes = await reader.readexactly(total_toks * hidden_size * 2) if total_toks > 0 else b""
            self._last_alive_ts = time.monotonic()
            return spans, embeds_bytes
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


def _extract_image_sources(messages: list[dict]) -> list[str]:
    srcs: list[str] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype not in ("image", "image_url"):
                continue
            src = None
            iu = part.get("image_url")
            if isinstance(iu, dict):
                src = iu.get("url")
            elif isinstance(iu, str):
                src = iu
            if src is None:
                im = part.get("image")
                if isinstance(im, dict):
                    src = im.get("url")
                elif isinstance(im, str):
                    src = im
            if src is None and isinstance(part.get("url"), str):
                src = part.get("url")
            if src is None and isinstance(part.get("source"), dict):
                s = part["source"]
                if s.get("type") == "base64" and s.get("data"):
                    mt = s.get("media_type") or "image/png"
                    src = f"data:{mt};base64,{s['data']}"
                elif s.get("type") == "url" and s.get("url"):
                    src = s["url"]
            if not src or not isinstance(src, str):
                raise ValueError(f"unsupported image part payload: {part!r}")
            srcs.append(src)
    return srcs


def _load_image_bytes(src: str) -> bytes:
    if src.startswith("data:"):
        comma = src.find(",")
        if comma < 0:
            raise ValueError("invalid data URI image")
        meta = src[:comma].lower()
        payload = src[comma + 1 :]
        if ";base64" in meta:
            return base64.b64decode(payload, validate=False)
        return payload.encode("utf-8")
    if src.startswith("file://"):
        return Path(src[7:]).read_bytes()
    if src.startswith("http://") or src.startswith("https://"):
        req = urllib.request.Request(src, headers={"User-Agent": "pico-qwen4/1.0"})
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            return resp.read()
    p = Path(src)
    if p.is_file():
        return p.read_bytes()
    return base64.b64decode(src, validate=False)


def expand_mm_tokens_and_mrope(
    base_ids: list[int],
    spans: list[tuple[int, int, int, int]],
    embeds_bytes: bytes,
) -> tuple[list[int], bytes]:
    expanded: list[int] = []
    mrope: list[int] = []
    last_text_start = 0
    start_idx = 0
    span_idx = 0
    total_img_toks = 0
    n = len(base_ids)
    i = 0

    while i < n:
        if base_ids[i] == TOK_VISION_START and i + 1 < n and base_ids[i + 1] == TOK_IMAGE_PAD:
            if span_idx >= len(spans):
                raise RuntimeError(f"more <|vision_start|><|image_pad|> placeholders than encoded image spans ({len(spans)})")
            text_len = (i + 1) - last_text_start
            for j in range(text_len):
                expanded.append(base_ids[last_text_start + j])
                p = start_idx + j
                mrope.extend((p, p, p))
            gt, gh, gw, ntok = spans[span_idx]
            span_idx += 1
            if gt * gh * gw != ntok or ntok <= 0:
                raise RuntimeError(f"invalid vision span {(gt, gh, gw, ntok)}")
            base_p = start_idx + text_len
            for t in range(gt):
                for h in range(gh):
                    for w in range(gw):
                        expanded.append(TOK_IMAGE_PAD)
                        mrope.extend((base_p + t, base_p + h, base_p + w))
            total_img_toks += ntok
            start_idx += text_len + max(gt, gh, gw)
            last_text_start = i + 2
            i += 2
        else:
            i += 1

    if span_idx != len(spans):
        raise RuntimeError(f"unused image spans: used {span_idx} of {len(spans)}")
    rem = n - last_text_start
    for j in range(rem):
        expanded.append(base_ids[last_text_start + j])
        p = start_idx + j
        mrope.extend((p, p, p))

    if total_img_toks * 2048 * 2 != len(embeds_bytes):
        raise RuntimeError(f"vision embed byte size mismatch: {len(embeds_bytes)} vs {total_img_toks * 4096}")

    mrope_delta = (start_idx + rem) - len(expanded)
    hdr = struct.pack("<iII", mrope_delta, len(expanded), total_img_toks)
    pos_arr = array.array("i", mrope)
    if sys.byteorder != "little":
        pos_arr.byteswap()
    mm_payload = hdr + pos_arr.tobytes() + embeds_bytes
    return expanded, mm_payload


class PicoEngineClient:'''
sub("class PicoEngineClient:", mm_helpers)

# 3. stream_generate MMREQ support
sub(
    "        presence_penalty: float = 0.0,\n"
    "        frequency_penalty: float = 0.0,\n"
    "        repetition_penalty: float = 1.0,\n"
    "    ):\n"
    "        req_id = uuid.uuid4().hex[:12]\n"
    "        use_ascii = os.environ.get(\"PICO_IPC_ASCII\", \"0\") == \"1\"\n\n"
    "        def _build_cmd() -> bytes:\n"
    "            if use_ascii and presence_penalty == 0.0 and frequency_penalty == 0.0 and repetition_penalty == 1.0:\n"
    "                stop_csv = \",\".join(str(x) for x in stop_ids) if stop_ids else \"-\"\n"
    "                prompt_csv = \",\".join(map(str, prompt_ids))\n"
    "                return f\"REQ {req_id} {max_tokens} {temperature:.6f} {top_p:.6f} {top_k} {seed} {stop_csv} {prompt_csv}\\n\".encode(\"ascii\")",
    "        presence_penalty: float = 0.0,\n"
    "        frequency_penalty: float = 0.0,\n"
    "        repetition_penalty: float = 1.0,\n"
    "        mm_payload: bytes | None = None,\n"
    "    ):\n"
    "        req_id = uuid.uuid4().hex[:12]\n"
    "        use_ascii = os.environ.get(\"PICO_IPC_ASCII\", \"0\") == \"1\"\n"
    "        mm_path = f\"/dev/shm/pico_mm_{req_id}.bin\" if mm_payload is not None else None\n\n"
    "        def _build_cmd() -> bytes:\n"
    "            if mm_payload is not None and mm_path is not None:\n"
    "                stop_csv = \",\".join(str(x) for x in stop_ids) if stop_ids else \"-\"\n"
    "                prompt_csv = \",\".join(map(str, prompt_ids))\n"
    "                Path(mm_path).write_bytes(mm_payload)\n"
    "                return f\"MMREQ {req_id} {max_tokens} {temperature:.6f} {top_p:.6f} {top_k} {seed} {stop_csv} {prompt_csv} {mm_path}\\n\".encode(\"ascii\")\n"
    "            if use_ascii and presence_penalty == 0.0 and frequency_penalty == 0.0 and repetition_penalty == 1.0:\n"
    "                stop_csv = \",\".join(str(x) for x in stop_ids) if stop_ids else \"-\"\n"
    "                prompt_csv = \",\".join(map(str, prompt_ids))\n"
    "                return f\"REQ {req_id} {max_tokens} {temperature:.6f} {top_p:.6f} {top_k} {seed} {stop_csv} {prompt_csv}\\n\".encode(\"ascii\")",
)
sub(
    "        cmd_bytes = await asyncio.to_thread(_build_cmd)\n"
    "        if cancel_event is not None and cancel_event.is_set():\n"
    "            return",
    "        cmd_bytes = await asyncio.to_thread(_build_cmd)\n"
    "        if cancel_event is not None and cancel_event.is_set():\n"
    "            if mm_path is not None:\n"
    "                try:\n"
    "                    os.unlink(mm_path)\n"
    "                except OSError:\n"
    "                    pass\n"
    "            return",
)
sub(
    "            if cancel_task is not None and not cancel_task.done():\n"
    "                cancel_task.cancel()\n"
    "                try:\n"
    "                    await cancel_task\n"
    "                except BaseException:\n"
    "                    pass\n"
    "            writer.close()",
    "            if cancel_task is not None and not cancel_task.done():\n"
    "                cancel_task.cancel()\n"
    "                try:\n"
    "                    await cancel_task\n"
    "                except BaseException:\n"
    "                    pass\n"
    "            if mm_path is not None:\n"
    "                try:\n"
    "                    os.unlink(mm_path)\n"
    "                except OSError:\n"
    "                    pass\n"
    "            writer.close()",
)

# 4. Anthropic message image support
sub(
    "            user_texts = []\n"
    "            for blk in content:\n"
    "                if not isinstance(blk, dict):\n"
    "                    continue\n"
    "                bt = blk.get(\"type\")\n"
    "                if bt == \"tool_result\":\n"
    "                    rc = blk.get(\"content\", \"\")\n"
    "                    if isinstance(rc, list):\n"
    "                        rc = \"\\n\".join(x.get(\"text\", \"\") for x in rc if isinstance(x, dict) and x.get(\"type\") == \"text\")\n"
    "                    msgs.append(\n"
    "                        {\n"
    "                            \"role\": \"tool\",\n"
    "                            \"tool_call_id\": blk.get(\"tool_use_id\", \"\"),\n"
    "                            \"content\": str(rc),\n"
    "                        }\n"
    "                    )\n"
    "                elif bt == \"text\":\n"
    "                    user_texts.append(blk.get(\"text\", \"\"))\n"
    "            if user_texts:\n"
    "                msgs.append({\"role\": \"user\", \"content\": \"\".join(user_texts)})",
    "            user_parts: list[dict] = []\n"
    "            has_img = False\n"
    "            for blk in content:\n"
    "                if not isinstance(blk, dict):\n"
    "                    continue\n"
    "                bt = blk.get(\"type\")\n"
    "                if bt == \"tool_result\":\n"
    "                    if user_parts:\n"
    "                        msgs.append({\"role\": \"user\", \"content\": user_parts if has_img else \"\".join(p[\"text\"] for p in user_parts)})\n"
    "                        user_parts, has_img = [], False\n"
    "                    rc = blk.get(\"content\", \"\")\n"
    "                    if isinstance(rc, list):\n"
    "                        rc = \"\\n\".join(x.get(\"text\", \"\") for x in rc if isinstance(x, dict) and x.get(\"type\") == \"text\")\n"
    "                    msgs.append(\n"
    "                        {\n"
    "                            \"role\": \"tool\",\n"
    "                            \"tool_call_id\": blk.get(\"tool_use_id\", \"\"),\n"
    "                            \"content\": str(rc),\n"
    "                        }\n"
    "                    )\n"
    "                elif bt == \"text\":\n"
    "                    user_parts.append({\"type\": \"text\", \"text\": blk.get(\"text\", \"\")})\n"
    "                elif bt in (\"image\", \"image_url\"):\n"
    "                    has_img = True\n"
    "                    user_parts.append(blk)\n"
    "            if user_parts:\n"
    "                msgs.append({\"role\": \"user\", \"content\": user_parts if has_img else \"\".join(p[\"text\"] for p in user_parts)})",
)

# 5. PicoHttpServer init, health, prepare_prompt_and_mm, handlers, CLI
sub(
    "    def __init__(self, model_dir: str, alias: str, sock_path: str, max_context: int = 262144):\n"
    "        self.alias = alias\n"
    "        self.max_context = max_context\n"
    "        self.tok = LightweightQwen4Tokenizer(model_dir)\n"
    "        self.enc_mod = load_encoding_qwen4(model_dir)\n"
    "        self.engine = PicoEngineClient(sock_path)",
    "    def __init__(self, model_dir: str, alias: str, sock_path: str, max_context: int = 262144, vision_sock: str = \"\"):\n"
    "        self.alias = alias\n"
    "        self.max_context = max_context\n"
    "        self.tok = LightweightQwen4Tokenizer(model_dir)\n"
    "        self.enc_mod = load_encoding_qwen4(model_dir)\n"
    "        self.engine = PicoEngineClient(sock_path)\n"
    "        self.vision = VisionWorkerClient(vision_sock) if vision_sock else None",
)
sub(
    "            if method == \"GET\" and path == \"/health\":\n"
    "                ok = await self.engine.ping()\n"
    "                await self.send_json(writer, 200 if ok else 503, {\"status\": \"ok\" if ok else \"unavailable\", \"model\": self.alias})",
    "            if method == \"GET\" and path == \"/health\":\n"
    "                ok = await self.engine.ping()\n"
    "                vis_ok = await self.vision.ping() if self.vision is not None else False\n"
    "                await self.send_json(writer, 200 if ok else 503, {\"status\": \"ok\" if ok else \"unavailable\", \"model\": self.alias, \"max_batch_size\": 4, \"in_flight_batching\": True, \"multimodal\": bool(vis_ok), \"context_cache\": True, \"streaming\": True, \"max_context\": self.max_context})",
)
sub(
    "    async def _send_sse_keepalive(self, writer: asyncio.StreamWriter):",
    "    async def prepare_prompt_and_mm(\n"
    "        self, messages: list[dict], tools: list[dict] | None, body: dict[str, Any]\n"
    "    ) -> tuple[list[int], bytes | None]:\n"
    "        base_ids = await asyncio.to_thread(self.render_prompt, messages, tools, body)\n"
    "        img_srcs = _extract_image_sources(messages)\n"
    "        if not img_srcs:\n"
    "            return base_ids, None\n"
    "        if self.vision is None:\n"
    "            raise RuntimeError(\"multimodal image input received but --vision-sock is not configured\")\n"
    "        img_bytes = await asyncio.to_thread(lambda: [_load_image_bytes(s) for s in img_srcs])\n"
    "        spans, embeds_bytes = await self.vision.encode_images(img_bytes)\n"
    "        return await asyncio.to_thread(expand_mm_tokens_and_mrope, base_ids, spans, embeds_bytes)\n\n"
    "    async def _send_sse_keepalive(self, writer: asyncio.StreamWriter):",
)

# OpenAI chat, Anthropic messages, OpenAI responses
sub(
    "        messages = self._apply_response_format(body.get(\"messages\") or [], body.get(\"response_format\"))\n"
    "        tools = body.get(\"tools\")\n"
    "        prompt_ids = await asyncio.to_thread(self.render_prompt, messages, tools, body)",
    "        messages = self._apply_response_format(body.get(\"messages\") or [], body.get(\"response_format\"))\n"
    "        tools = body.get(\"tools\")\n"
    "        prompt_ids, mm_payload = await self.prepare_prompt_and_mm(messages, tools, body)",
)
sub(
    "        messages, tools = anthropic_to_openai_messages(body)\n"
    "        prompt_ids = await asyncio.to_thread(self.render_prompt, messages, tools, body)",
    "        messages, tools = anthropic_to_openai_messages(body)\n"
    "        prompt_ids, mm_payload = await self.prepare_prompt_and_mm(messages, tools, body)",
)
sub(
    "        messages = self._apply_response_format(messages, fmt)\n"
    "        prompt_ids = await asyncio.to_thread(self.render_prompt, messages, tools, body)",
    "        messages = self._apply_response_format(messages, fmt)\n"
    "        prompt_ids, mm_payload = await self.prepare_prompt_and_mm(messages, tools, body)",
)
sub(
    "repetition_penalty=repetition_penalty,\n            ):",
    "repetition_penalty=repetition_penalty, mm_payload=mm_payload,\n            ):",
    expected=3,
)
sub(
    "repetition_penalty=repetition_penalty,\n        ):",
    "repetition_penalty=repetition_penalty, mm_payload=mm_payload,\n        ):",
    expected=3,
)
sub(
    "    srv = PicoHttpServer(args.model, args.alias, args.sock, max_context=args.max_context)",
    "    srv = PicoHttpServer(args.model, args.alias, args.sock, max_context=args.max_context, vision_sock=args.vision_sock)",
)
sub(
    "    print(\n        f\"[pico-qwen4-http] Serving '{args.alias}' on http://{args.host}:{args.port} -> {args.sock} (max_context={args.max_context})\",",
    "    print(\n        f\"[pico-qwen4-http] Serving '{args.alias}' on http://{args.host}:{args.port} -> {args.sock} vision={args.vision_sock or 'disabled'} (max_context={args.max_context})\",",
)
sub(
    "    ap.add_argument(\"--sock\", default=\"/tmp/pico-qwen4.sock\")",
    "    ap.add_argument(\"--sock\", default=\"/tmp/pico-qwen4.sock\")\n"
    "    ap.add_argument(\"--vision-sock\", default=\"/tmp/qwen4-vision.sock\")",
)

srv_path.write_text(src, encoding="utf-8")
print("SERVER_PY_PATCHED_OK")
