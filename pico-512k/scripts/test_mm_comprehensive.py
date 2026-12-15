import base64, concurrent.futures, io, json, time, urllib.request
from PIL import Image, ImageDraw, ImageFont

BASE = "http://<board>:8080"

def b64_file(path, max_dim=1024):
    im = Image.open(path).convert("RGB")
    orig_size = im.size
    if max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii"), orig_size, im.size

def call_oai(msgs, max_tok=160, stream=False, think=False):
    body = {
        "model": "qwen4-35b",
        "messages": msgs,
        "max_tokens": max_tok,
        "temperature": 0.0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=180) as r:
            o = json.loads(r.read().decode())
        dt = time.perf_counter() - t0
        m = o["choices"][0]["message"]
        txt = (m.get("content") or m.get("reasoning_content") or "").strip()
        return dt, o.get("usage", {}), txt
    else:
        ttft = None
        parts = []
        usage = {}
        with urllib.request.urlopen(req, timeout=180) as r:
            for raw in r:
                s = raw.decode("utf-8", errors="replace").strip()
                if not s.startswith("data:"):
                    continue
                p = s[5:].strip()
                if p == "[DONE]":
                    break
                o = json.loads(p)
                if o.get("usage"):
                    usage = o["usage"]
                ch = o.get("choices") or []
                if ch:
                    d = ch[0].get("delta") or {}
                    c = d.get("content") or ""
                    if c:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(c)
        return time.perf_counter() - t0, ttft, usage, "".join(parts).strip()

def call_ant_stream(msgs, max_tok=128):
    body = {
        "model": "qwen4-35b",
        "max_tokens": max_tok,
        "temperature": 0.0,
        "stream": True,
        "messages": msgs,
    }
    req = urllib.request.Request(
        f"{BASE}/v1/messages",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    t0 = time.perf_counter()
    ttft = None
    txt_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if not s.startswith("data:"):
                continue
            p = s[5:].strip()
            try:
                o = json.loads(p)
            except Exception:
                continue
            t = o.get("type")
            if t == "content_block_delta":
                delta = o.get("delta") or {}
                c = delta.get("text") or delta.get("thinking") or ""
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    if delta.get("text"):
                        txt_parts.append(delta["text"])
            elif t == "message_delta" and o.get("usage"):
                usage = o["usage"]
    return time.perf_counter() - t0, ttft, usage, "".join(txt_parts).strip()

print("=== 1. Real Chart/Dense-Text Image (benchmarks.png) ===")
b64_chart, osize, rsize = b64_file("<build-host>/Thor-pico-v021-mm-20261207/assets/benchmarks.png", 1024)
dt, u, txt = call_oai([{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_chart}"}},
    {"type": "text", "text": "请提取这张性能对比图表的标题、对比的引擎名称以及关键吞吐数字。"}
]}], max_tok=200, stream=False, think=False)
print(f"orig={osize} sent={rsize} wall={dt:.2f}s usage={u}")
print("reply:", txt[:300].replace("\n", " "))

print("\n=== 2. Real Scene Photo (cmp_kitchen.jpg) ===")
b64_scene, osize2, rsize2 = b64_file("<build-host>/<test-assets>/cmp_kitchen.jpg", 1024)
dt, u, txt = call_oai([{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_scene}"}},
    {"type": "text", "text": "简要描述这张图中展示的场景、人物特征和构图特点。"}
]}], max_tok=160, stream=False, think=False)
print(f"orig={osize2} sent={rsize2} wall={dt:.2f}s usage={u}")
print("reply:", txt[:300].replace("\n", " "))

print("\n=== 3. Non-Square Landscape (720x360) OCR + OpenAI SSE ===")
im_ocr = Image.new("RGB", (720, 360), (245, 245, 245))
dr = ImageDraw.Draw(im_ocr)
dr.rectangle([20, 20, 700, 340], outline=(30, 80, 180), width=5)
font = ImageFont.load_default()
for fp in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
    try:
        font = ImageFont.truetype(fp, 44)
        break
    except Exception:
        pass
dr.text((55, 145), "THOR-PICO-MM-2026", fill=(10, 10, 10), font=font)
buf = io.BytesIO(); im_ocr.save(buf, format="PNG")
b64_ocr = base64.b64encode(buf.getvalue()).decode()
dt, ttft, u, txt = call_oai([{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_ocr}"}},
    {"type": "text", "text": "请准确识别图片中的英文和数字文字内容，只输出识别到的文字。"}
]}], max_tok=64, stream=True, think=False)
print(f"wall={dt:.2f}s ttft={ttft:.3f}s usage={u} reply={txt!r}")

print("\n=== 4. Multi-Image (2 images: Portrait 360x720 + Square 384x384) ===")
im_p = Image.new("RGB", (360, 720), (30, 160, 60))
ImageDraw.Draw(im_p).polygon([(180, 120), (60, 560), (300, 560)], fill=(255, 220, 0))
b1 = io.BytesIO(); im_p.save(b1, format="PNG"); b64_p = base64.b64encode(b1.getvalue()).decode()
im_sq = Image.new("RGB", (384, 384), (200, 40, 120))
ImageDraw.Draw(im_sq).ellipse([92, 92, 292, 292], fill=(255, 255, 255))
b2 = io.BytesIO(); im_sq.save(b2, format="PNG"); b64_sq = base64.b64encode(b2.getvalue()).decode()
try:
    dt, u, txt = call_oai([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_p}"}},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_sq}"}},
        {"type": "text", "text": "请分别说明第一张图和第二张图的背景颜色与几何形状。"}
    ]}], max_tok=160, stream=False, think=False)
    print(f"wall={dt:.2f}s usage={u} reply={txt[:240].replace(chr(10), " ")!r}")
except Exception as e:
    print("MULTI_IMG_ERR:", e)

print("\n=== 5. Anthropic /v1/messages SSE Stream Multimodal ===")
try:
    dt, ttft, u, txt = call_ant_stream([{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_p}},
        {"type": "text", "text": "图中的几何图形是什么形状和颜色？简短回答。"}
    ]}], max_tok=128)
    print(f"wall={dt:.2f}s ttft={ttft} usage={u} reply={txt!r}")
except Exception as e:
    print("ANT_SSE_ERR:", e)

print("\n=== 6. Concurrent 2-way Multimodal (Real Chart + OCR) ===")
def t1():
    return call_oai([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_chart}"}},
        {"type": "text", "text": "用一句话概括这张图表对比的核心内容。"}
    ]}], max_tok=80, stream=False, think=False)
def t2():
    return call_oai([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_ocr}"}},
        {"type": "text", "text": "图里的文字是什么？"}
    ]}], max_tok=64, stream=False, think=False)
tc = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    f1 = ex.submit(t1); f2 = ex.submit(t2)
    r1 = f1.result(); r2 = f2.result()
print(f"total_wall={time.perf_counter()-tc:.2f}s | r1={r1[0]:.2f}s {r1[2][:100]!r} | r2={r2[0]:.2f}s {r2[2][:80]!r}")
print("MM_COMPREHENSIVE_DONE")
