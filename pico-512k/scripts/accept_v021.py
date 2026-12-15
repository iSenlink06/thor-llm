import base64, concurrent.futures, io, json, time, urllib.request
from PIL import Image, ImageDraw

BASE = 'http://<board>:8080'

def req_json(path, payload=None, headers=None, timeout=180):
    hdrs = {'Content-Type': 'application/json'}
    if headers: hdrs.update(headers)
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    r = urllib.request.Request(BASE + path, data=data, headers=hdrs)
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        raw = resp.read().decode('utf-8')
    return json.loads(raw), time.perf_counter() - t0

def stream_call(msgs, max_tok=512, temp=0.0, think=None):
    t0 = time.perf_counter()
    ttft = None
    body = {'model': 'qwen4-35b', 'messages': msgs, 'max_tokens': max_tok, 'temperature': temp, 'stream': True, 'stream_options': {'include_usage': True}}
    if think is not None:
        body['chat_template_kwargs'] = {'enable_thinking': think}
    req = urllib.request.Request(f'{BASE}/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'): continue
            p = line[5:].strip()
            if p == '[DONE]': break
            o = json.loads(p)
            if o.get('usage'): usage = o['usage']
            ch = o.get('choices') or []
            if ch:
                d = ch[0].get('delta') or {}
                if (d.get('content') or '') + (d.get('reasoning_content') or ''):
                    if ttft is None: ttft = time.perf_counter() - t0
    tot = time.perf_counter() - t0
    ct = usage.get('completion_tokens', 0)
    pt = usage.get('prompt_tokens', 0)
    gen = max(tot - (ttft or tot), 1e-4)
    return pt, ct, round(ttft or tot, 3), round(tot, 3), round((ct - 1) / gen, 1), round(ct / tot, 1)

print('1. /health:', req_json('/health')[0])
print('2. warmup:', stream_call([{'role': 'user', 'content': 'Hi'}], 16, 0.0, False))
print('3. zh_prose (512 tok):', stream_call([{'role': 'user', 'content': '请用优美的中文写一篇关于山间清晨与古寺钟声的散文，尽量写长。'}], 512, 0.0))
print('4. code_1x think=True (320 tok):', stream_call([{'role': 'user', 'content': 'Write a complete, self-contained C++17 LRU cache class with O(1) get/put and a small main() unit test. Output clean code.'}], 320, 0.0, True))
print('5. code_1x think=False (320 tok):', stream_call([{'role': 'user', 'content': 'Write a complete, self-contained C++17 LRU cache class with O(1) get/put and a small main() unit test. Output clean code.'}], 320, 0.0, False))
print('6. struct_1x think=False (320 tok):', stream_call([{'role': 'user', 'content': 'Generate a valid JSON array of 12 synthetic server inventory records with fields id, hostname, cpu_cores, ram_gib, gpu_model, status, region, tags. Output JSON only.'}], 320, 0.0, False))

prompts4 = [[{'role': 'user', 'content': f'Write a complete Python implementation #{i} of a red-black tree / skip list / trie / bloom filter with docstrings and example usage.'}] for i in range(4)]
t0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    r4 = list(ex.map(lambda m: stream_call(m, 256, 0.0, False), prompts4))
w4 = time.perf_counter() - t0
ct4 = sum(x[1] for x in r4)
print(f'7. code_4x think=False: wall={w4:.2f}s ct={ct4} agg={ct4/w4:.1f} t/s | slots={[x[4] for x in r4]}')

# Multimodal OpenAI + Anthropic
img = Image.new('RGB', (448, 448), (20, 90, 220))
draw = ImageDraw.Draw(img)
draw.ellipse([112, 112, 336, 336], fill=(230, 30, 30), outline=(255, 255, 255), width=6)
draw.rectangle([40, 40, 120, 120], fill=(250, 220, 20))
buf = io.BytesIO(); img.save(buf, format='PNG')
b64 = base64.b64encode(buf.getvalue()).decode('ascii')

r_mm, dt_mm = req_json('/v1/chat/completions', {
    'model': 'qwen4-35b',
    'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}},
        {'type': 'text', 'text': '请描述图片中有哪些颜色和几何图形，分别在什么位置？'}
    ]}],
    'max_tokens': 200, 'temperature': 0.0,
})
print(f'8. MM OpenAI wall={dt_mm:.2f}s:', (r_mm['choices'][0]['message'].get('content') or r_mm['choices'][0]['message'].get('reasoning_content') or '')[:160].replace('\n', ' '))

r_ant, dt_ant = req_json('/v1/messages', {
    'model': 'qwen4-35b', 'max_tokens': 128, 'temperature': 0.0,
    'messages': [{'role': 'user', 'content': [
        {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': b64}},
        {'type': 'text', 'text': '图里最大的圆形是什么颜色？只答颜色。'}
    ]}]
}, headers={'anthropic-version': '2023-06-01'})
print(f'9. MM Anthropic wall={dt_ant:.2f}s:', r_ant.get('content'))

long_txt = 'NVIDIA DRIVE Thor sm_110a unified memory test. ' * 300
r_long, dt_long = req_json('/v1/chat/completions', {
    'model': 'qwen4-35b',
    'messages': [{'role': 'user', 'content': long_txt + '\nReply with OK only.'}],
    'max_tokens': 32, 'temperature': 0.0, 'chat_template_kwargs': {'enable_thinking': False},
})
print(f'10. Long >2048 tok wall={dt_long:.2f}s pt={r_long["usage"]["prompt_tokens"]} reply={r_long["choices"][0]["message"]["content"]!r}')
print('ALL_V021_ACCEPTANCE_OK')
