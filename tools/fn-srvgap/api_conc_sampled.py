#!/usr/bin/env python3
"""Sampled chats at once through the API (fn-srvgap's TF_FLASH_PICK_THREADS / TF_FLASH_LOGIT_ROWS check): N chats
together (api_conc's topics, TEMP default 1.0, top_k 20, top_p 0.95, seed SEED+i, 256 tokens, thinking off), each
reply's text saved; the aggregate tok/s printed. Keyed draws: two servers (switches off vs on) must give the same
texts, compared with `cmp` on the JSON. Usage: api_conc_sampled.py PORT N OUT.json"""
import json, os, sys, threading, time, urllib.request

port, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
TOPICS = ["hash maps", "the French Revolution", "sourdough bread", "TCP congestion control", "photosynthesis",
          "the Roman aqueducts", "B-trees", "how vaccines work", "the water cycle", "public-key cryptography",
          "plate tectonics", "how a compiler works", "the immune system", "jet engines", "the printing press",
          "neural networks", "glacier formation", "jazz improvisation", "the Silk Road", "black holes"]
temp, seed = float(os.environ.get("TEMP", "1.0")), int(os.environ.get("SEED", "1234"))


def ask(i, res):
    body = {"model": "qwen-256k", "messages": [{"role": "user", "content": f"Write a detailed explanation of {TOPICS[i % len(TOPICS)]}."}],
            "max_tokens": 256, "temperature": temp, "top_k": 20, "top_p": 0.95, "seed": seed + i,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    res[i] = {"i": i, "text": r["choices"][0]["message"].get("content") or "", "out": r["usage"]["completion_tokens"]}


res = {}
t0 = time.time()
th = [threading.Thread(target=ask, args=(i, res)) for i in range(n)]
for t in th: t.start()
for t in th: t.join()
wall = time.time() - t0
toks = sum(res[i]["out"] for i in range(n))
json.dump([res[i] for i in range(n)], open(out, "w"), indent=1)
print(f"SAMPLED {n} streams: {toks} tokens in {wall:.1f}s = {toks / wall:.1f} tok/s aggregate", flush=True)
