import asyncio
import aiohttp
import time

MODEL = "/home/xzp/.cache/modelscope/hub/models/Qwen/Qwen2-1.5B-Instruct"
URL = "http://localhost:8000/v1/completions"
PROMPT = "你好，请用一句话介绍一下你自己。"
CONCURRENT = 10

async def fetch(session, idx):
    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "max_tokens": 50,
        "temperature": 0.7
    }
    start = time.time()
    async with session.post(URL, json=payload) as resp:
        data = await resp.json()
        latency = time.time() - start
        return idx, latency, data

async def main():
    async with aiohttp.ClientSession() as session:
        tasks = [fetch(session, i) for i in range(CONCURRENT)]
        results = await asyncio.gather(*tasks)
        latencies = [r[1] for r in results]
        print(f"并发数: {CONCURRENT}")
        print(f"平均延迟: {sum(latencies)/len(latencies):.2f} s")
        print(f"最快: {min(latencies):.2f} s, 最慢: {max(latencies):.2f} s")
        print(f"第一条回复预览: {results[0][2]['choices'][0]['text'][:50]}...")

if __name__ == "__main__":
    asyncio.run(main())