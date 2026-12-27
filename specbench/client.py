"""OpenAI-compatible streaming client. Timings are monotonic milliseconds."""

from __future__ import annotations

import asyncio
import json
import re
import time


def parse_metrics(text):
    counters = {}
    for line in text.splitlines():
        if not line.startswith("vllm:spec_decode_"):
            continue
        key = re.split(r"[{ ]", line, maxsplit=1)[0]
        if key.endswith("_total"):
            counters[key] = counters.get(key, 0.0) + float(line.split()[-1])
    return counters


async def counters(client, base):
    async with client.get(base + "/metrics") as response:
        response.raise_for_status()
        return parse_metrics(await response.text())


async def request(client, base, row, cap, start, delay, sem):
    loop = asyncio.get_running_loop()
    await asyncio.sleep(max(0.0, start + delay - loop.time()))

    def tick():
        return round((loop.time() - start) * 1000, 4)

    result = dict(
        id=row["id"],
        kind=row["workload"],
        input=len(row["prompt"]),
        target_ms=round(delay * 1000, 4),
        ready_ms=tick(),
        chunks=[],
        tokens=[],
    )
    async with sem:
        payload = dict(
            model="specbench",
            prompt=row["prompt"],
            stream=True,
            temperature=0,
            max_tokens=cap,
            return_token_ids=True,
            stream_options={"include_usage": True},
            add_special_tokens=False,
        )
        result["sent_ms"] = tick()
        try:
            async with client.post(base + "/v1/completions", json=payload) as r:
                if r.status != 200:
                    raise RuntimeError((await r.text())[:500])
                done = False
                async for raw in r.content:
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    if line[5:].strip() == "[DONE]":
                        done = True
                        break
                    event = json.loads(line[5:])
                    if "id" in event:
                        if result.setdefault("response_id", event["id"]) != event["id"]:
                            raise ValueError(
                                "Request id changed within an SSE response"
                            )
                    if event.get("usage"):
                        result["usage"] = event["usage"]["completion_tokens"]
                    for c in event.get("choices", []):
                        ids = c.get("token_ids") or []
                        if ids:
                            result["chunks"].append([tick(), len(ids)])
                            result["tokens"].extend(ids)
                        if c.get("finish_reason"):
                            result["finish"] = c["finish_reason"]
                if not done or not result["tokens"] or not result.get("finish"):
                    raise ValueError("Missing token ids, finish reason, or DONE")
                if result.get("usage") != len(result["tokens"]):
                    raise ValueError("Stream token count differs from usage")
        except Exception as error:
            result["error"] = repr(error)
        result["end_ms"] = tick()
        return result


async def batch(client, base, inputs, cap, conc, burst_s=None):
    # Fixed concurrency with immediate replacement, or open-loop groups of four.
    sem = asyncio.Semaphore(conc if burst_s is None else len(inputs))
    before = await counters(client, base)
    start = asyncio.get_running_loop().time()
    jobs = [
        request(client, base, r, cap, start, (i // 4) * (burst_s or 0), sem)
        for i, r in enumerate(inputs)
    ]
    completed = await asyncio.gather(*jobs)
    duration = asyncio.get_running_loop().time() - start
    after = await counters(client, base)
    delta = {k: v - before.get(k, 0) for k, v in after.items()}
    return dict(
        requests=completed,
        seconds=duration,
        counters=delta,
        unix_end=time.time(),
        monotonic_start=start,
    )
