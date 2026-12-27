"""Opt-in loopback tracing for vLLM 0.36.0. Never loaded in throughput runs.

Record only per-step token counts/timing, never token IDs or prompt text.
The wrapped classes live only in this disposable API-server process.
"""

from __future__ import annotations

import asyncio
import functools
import gc
import json
import os
import time
from pathlib import Path


def response_id(request_id):
    # request_id_item = f"{request_id}-{i}" for prompt i, n=1 only.
    return request_id.removesuffix("-0")


class StageProbe:
    def __init__(self, app):
        from vllm.v1.engine.output_processor import (
            OutputProcessor,
            RequestOutputCollector,
        )

        self.app = app
        path = Path(os.environ["SPECBENCH_STAGE_LOG"])
        self.log = path.open("x", encoding="utf-8", buffering=65536)
        self.control = path.with_suffix(".control")
        self.loop_running = False
        self.gc_begin = {}
        self.active = 0
        self.awaiting_injection = False
        self.next_probe = 0.0
        self.original = OutputProcessor.process_outputs
        if getattr(self.original, "_specbench_traced", False):
            raise RuntimeError("Install only once per process")
        self.collector = RequestOutputCollector.put

        @functools.wraps(self.original)
        def process(
            processor, engine_core_outputs, engine_core_timestamp=None, *args, **kwargs
        ):
            now = time.monotonic()
            for item in engine_core_outputs:
                if not item.new_token_ids:
                    continue
                state = processor.request_states.get(item.request_id)
                if state is None:
                    continue
                self.event(
                    "recv",
                    response_id(state.external_req_id),
                    now,
                    len(item.new_token_ids),
                    engine_core_timestamp,
                )
            return self.original(
                processor, engine_core_outputs, engine_core_timestamp, *args, **kwargs
            )

        @functools.wraps(self.collector)
        def put(queue, output):
            if getattr(output, "outputs", None):
                self.event(
                    "put",
                    response_id(output.request_id),
                    time.monotonic(),
                    len(output.outputs[0].token_ids),
                    int(queue.output is not None),
                )
            return self.collector(queue, output)

        process._specbench_traced = True
        OutputProcessor.process_outputs = process
        RequestOutputCollector.put = put
        gc.callbacks.append(self.on_gc)
        print("SPECBENCH_STAGE_PROBE 0.36.0", flush=True)

    def event(self, *values):
        self.log.write(json.dumps(values, separators=(",", ":")) + "\n")

    def on_gc(self, phase, info):
        gen = info["generation"]
        if phase == "start":
            self.gc_begin[gen] = time.monotonic()
        elif gen in self.gc_begin:
            start = self.gc_begin.pop(gen)
            end = time.monotonic()
            if self.active and end - start >= 0.002:
                self.event("gc", "", start, gen, end)

    def heartbeat(self, loop, last):
        now = time.monotonic()
        if self.active and now - last > 0.025:
            self.event("loop", "", last, 0, now)
        if self.active:
            loop.call_later(0.01, self.heartbeat, loop, now)
        else:
            self.loop_running = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/v1/completions":
            return await self.app(scope, receive, send)
        loop = asyncio.get_running_loop()
        if not self.loop_running:
            self.loop_running = True
            self.heartbeat_at_start = time.monotonic()
            loop.call_later(0.01, self.heartbeat, loop, self.heartbeat_at_start)
        self.active += 1
        # A local file can arm exactly one delay during a labelled positive control.
        # The HTTP caller cannot turn on the control.
        if self.control.is_file() and not self.awaiting_injection:
            self.awaiting_injection = True
            self.control.unlink()
        seen = 0

        async def traced_send(message):
            nonlocal seen
            body = message.get("body", b"")
            if (
                message["type"] != "http.response.body"
                or not body.startswith(b"data:")
                or b"[DONE]" in body
            ):
                return await send(message)
            obj = json.loads(body[5:])
            n = sum(len(c.get("token_ids") or []) for c in obj.get("choices", []))
            if not n:
                return await send(message)
            rid = obj["id"]
            seen += n
            if self.awaiting_injection and seen >= 7:
                self.awaiting_injection = False
                start = time.monotonic()
                time.sleep(0.16)
                self.event("control", rid, start, 0, time.monotonic())
            before = time.monotonic()
            await send(message)
            self.event("send", rid, before, n, time.monotonic())

        try:
            return await self.app(scope, receive, traced_send)
        finally:
            self.active -= 1
            self.log.flush()
