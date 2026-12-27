"""Scoped diagnostic for this process's event loop. Never records locals or full paths."""

from __future__ import annotations

import json
import os
import sys
import threading
import time

from .stageprobe import StageProbe


class WatchProbe(StageProbe):
    def __init__(self, app):
        super().__init__(app)
        self.loop_state = None
        self.watch_started = False

    def heartbeat(self, loop, last):
        self.loop_state = (
            (threading.get_ident(), time.monotonic()) if self.active else None
        )
        super().heartbeat(loop, last)

    def _sample(self):
        with open(
            os.environ["SPECBENCH_STACKS"], "x", encoding="utf-8", buffering=1
        ) as sink:
            while True:
                time.sleep(0.025)
                state = self.loop_state
                now = time.monotonic()
                if state is None or not self.active or now - state[1] < 0.09:
                    continue
                # Best effort. A blocked interpreter can also starve this thread.
                frame = sys._current_frames().get(state[0])
                stack = []
                while frame and len(stack) < 14:
                    code = frame.f_code
                    stack.append(
                        [
                            os.path.basename(code.co_filename),
                            code.co_name,
                            frame.f_lineno,
                        ]
                    )
                    frame = frame.f_back
                if stack and self.loop_state == state:
                    sink.write(
                        json.dumps([now, now - state[1], stack], separators=(",", ":"))
                        + "\n"
                    )

    async def __call__(self, scope, receive, send):
        if not self.watch_started and scope.get("path") == "/v1/completions":
            self.watch_started = True
            threading.Thread(target=self._sample, daemon=True).start()
        return await super().__call__(scope, receive, send)
