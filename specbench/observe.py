"""Diagnostic only. This class synchronizes the GPU and is unsuitable for timing."""

import json
import os
from pathlib import Path

import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from .alignment import AlignNgram
from .render_v2 import rendered


class Observed(AlignNgram):
    def __init__(self, vllm_config, device, req_states):
        # The vLLM factory checks the constructor signature before injecting
        # RequestState. Keep the same named arguments as the measured class.
        super().__init__(vllm_config, device, req_states)
        self.trace_path = Path(os.environ["SPECBENCH_WITNESS"])
        self.cases = {tuple(x["prompt"]): x["id"] for x in rendered("test", "1.7B")}
        self.tick = 0
        print("SPECBENCH_OBSERVER", len(self.cases), flush=True)

    @torch.inference_mode()
    def propose(self, *args, **kwargs):
        result = super().propose(*args, **kwargs)
        if (
            kwargs.get("dummy_run")
            or kwargs.get("is_profile")
            or torch.cuda.is_current_stream_capturing()
        ):
            return result
        current = args[0] if args else kwargs["input_batch"]
        sampled = args[5] if len(args) > 5 else kwargs["num_sampled"]
        states = self.req_states
        with gpu_sync_allowed():
            order = current.idx_mapping.tolist()
            ids = states.all_token_ids.gpu[:, : self.max_model_len].tolist()
            lengths = states.total_len.gpu.tolist()
            prompts = states.prompt_len.gpu.tolist()
            counts = sampled.tolist()
            proposals = result.tolist()
            actions = self.actions[: len(order)].tolist()
        self.tick += 1
        lines = []
        for i, row in enumerate(order):
            if row < 0 or counts[i] <= 0:
                continue
            p = prompts[row]
            name = self.cases.get(tuple(ids[row][:p]))
            if name is None:
                # Explicitly refuse to record arbitrary traffic, even in this
                # short-lived loopback-only service.
                continue
            y = ids[row][p : lengths[row]]
            lines.append(
                json.dumps(
                    dict(
                        tick=self.tick,
                        row=row,
                        slot=i,
                        id=name,
                        output=y,
                        sampled=counts[i],
                        action=actions[i],
                        draft=proposals[i],
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )
        if lines:
            with self.trace_path.open("a", encoding="utf8") as f:
                f.writelines(lines)
        return result
