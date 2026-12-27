"""Opt-in inspection of GPU verification boundaries. Do not use for timing."""

import json
import os
from pathlib import Path

import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from .budget import CalibratedAlign
from .render_v2 import rendered


class ObservedBudget(CalibratedAlign):
    def __init__(self, vllm_config, device, req_states):
        super().__init__(vllm_config, device, req_states)
        self.trace_path = Path(os.environ["SPECBENCH_WITNESS"])
        self.cases = {tuple(q["prompt"]): q["id"] for q in rendered("test", "1.7B")}
        self.tick = 0
        print("SPECBENCH_BUDGET_TRACE", len(self.cases), flush=True)

    @torch.inference_mode()
    def propose(self, *args, **kwargs):
        result = super().propose(*args, **kwargs)
        if (
            kwargs.get("dummy_run")
            or kwargs.get("is_profile")
            or torch.cuda.is_current_stream_capturing()
        ):
            return result
        batch = args[0] if args else kwargs["input_batch"]
        sampled = args[5] if len(args) > 5 else kwargs["num_sampled"]
        rejected = args[6] if len(args) > 6 else kwargs["num_rejected"]
        states = self.req_states
        n = batch.num_reqs
        with gpu_sync_allowed():
            rows = batch.idx_mapping[:n].tolist()
            prompts = states.prompt_len.gpu.tolist()
            ids = states.all_token_ids.gpu[:, : self.max_model_len].tolist()
            names = [self.cases.get(tuple(ids[r][: prompts[r]])) for r in rows]
            # Never persist user prompts, service warm-ups or engine probes.
            if not names or None in names or min(rows) < 0:
                return result
            total = states.total_len.gpu.tolist()
            cu = batch.cu_num_logits[: n + 1].tolist()
            start = batch.query_start_loc[: n + 1].tolist()
            count = sampled[:n].tolist()
            reject = rejected[:n].tolist()
            draft = result[:n].tolist()
            action = self.actions[:n].tolist()
            probs = self.draft_token_confidence_probs[:n].tolist()
        caps = batch.num_draft_tokens_per_req
        caps = [0] * n if caps is None else caps[:n].tolist()
        self.tick += 1
        record = dict(
            tick=self.tick,
            caps=caps,
            upper=batch.num_scheduled_tokens[:n].tolist(),
            budget=int(batch.num_draft_tokens),
            cu=cu,
            start=start,
            entries=[
                dict(
                    id=key,
                    row=r,
                    output=ids[r][prompts[r] : total[r]],
                    sampled=count[i],
                    rejected=reject[i],
                    draft=draft[i],
                    action=action[i],
                    probs=probs[i],
                )
                for i, (key, r) in enumerate(zip(names, rows, strict=True))
            ],
        )
        with self.trace_path.open("a", encoding="utf8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
        return result
