"""Serve the same drafts as AlignNgram; supply calibration to vLLM's verifier."""

import torch

from .alignment import AlignNgram


class CalibratedAlign(AlignNgram):
    def __init__(self, vllm_config, device, req_states):
        super().__init__(vllm_config, device, req_states)
        # vLLM 0.36 reads this effective flag from the object when constructing
        # the manager. Setting the config alone leaves verification fixed.
        self.enable_adaptive_verification = self.speculative_config.enable_adaptive_verification
        self.table = torch.tensor(
            self.speculative_config.speculator_options["confidence"],
            dtype=torch.float32,
            device=device,
        )
        self.draft_token_confidence_probs = torch.zeros_like(
            self.drafts, dtype=torch.float32
        )
        self.actions.zero_()
        print("SPECBENCH_CALIBRATED", self.num_speculative_steps, flush=True)

    @torch.inference_mode()
    def propose(self, *args, **kwargs):
        drafts = super().propose(*args, **kwargs)
        n = drafts.shape[0]
        if n and not kwargs.get("dummy_run", False):
            torch.index_select(
                self.table,
                0,
                self.actions[:n],
                out=self.draft_token_confidence_probs[:n],
            )
        return drafts
