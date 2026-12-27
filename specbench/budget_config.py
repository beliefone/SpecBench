"""vLLM's adaptive verifier consumes calibrated conditional confidences."""

from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig


class BudgetConfig(NgramSpeculatorConfig):
    speculator_class = "specbench.budget.CalibratedAlign"
    supported_options = frozenset({"speculator_options"})
    adaptive_verification_uses_draft_logits = False

    @classmethod
    def configure(cls, spec):
        super().configure(spec)
        if not spec.enable_adaptive_verification or (
            spec.prompt_lookup_min,
            spec.prompt_lookup_max,
        ) != (1, 5):
            raise ValueError("Expected adaptive verification and lookup 1..5")
        probs = (spec.speculator_options or {}).get("confidence")
        if (
            not isinstance(probs, list)
            or len(probs) != 3
            or any(
                len(r) != spec.num_speculative_tokens or any(not 0 <= v <= 1 for v in r)
                for r in probs
            )
        ):
            raise ValueError("Expected a 3 by K conditional confidence matrix")
