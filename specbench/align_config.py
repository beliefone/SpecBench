"""Pinned vLLM extension: keep the target and the verifier unchanged."""

from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig


class AlignConfig(NgramSpeculatorConfig):
    speculator_class = "specbench.alignment.AlignNgram"
    supported_options = frozenset({"speculator_options"})

    @classmethod
    def configure(cls, spec):
        super().configure(spec)
        if (spec.prompt_lookup_min, spec.prompt_lookup_max) != (1, 5):
            raise ValueError(
                "align_ngram requires context fallback with lengths 1 to 5"
            )
        opts = spec.speculator_options or {}
        if set(opts) - {"rewrite"} or type(opts.get("rewrite", True)) is not bool:
            raise ValueError('Supported speculator_options: {"rewrite": true|false}')
        if not 1 <= spec.num_speculative_tokens <= 32:
            raise ValueError("align_ngram supports K=1..32")
        if spec.enable_adaptive_verification:
            raise ValueError("This implementation requires fixed verification")
