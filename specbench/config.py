from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig


class ContextNgramConfig(NgramSpeculatorConfig):
    speculator_class = "specbench.gpu.ContextNgram"

    @classmethod
    def configure(cls, spec):
        super().configure(spec)
        if (spec.prompt_lookup_min, spec.prompt_lookup_max) != (1, 5):
            raise ValueError(
                "context_ngram requires prompt_lookup_min=1 and prompt_lookup_max=5"
            )
        if spec.enable_adaptive_verification:
            raise ValueError("context_ngram does not implement adaptive verification")
