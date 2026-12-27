"""vLLM general plugin. Register only on explicit opt-in by the service."""

import os


def register():
    if os.environ.get("SPECBENCH_DIAG_SETTINGS") == "1":
        from vllm import envs

        print("SPECBENCH_INVARIANCE", int(envs.VLLM_BATCH_INVARIANT), flush=True)
    if os.environ.get("SPECBENCH_PATCH") not in (
        "1",
        "align",
        "budget",
        "observe",
        "budget_observe",
    ):
        return
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    if os.environ.get("SPECBENCH_PATCH") == "observe":
        register_speculative_method(
            "align_ngram", "specbench.observe_config.ObserveConfig"
        )
    elif os.environ.get("SPECBENCH_PATCH") == "budget_observe":
        register_speculative_method(
            "budget_ngram", "specbench.observe_config.BudgetObserverConfig"
        )
    elif os.environ.get("SPECBENCH_PATCH") == "budget":
        register_speculative_method(
            "budget_ngram", "specbench.budget_config.BudgetConfig"
        )
    elif os.environ.get("SPECBENCH_PATCH") == "align":
        register_speculative_method("align_ngram", "specbench.align_config.AlignConfig")
    else:
        register_speculative_method(
            "context_ngram", "specbench.config.ContextNgramConfig"
        )
