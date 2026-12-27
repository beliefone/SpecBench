"""Deliberately isolated diagnostic path, never used during benchmarking."""

from .align_config import AlignConfig
from .budget_config import BudgetConfig


class ObserveConfig(AlignConfig):
    speculator_class = "specbench.observe.Observed"


class BudgetObserverConfig(BudgetConfig):
    speculator_class = "specbench.observe_budget.ObservedBudget"
