"""Evaluation harness: deterministic tasks on the demo site, scored by verifiers."""

from otto.eval.harness import EvalReport, run_eval
from otto.eval.tasks import TASKS, EvalTask

__all__ = ["TASKS", "EvalReport", "EvalTask", "run_eval"]
