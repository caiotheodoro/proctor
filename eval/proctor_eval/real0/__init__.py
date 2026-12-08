"""REAL-0 operational readiness harness."""

from proctor_eval.real0.canaries import generate_corpus
from proctor_eval.real0.harness import run_readiness

__all__ = ["generate_corpus", "run_readiness"]
