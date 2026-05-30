"""
SENTINEL — Self-Explaining Notifier for Tabular Intelligence
with Narrative Explanations and Live Interventions

A unified LLM-powered agent for:
  - Silent drift detection on tabular data
  - Plain-language explanation of what changed and why
  - Causal counterfactual simulation ("what if X changes?")
  - Ranked, actionable decision recommendations
"""

__version__ = "0.1.0"
__author__ = "Sai Prasanna"

from sentinel.drift.detector import DriftScope
from sentinel.causal.simulator import CausalSim
from sentinel.action.recommender import ActionBridge
from sentinel.bench.generator import SentinelBenchGenerator

__all__ = ["DriftScope", "CausalSim", "ActionBridge", "SentinelBenchGenerator"]
