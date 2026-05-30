"""
Utility helpers for SENTINEL.
"""

import os
import json
from typing import Optional


def get_llm_client(provider: str = "anthropic", api_key: Optional[str] = None):
    """
    Returns an LLM client for narration.

    Args:
        provider: "anthropic" or "openai"
        api_key: Optional. If None, reads from environment variable.

    Environment variables:
        ANTHROPIC_API_KEY  — for Anthropic
        OPENAI_API_KEY     — for OpenAI
    """
    if provider == "anthropic":
        try:
            import anthropic
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise ValueError(
                    "No Anthropic API key found. Set ANTHROPIC_API_KEY environment variable "
                    "or pass api_key= to get_llm_client()."
                )
            return anthropic.Anthropic(api_key=key)
        except ImportError:
            raise ImportError("Install anthropic: pip install anthropic")

    elif provider == "openai":
        try:
            from openai import OpenAI
            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError(
                    "No OpenAI API key found. Set OPENAI_API_KEY environment variable "
                    "or pass api_key= to get_llm_client()."
                )
            return OpenAI(api_key=key)
        except ImportError:
            raise ImportError("Install openai: pip install openai")

    else:
        raise ValueError(f"Unknown provider: {provider}. Choose 'anthropic' or 'openai'.")


def load_config(config_path: str = "configs/sentinel_config.json") -> dict:
    """Load SENTINEL configuration from JSON file."""
    if not os.path.exists(config_path):
        return get_default_config()
    with open(config_path) as f:
        return json.load(f)


def get_default_config() -> dict:
    return {
        "llm": {
            "provider": "anthropic",
            "model": "claude-sonnet-4-20250514",
        },
        "drift": {
            "significance_level": 0.05,
            "psi_threshold": 0.2,
        },
        "causal": {
            "n_sample_rows_for_llm": 5,
            "min_correlation_threshold": 0.1,
        },
        "action": {
            "max_recommendations": 5,
        },
    }


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║  SENTINEL — Tabular Intelligence System                  ║
║  Detect · Explain · Simulate · Recommend                 ║
╚══════════════════════════════════════════════════════════╝
""")


def format_drift_summary(drift_result: dict) -> str:
    """Pretty-print drift detection result."""
    if not drift_result["drift_detected"]:
        return "✅ No drift detected — all features within expected distribution."

    lines = [
        f"⚠️  DRIFT DETECTED — Severity: {drift_result['severity']}",
        f"Drifted features: {', '.join(drift_result['drifted_features'])}",
        "",
        "📊 Narrative:",
        drift_result["narrative"],
    ]
    return "\n".join(lines)


def format_simulation_summary(sim_result) -> str:
    """Pretty-print simulation result."""
    lines = [
        f"🔬 Simulation: '{sim_result.intervention_feature}' changes by "
        f"{sim_result.intervention_delta:+.3f} ({sim_result.intervention_type})",
        "",
    ]
    if sim_result.warning:
        lines.append(f"⚠️  Warning: {sim_result.warning}")
    else:
        for feat, info in sim_result.effects.items():
            icon = "📈" if info["direction"] == "increase" else "📉"
            conf_icon = {"high": "✅", "medium": "⚠️", "low": "❓"}[info["confidence"]]
            lines.append(
                f"  {icon} {feat}: {info['pct_change_from_mean']} "
                f"[{conf_icon} {info['confidence']}]"
            )
        lines += ["", "💬 Narrative:", sim_result.narrative]
    return "\n".join(lines)
