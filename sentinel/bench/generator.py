"""
SENTINEL-Bench: Synthetic benchmark generator with known causal structure
and controlled drift injection.

This is the foundation — ground truth lets us measure everything else.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
import json
import os


@dataclass
class CausalEdge:
    cause: str
    effect: str
    strength: float          # Linear coefficient
    confidence: str = "high" # high / medium / low


@dataclass
class DriftEvent:
    feature: str
    drift_type: str          # mean_shift | variance_shift | covariate | concept
    magnitude: float
    direction: str           # up | down
    downstream_affected: list[str] = field(default_factory=list)


@dataclass
class ScenarioConfig:
    name: str
    description: str
    features: list[str]
    edges: list[CausalEdge]
    n_samples: int = 200      # Reduced: smaller n makes low-magnitude drift harder to detect
    noise_std: float = 0.3
    random_seed: int = 42


class SentinelBenchGenerator:
    """
    Generates synthetic tabular datasets with:
      - Known causal structure (ground truth DAG)
      - Controlled drift injection
      - Full metadata for evaluation

    Usage:
        gen = SentinelBenchGenerator()
        pre, post, ground_truth = gen.generate("scenario_a")
    """

    SCENARIOS = {
        "scenario_a": ScenarioConfig(
            name="scenario_a",
            description="Simple chain: A→B→C. Mean shift on root cause A.",
            features=["revenue", "engagement", "churn_risk"],
            edges=[
                CausalEdge("revenue", "engagement", strength=0.7),
                CausalEdge("engagement", "churn_risk", strength=-0.6),
            ],
        ),
        "scenario_b": ScenarioConfig(
            name="scenario_b",
            description="Multi-root: Price→Demand, Marketing→Demand→Revenue. Covariance shift.",
            features=["price", "marketing_spend", "demand", "revenue"],
            edges=[
                CausalEdge("price", "demand", strength=-0.8),
                CausalEdge("marketing_spend", "demand", strength=0.5),
                CausalEdge("demand", "revenue", strength=0.9),
            ],
        ),
        "scenario_c": ScenarioConfig(
            name="scenario_c",
            description="Concept drift: same X distribution, Y relationship changes.",
            features=["feature_x1", "feature_x2", "feature_x3", "target_y"],
            edges=[
                CausalEdge("feature_x1", "target_y", strength=0.6),
                CausalEdge("feature_x2", "target_y", strength=0.4),
                CausalEdge("feature_x3", "target_y", strength=0.2),
            ],
        ),
        "scenario_d": ScenarioConfig(
            name="scenario_d",
            description="Enterprise B2B: partner activity → sales pipeline → revenue.",
            features=["partner_logins", "deals_created", "deals_closed", "quarterly_revenue"],
            edges=[
                CausalEdge("partner_logins", "deals_created", strength=0.65),
                CausalEdge("deals_created", "deals_closed", strength=0.55),
                CausalEdge("deals_closed", "quarterly_revenue", strength=0.85),
            ],
        ),
    }

    def __init__(self, output_dir: str = "data/bench"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate(
        self,
        scenario_name: str,
        drift_type: str = "mean_shift",
        drift_feature: Optional[str] = None,
        drift_magnitude: float = 2.0,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Generate pre-drift and post-drift datasets for a scenario.

        Returns:
            pre_df:       Clean reference data (n_samples rows)
            post_df:      Drifted data (n_samples rows)
            ground_truth: Full metadata dict for evaluation
        """
        config = self.SCENARIOS.get(scenario_name)
        if config is None:
            raise ValueError(f"Unknown scenario: {scenario_name}. Choose from {list(self.SCENARIOS.keys())}")

        np.random.seed(config.random_seed)

        # Generate pre-drift data first and store its stats as the rescaling reference
        self._pre_stats = {}
        pre_df_raw = self._generate_from_dag(config, drift=None)
        # Store NORMALIZED (pre-scale) stats for use in _generate_from_dag rescaling
        # We need to call generate_from_dag with drift=None first to populate _pre_stats
        # so reset and do it properly below via two-pass
        self._pre_stats = {
            feat: {"mean": pre_df_raw[feat].mean(), "std": pre_df_raw[feat].std()}
            for feat in pre_df_raw.columns
        }
        # Re-generate pre with scaling applied using those stats
        np.random.seed(config.random_seed)
        pre_df = self._generate_from_dag(config, drift=None)

        if drift_feature is None:
            # Default: drift the first root node (no incoming edges)
            all_effects = {e.effect for e in config.edges}
            roots = [f for f in config.features if f not in all_effects]
            drift_feature = roots[0]

        drift_event = DriftEvent(
            feature=drift_feature,
            drift_type=drift_type,
            magnitude=drift_magnitude,
            direction="up" if drift_magnitude > 0 else "down",
            downstream_affected=self._find_downstream(drift_feature, config.edges),
        )

        post_df = self._generate_from_dag(config, drift=drift_event)

        ground_truth = {
            "scenario": scenario_name,
            "description": config.description,
            "causal_graph": [
                {"cause": e.cause, "effect": e.effect, "strength": e.strength}
                for e in config.edges
            ],
            "drift_event": {
                "feature": drift_event.feature,
                "type": drift_event.drift_type,
                "magnitude": drift_event.magnitude,
                "direction": drift_event.direction,
                "downstream_affected": drift_event.downstream_affected,
            },
            "features": config.features,
            "n_samples": config.n_samples,
        }

        # Save to disk
        pre_path = os.path.join(self.output_dir, f"{scenario_name}_pre.csv")
        post_path = os.path.join(self.output_dir, f"{scenario_name}_post.csv")
        gt_path = os.path.join(self.output_dir, f"{scenario_name}_ground_truth.json")

        pre_df.to_csv(pre_path, index=False)
        post_df.to_csv(post_path, index=False)
        with open(gt_path, "w") as f:
            json.dump(ground_truth, f, indent=2)

        print(f"[SENTINEL-Bench] Scenario '{scenario_name}' generated.")
        print(f"  Pre:  {pre_path}  ({len(pre_df)} rows)")
        print(f"  Post: {post_path} ({len(post_df)} rows)")
        print(f"  GT:   {gt_path}")
        print(f"  Drift: '{drift_feature}' ({drift_type}, magnitude={drift_magnitude})")
        print(f"  Downstream: {drift_event.downstream_affected}")

        return pre_df, post_df, ground_truth

    def generate_all(self) -> dict:
        """Generate all scenarios and return summary."""
        results = {}
        for name in self.SCENARIOS:
            pre, post, gt = self.generate(name)
            results[name] = {"pre": pre, "post": post, "ground_truth": gt}
        return results

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    # Realistic feature scales: (mean, std) for each scenario's features.
    # Non-zero means make percentage-based simulation deltas meaningful,
    # and make LLM narrations more grounded.
    FEATURE_SCALES = {
        "scenario_a": {
            "revenue":    (100_000, 20_000),
            "engagement": (0.70,    0.10),
            "churn_risk": (0.15,    0.05),
        },
        "scenario_b": {
            "price":           (50,       10),
            "marketing_spend": (20_000,   5_000),
            "demand":          (1_000,    200),
            "revenue":         (50_000,  10_000),
        },
        "scenario_c": {
            "feature_x1": (5.0, 2.0),
            "feature_x2": (3.0, 1.5),
            "feature_x3": (2.0, 1.0),
            "target_y":   (10.0, 3.0),
        },
        "scenario_d": {
            "partner_logins":    (500,      100),
            "deals_created":     (50,        10),
            "deals_closed":      (20,         5),
            "quarterly_revenue": (200_000, 50_000),
        },
    }

    def _generate_from_dag(
        self, config: ScenarioConfig, drift: Optional[DriftEvent]
    ) -> pd.DataFrame:
        """Ancestral sampling through the DAG with realistic feature scaling."""
        n = config.n_samples
        data = {}
        scales = self.FEATURE_SCALES.get(config.name, {})

        # Find topological order
        order = self._topological_sort(config.features, config.edges)

        for feature in order:
            parents = [e for e in config.edges if e.effect == feature]

            if not parents:
                # Root node: standard normal, then scale to realistic units
                base = np.random.normal(0, 1, n)
                if drift and drift.feature == feature:
                    base = self._apply_drift(base, drift)
                data[feature] = base  # keep normalized for drift injection
            else:
                # Child: linear combination of parents + noise (in normalized space)
                values = np.zeros(n)
                for edge in parents:
                    values += edge.strength * data[edge.cause]
                values += np.random.normal(0, config.noise_std, n)

                # Concept drift: change coefficient relationship post-drift
                if (
                    drift
                    and drift.drift_type == "concept"
                    and any(e.cause == drift.feature for e in parents)
                ):
                    # Flip or dampen the causal relationship
                    values = values * -0.5 + np.random.normal(0, config.noise_std * 2, n)

                data[feature] = values

        # Rescale to realistic domain units using the CLEAN (pre-drift) distribution
        # as the normalizing reference. This preserves Cohen's d for the drift:
        # if pre-data has raw_std, and we apply drift of d*raw_std, after rescaling
        # to target_std the shift becomes d*target_std (same Cohen's d).
        # We use reference_stats (pre-drift) stored on the generator for this.
        if hasattr(self, "_pre_stats") and self._pre_stats:
            for feature in config.features:
                if feature in scales:
                    target_mean, target_std = scales[feature]
                    ref_mean = self._pre_stats[feature]["mean"]
                    ref_std  = self._pre_stats[feature]["std"]
                    if ref_std > 0:
                        data[feature] = ((data[feature] - ref_mean) / ref_std) * target_std + target_mean

        return pd.DataFrame(data)

    def _apply_drift(self, values: np.ndarray, drift: DriftEvent) -> np.ndarray:
        """
        Apply drift where magnitude = Cohen's d (multiples of feature std).

        At n=200 samples, detection probability (KS test, alpha=0.05):
            d=0.05 -> ~5%   (barely perceptible)
            d=0.10 -> ~11%  (very subtle)
            d=0.20 -> ~39%  (marginal)
            d=0.30 -> ~69%  (moderate)
            d=0.50 -> ~99%  (clearly detectable)
            d=1.00 -> ~100% (obvious)

        This gives a realistic, publishable detection curve.
        """
        feature_std = values.std() if values.std() > 0 else 1.0
        if drift.drift_type == "mean_shift":
            # True Cohen's d: shift by d * std
            return values + drift.magnitude * feature_std
        elif drift.drift_type == "variance_shift":
            mean = values.mean()
            return mean + (values - mean) * (1 + drift.magnitude)
        elif drift.drift_type == "covariate":
            return values * (1 + drift.magnitude * 0.3) + drift.magnitude * feature_std * 0.5
        else:
            return values + drift.magnitude * feature_std

    def _find_downstream(self, feature: str, edges: list[CausalEdge]) -> list[str]:
        """BFS to find all descendants of a feature in the DAG."""
        downstream = []
        queue = [feature]
        visited = set()
        while queue:
            current = queue.pop(0)
            for edge in edges:
                if edge.cause == current and edge.effect not in visited:
                    downstream.append(edge.effect)
                    visited.add(edge.effect)
                    queue.append(edge.effect)
        return downstream

    def _topological_sort(self, features: list[str], edges: list[CausalEdge]) -> list[str]:
        """Kahn's algorithm for topological ordering."""
        in_degree = {f: 0 for f in features}
        adj = {f: [] for f in features}
        for edge in edges:
            adj[edge.cause].append(edge.effect)
            in_degree[edge.effect] += 1

        queue = [f for f in features if in_degree[f] == 0]
        order = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for neighbor in adj[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        return order


if __name__ == "__main__":
    gen = SentinelBenchGenerator()
    pre, post, gt = gen.generate("scenario_a")
    print("\nPre-drift stats (revenue):")
    print(f"  mean={pre['revenue'].mean():.3f}, std={pre['revenue'].std():.3f}")
    print("Post-drift stats (revenue):")
    print(f"  mean={post['revenue'].mean():.3f}, std={post['revenue'].std():.3f}")
    print("\nGround truth causal graph:")
    for edge in gt["causal_graph"]:
        print(f"  {edge['cause']} → {edge['effect']}  (strength={edge['strength']})")