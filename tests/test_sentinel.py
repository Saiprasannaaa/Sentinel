"""
SENTINEL Test Suite — No LLM calls needed (stats_only mode).

Run with:  pytest tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sentinel.bench.generator import SentinelBenchGenerator
from sentinel.drift.detector import DriftScope, StatisticalDriftDetector
from sentinel.causal.graph_inference import CausalGraphInference
from sentinel.causal.simulator import CausalSim
from sentinel.action.recommender import ActionBridge
from sentinel.pipeline import SentinelPipeline


# ────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────

@pytest.fixture
def gen():
    return SentinelBenchGenerator(output_dir="data/bench_test")


@pytest.fixture
def scenario_a(gen):
    pre, post, gt = gen.generate("scenario_a", drift_magnitude=2.0)
    return pre, post, gt


@pytest.fixture
def no_drift_data():
    np.random.seed(99)
    n = 500
    df1 = pd.DataFrame({
        "feature_a": np.random.normal(0, 1, n),
        "feature_b": np.random.normal(5, 2, n),
        "feature_c": np.random.normal(-1, 0.5, n),
    })
    df2 = pd.DataFrame({
        "feature_a": np.random.normal(0, 1, n),
        "feature_b": np.random.normal(5, 2, n),
        "feature_c": np.random.normal(-1, 0.5, n),
    })
    return df1, df2


# ────────────────────────────────────────────────────────────────
# Module 0: SENTINEL-Bench Generator Tests
# ────────────────────────────────────────────────────────────────

class TestSentinelBench:

    def test_generate_scenario_a(self, gen):
        pre, post, gt = gen.generate("scenario_a")
        assert len(pre) == gt["n_samples"]
        assert len(post) == gt["n_samples"]
        assert "revenue" in pre.columns
        assert gt["drift_event"]["feature"] == "revenue"
        assert gt["drift_event"]["direction"] == "up"

    def test_mean_shift_visible(self, gen):
        pre, post, gt = gen.generate("scenario_a", drift_magnitude=3.0)
        pre_mean = pre["revenue"].mean()
        post_mean = post["revenue"].mean()
        # Post should be higher (positive magnitude = mean shift up)
        assert post_mean > pre_mean + 1.0, f"Mean shift not visible: {pre_mean:.2f} vs {post_mean:.2f}"

    def test_downstream_affected(self, gen):
        pre, post, gt = gen.generate("scenario_a")
        downstream = gt["drift_event"]["downstream_affected"]
        assert "engagement" in downstream
        assert "churn_risk" in downstream

    def test_all_scenarios_generate(self, gen):
        for name in ["scenario_a", "scenario_b", "scenario_c", "scenario_d"]:
            pre, post, gt = gen.generate(name)
            assert len(pre) > 0
            assert len(post) > 0
            assert "causal_graph" in gt

    def test_unknown_scenario_raises(self, gen):
        with pytest.raises(ValueError, match="Unknown scenario"):
            gen.generate("nonexistent_scenario")

    def test_topological_sort(self, gen):
        from sentinel.bench.generator import CausalEdge, ScenarioConfig
        config = ScenarioConfig(
            name="test",
            description="test",
            features=["a", "b", "c"],
            edges=[CausalEdge("a", "b", 0.5), CausalEdge("b", "c", 0.5)],
        )
        order = gen._topological_sort(config.features, config.edges)
        assert order.index("a") < order.index("b") < order.index("c")


# ────────────────────────────────────────────────────────────────
# Module 1: Drift Detection Tests
# ────────────────────────────────────────────────────────────────

class TestDriftDetector:

    def test_detects_mean_shift(self, scenario_a):
        pre, post, gt = scenario_a
        detector = StatisticalDriftDetector()
        detector.fit(pre)
        result = detector.detect(post)
        assert result["drift_detected"] is True
        assert "revenue" in result["drifted_features"]

    def test_no_drift_clean_data(self, no_drift_data):
        df1, df2 = no_drift_data
        detector = StatisticalDriftDetector()
        detector.fit(df1)
        result = detector.detect(df2)
        assert result["drift_detected"] is False

    def test_feature_scores_all_present(self, scenario_a):
        pre, post, gt = scenario_a
        detector = StatisticalDriftDetector()
        detector.fit(pre)
        result = detector.detect(post)
        for col in pre.select_dtypes(include=[np.number]).columns:
            assert col in result["all_features"]

    def test_psi_computed(self, scenario_a):
        pre, post, gt = scenario_a
        detector = StatisticalDriftDetector()
        detector.fit(pre)
        result = detector.detect(post)
        for feat, stats in result["all_features"].items():
            assert "psi" in stats
            assert stats["psi"] >= 0.0

    def test_severity_levels(self, scenario_a):
        pre, post, gt = scenario_a
        detector = StatisticalDriftDetector()
        detector.fit(pre)
        result = detector.detect(post)
        for feat, stats in result["all_features"].items():
            assert stats["severity"] in ("HIGH", "MEDIUM", "LOW")

    def test_drift_scope_stats_only(self, scenario_a):
        pre, post, gt = scenario_a
        scope = DriftScope(llm_client=None)
        scope.fit(pre)
        result = scope.detect_and_narrate(post)
        assert result["drift_detected"] is True
        assert "narrative" in result
        assert len(result["narrative"]) > 0

    def test_drift_scope_summary_table(self, scenario_a):
        pre, post, gt = scenario_a
        scope = DriftScope(llm_client=None)
        scope.fit(pre)
        detection = scope.detect(post)
        table = scope.summary_table({"statistical_signal": detection})
        assert isinstance(table, pd.DataFrame)
        assert "feature" in table.columns
        assert "psi" in table.columns

    def test_requires_fit_before_detect(self):
        scope = DriftScope()
        with pytest.raises(RuntimeError, match="fit"):
            scope.detect(pd.DataFrame({"a": [1, 2, 3]}))


# ────────────────────────────────────────────────────────────────
# Module 2: Causal Graph Inference Tests
# ────────────────────────────────────────────────────────────────

class TestCausalGraphInference:

    def test_heuristic_fallback_runs(self, scenario_a):
        pre, post, gt = scenario_a
        graph = CausalGraphInference(llm_client=None)
        edges = graph.infer(pre)
        # With no LLM, may return empty or heuristic edges — should not crash
        assert isinstance(edges, list)

    def test_to_dataframe(self, scenario_a):
        pre, post, gt = scenario_a
        graph = CausalGraphInference(llm_client=None)
        edges = graph.infer(pre)
        df = graph.to_dataframe()
        assert isinstance(df, pd.DataFrame)

    def test_find_paths_simple_chain(self):
        """Test path finding on a manually constructed graph."""
        graph = CausalGraphInference(llm_client=None)
        from sentinel.causal.graph_inference import CausalEdgeCandidate
        graph.inferred_edges = [
            CausalEdgeCandidate("a", "b", "high", "test", 0.7),
            CausalEdgeCandidate("b", "c", "high", "test", 0.5),
        ]
        graph.adjacency = {
            "a": [{"node": "b", "strength": 0.7}],
            "b": [{"node": "c", "strength": 0.5}],
        }
        paths = graph.find_paths("a", "c")
        assert ["a", "b", "c"] in paths

    def test_no_cycles_in_inferred_graph(self, scenario_a):
        """Paths from A to A should not exist."""
        pre, post, gt = scenario_a
        graph = CausalGraphInference(llm_client=None)
        graph.infer(pre)
        for edge in graph.inferred_edges:
            paths = graph.find_paths(edge.cause, edge.cause)
            assert paths == [], f"Cycle detected at {edge.cause}"


# ────────────────────────────────────────────────────────────────
# Module 2: CausalSim Tests
# ────────────────────────────────────────────────────────────────

class TestCausalSim:

    def test_simulation_runs_no_llm(self, scenario_a):
        pre, post, gt = scenario_a

        from sentinel.causal.graph_inference import CausalEdgeCandidate
        graph = CausalGraphInference(llm_client=None)
        graph.inferred_edges = [
            CausalEdgeCandidate("revenue", "engagement", "high", "test", 0.7),
            CausalEdgeCandidate("engagement", "churn_risk", "high", "test", -0.6),
        ]
        graph.adjacency = {
            "revenue": [{"node": "engagement", "strength": 0.7}],
            "engagement": [{"node": "churn_risk", "strength": -0.6}],
        }

        sim = CausalSim(llm_client=None)
        sim.fit(pre, graph=graph)
        result = sim.simulate("revenue", delta=2.0, intervention_type="absolute")

        assert "engagement" in result.effects
        assert "churn_risk" in result.effects

    def test_direction_propagation(self, scenario_a):
        """Positive delta on root should increase positive-edge child."""
        pre, post, gt = scenario_a

        from sentinel.causal.graph_inference import CausalEdgeCandidate
        graph = CausalGraphInference(llm_client=None)
        graph.inferred_edges = [
            CausalEdgeCandidate("revenue", "engagement", "high", "test", 0.7),
        ]
        graph.adjacency = {
            "revenue": [{"node": "engagement", "strength": 0.7}]
        }

        sim = CausalSim(llm_client=None)
        sim.fit(pre, graph=graph)
        result = sim.simulate("revenue", delta=1.0)

        assert result.effects["engagement"]["estimated_delta"] > 0

    def test_confidence_multiplier(self, scenario_a):
        """Low-confidence edge should have smaller propagated effect."""
        pre, post, gt = scenario_a

        from sentinel.causal.graph_inference import CausalEdgeCandidate
        graph_high = CausalGraphInference(llm_client=None)
        graph_high.inferred_edges = [
            CausalEdgeCandidate("revenue", "engagement", "high", "test", 0.7),
        ]
        graph_high.adjacency = {"revenue": [{"node": "engagement", "strength": 0.7}]}

        graph_low = CausalGraphInference(llm_client=None)
        graph_low.inferred_edges = [
            CausalEdgeCandidate("revenue", "engagement", "low", "test", 0.7),
        ]
        graph_low.adjacency = {"revenue": [{"node": "engagement", "strength": 0.7}]}

        sim_high = CausalSim(llm_client=None)
        sim_high.fit(pre, graph=graph_high)
        result_high = sim_high.simulate("revenue", delta=1.0)

        sim_low = CausalSim(llm_client=None)
        sim_low.fit(pre, graph=graph_low)
        result_low = sim_low.simulate("revenue", delta=1.0)

        assert abs(result_high.effects["engagement"]["estimated_delta"]) > \
               abs(result_low.effects["engagement"]["estimated_delta"])

    def test_summary_table(self, scenario_a):
        pre, post, gt = scenario_a
        from sentinel.causal.graph_inference import CausalEdgeCandidate
        graph = CausalGraphInference(llm_client=None)
        graph.inferred_edges = [CausalEdgeCandidate("revenue", "engagement", "high", "test", 0.7)]
        graph.adjacency = {"revenue": [{"node": "engagement", "strength": 0.7}]}

        sim = CausalSim(llm_client=None)
        sim.fit(pre, graph=graph)
        result = sim.simulate("revenue", delta=1.0)
        table = sim.summary_table(result)
        assert isinstance(table, pd.DataFrame)


# ────────────────────────────────────────────────────────────────
# Module 3: ActionBridge Tests
# ────────────────────────────────────────────────────────────────

class TestActionBridge:

    def _make_drift_result(self, drifted=True):
        if not drifted:
            return {
                "drift_detected": False,
                "drifted_features": [],
                "narrative": "No drift.",
                "statistical_signal": {"all_features": {}},
            }
        return {
            "drift_detected": True,
            "drifted_features": ["revenue"],
            "severity": "HIGH",
            "narrative": "Revenue dropped significantly.",
            "statistical_signal": {
                "all_features": {
                    "revenue": {
                        "drifted": True,
                        "severity": "HIGH",
                        "direction": "decreased",
                        "pct_change": -25.0,
                        "psi": 0.35,
                        "mean_ref": 100.0,
                        "mean_cur": 75.0,
                        "ks_pvalue": 0.001,
                    }
                },
                "overall_drift_score": 0.35,
            },
        }

    def test_no_drift_returns_monitor(self):
        ab = ActionBridge(llm_client=None)
        drift_result = self._make_drift_result(drifted=False)
        recs = ab.recommend(drift_result)
        assert len(recs) == 1
        assert "monitor" in recs[0].action.lower() or recs[0].urgency == "monitor"

    def test_high_severity_returns_immediate(self):
        ab = ActionBridge(llm_client=None)
        drift_result = self._make_drift_result(drifted=True)
        recs = ab.recommend(drift_result)
        urgencies = [r.urgency for r in recs]
        assert "immediate" in urgencies

    def test_recommendations_ranked(self):
        ab = ActionBridge(llm_client=None)
        drift_result = self._make_drift_result(drifted=True)
        recs = ab.recommend(drift_result)
        ranks = [r.rank for r in recs]
        assert ranks == sorted(ranks)

    def test_to_dataframe(self):
        ab = ActionBridge(llm_client=None)
        drift_result = self._make_drift_result(drifted=True)
        recs = ab.recommend(drift_result)
        df = ab.to_dataframe(recs)
        assert isinstance(df, pd.DataFrame)
        assert "action" in df.columns

    def test_to_report_format(self):
        ab = ActionBridge(llm_client=None)
        drift_result = self._make_drift_result(drifted=True)
        recs = ab.recommend(drift_result)
        report = ab.to_report(recs)
        assert "SENTINEL" in report
        assert "#1" in report


# ────────────────────────────────────────────────────────────────
# End-to-end Pipeline Test
# ────────────────────────────────────────────────────────────────

class TestSentinelPipeline:

    def test_full_pipeline_stats_only(self):
        gen = SentinelBenchGenerator(output_dir="data/bench_test")
        pre, post, gt = gen.generate("scenario_a")

        pipeline = SentinelPipeline(stats_only=True)
        report = pipeline.run(
            reference_data=pre,
            current_data=post,
            schema_context={
                "revenue": "Monthly revenue",
                "engagement": "User engagement score",
                "churn_risk": "Churn probability",
            },
        )

        assert report.drift_result["drift_detected"] is True
        assert len(report.recommendations) > 0
        summary = report.summary()
        assert "SENTINEL" in summary

    def test_pipeline_no_drift_scenario(self):
        np.random.seed(42)
        n = 1000
        ref = pd.DataFrame({"x": np.random.normal(0, 1, n), "y": np.random.normal(0, 1, n)})
        cur = pd.DataFrame({"x": np.random.normal(0, 1, n), "y": np.random.normal(0, 1, n)})

        pipeline = SentinelPipeline(stats_only=True)
        report = pipeline.run(ref, cur)
        assert report.drift_result["drift_detected"] is False

    def test_pipeline_json_export(self):
        gen = SentinelBenchGenerator(output_dir="data/bench_test")
        pre, post, gt = gen.generate("scenario_b")

        pipeline = SentinelPipeline(stats_only=True)
        report = pipeline.run(pre, post)
        json_str = report.to_json()

        import json
        data = json.loads(json_str)
        assert "drift" in data
        assert "recommendations" in data
        assert "causal_graph" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
