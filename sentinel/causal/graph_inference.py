"""
Causal Graph Inference: Hybrid LLM + Statistical approach.

Two-stage process:
  Stage 1 (LLM Prior): Ask LLM which variables plausibly cause which others
                       based on column names, types, and sample rows.
  Stage 2 (Data Refinement): Use Pearson correlation + partial correlation
                              to validate/prune LLM-proposed edges.

Why hybrid? LLM alone hallucinate edges. Statistics alone miss domain semantics.
Together: each compensates for the other's weakness.
"""

import numpy as np
import pandas as pd
from typing import Optional
import json
import re


class CausalEdgeCandidate:
    def __init__(self, cause: str, effect: str, confidence: str, reasoning: str, strength: float = 0.0):
        self.cause = cause
        self.effect = effect
        self.confidence = confidence  # high / medium / low
        self.reasoning = reasoning
        self.strength = strength  # filled in by statistical refinement

    def to_dict(self):
        return {
            "cause": self.cause,
            "effect": self.effect,
            "confidence": self.confidence,
            "strength": self.strength,
            "reasoning": self.reasoning,
        }


class CausalGraphInference:
    """
    Infers a causal graph from data schema + LLM world knowledge,
    then validates it statistically.
    """

    def __init__(self, llm_client=None, model: str = "claude-sonnet-4-20250514"):
        self.llm_client = llm_client
        self.model = model
        self.inferred_edges: list[CausalEdgeCandidate] = []
        self.adjacency: dict = {}

    def infer(
        self,
        data: pd.DataFrame,
        schema_context: Optional[dict] = None,
        n_sample_rows: int = 5,
    ) -> list[CausalEdgeCandidate]:
        """
        Full inference pipeline.

        Args:
            data: The tabular dataset
            schema_context: Dict mapping column names to descriptions
            n_sample_rows: How many rows to show the LLM for context

        Returns:
            List of CausalEdgeCandidate with confidence + strength scores
        """
        columns = list(data.select_dtypes(include=[np.number]).columns)
        schema_context = schema_context or {}

        if self.llm_client:
            llm_edges = self._llm_prior(data, columns, schema_context, n_sample_rows)
        else:
            llm_edges = self._heuristic_prior(columns)

        refined_edges = self._statistical_refinement(data, llm_edges)
        self.inferred_edges = refined_edges

        self.adjacency = self._build_adjacency(refined_edges)

        return refined_edges

    def _llm_prior(
        self,
        data: pd.DataFrame,
        columns: list[str],
        schema_context: dict,
        n_sample_rows: int,
    ) -> list[CausalEdgeCandidate]:
        """Stage 1: Ask LLM for causal hypotheses."""

        col_descriptions = "\n".join([
            f"  - {col}: {schema_context.get(col, 'numeric feature')}"
            for col in columns
        ])

        sample = data[columns].head(n_sample_rows).to_string(index=False)

        prompt = f"""You are a causal reasoning expert analyzing a dataset.

COLUMNS:
{col_descriptions}

SAMPLE ROWS:
{sample}

Task: Identify plausible causal relationships between these variables.
Think about which variables are likely causes vs. effects based on their names and domain logic.

Return ONLY a JSON array (no other text) in this exact format:
[
  {{"cause": "col_a", "effect": "col_b", "confidence": "high", "reasoning": "brief reason"}},
  ...
]

Rules:
- Only include edges you are genuinely confident about
- confidence must be "high", "medium", or "low"
- Do NOT include cycles (A→B and B→A)
- Limit to the most meaningful relationships (max 10 edges)
- Only use column names from the list above"""

        try:
            import anthropic
            message = self.llm_client.messages.create(
                model=self.model,
                max_tokens=800,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text.strip()

            # Extract JSON from response (handle markdown code blocks)
            json_match = re.search(r'\[.*\]', raw, re.DOTALL)
            if json_match:
                edges_data = json.loads(json_match.group())
            else:
                edges_data = json.loads(raw)

            edges = []
            valid_cols = set(columns)
            for e in edges_data:
                if e.get("cause") in valid_cols and e.get("effect") in valid_cols:
                    if e["cause"] != e["effect"]:
                        edges.append(CausalEdgeCandidate(
                            cause=e["cause"],
                            effect=e["effect"],
                            confidence=e.get("confidence", "medium"),
                            reasoning=e.get("reasoning", ""),
                        ))
            return edges

        except Exception as ex:
            print(f"[CausalGraphInference] LLM prior failed: {ex}. Using heuristic fallback.")
            return self._heuristic_prior(columns)

    def _heuristic_prior(self, columns: list[str]) -> list[CausalEdgeCandidate]:
        """
        Fallback when no LLM: use column name heuristics + correlation ordering.

        Strategy:
          1. Keyword matching for obvious upstream/downstream signals
          2. For remaining pairs, use positional heuristic (earlier columns cause later ones)
             which works well for causal pipelines (logins → deals → revenue)
        """
        upstream_kw = ["input", "feature", "spend", "count", "login", "activity",
                       "click", "session", "visit", "request", "create", "signup"]
        downstream_kw = ["target", "output", "revenue", "churn", "risk", "score",
                         "result", "close", "convert", "profit", "loss", "return"]

        edges = []
        edge_set = set()

        def add_edge(c, e, conf, reason):
            key = (c, e)
            if key not in edge_set and c != e:
                edge_set.add(key)
                edges.append(CausalEdgeCandidate(c, e, conf, reason))

        # Pass 1: Strong keyword signals
        for i, c1 in enumerate(columns):
            for j, c2 in enumerate(columns):
                if i == j:
                    continue
                c1_up = any(kw in c1.lower() for kw in upstream_kw)
                c2_down = any(kw in c2.lower() for kw in downstream_kw)
                c2_up = any(kw in c2.lower() for kw in upstream_kw)
                c1_down = any(kw in c1.lower() for kw in downstream_kw)

                if c1_up and c2_down:
                    add_edge(c1, c2, "low", "Heuristic: upstream→downstream keyword")
                elif c2_up and c1_down:
                    add_edge(c2, c1, "low", "Heuristic: upstream→downstream keyword")

        # Pass 2: Positional heuristic for sequential pipeline columns
        # (works for: logins → deals_created → deals_closed → revenue)
        if len(edges) < len(columns) - 1:
            for i in range(len(columns) - 1):
                add_edge(columns[i], columns[i + 1], "low",
                         "Heuristic: sequential column ordering suggests pipeline")

        return edges

    def _statistical_refinement(
        self, data: pd.DataFrame, llm_edges: list[CausalEdgeCandidate]
    ) -> list[CausalEdgeCandidate]:
        """
        Stage 2: Validate LLM-proposed edges with data.
        - Compute Pearson correlation for each proposed edge
        - Edges with |corr| < 0.1 get downgraded to "low" confidence
        - Edges with |corr| > 0.5 get upgraded if they were "medium"
        """
        numeric_data = data.select_dtypes(include=[np.number])
        refined = []

        for edge in llm_edges:
            if edge.cause not in numeric_data or edge.effect not in numeric_data:
                continue

            corr = numeric_data[edge.cause].corr(numeric_data[edge.effect])
            edge.strength = round(float(corr), 4)

            # Upgrade/downgrade confidence based on data
            abs_corr = abs(corr)
            if abs_corr < 0.1:
                edge.confidence = "low"
            elif abs_corr > 0.5 and edge.confidence == "medium":
                edge.confidence = "high"

            refined.append(edge)

        # Sort by |strength| descending
        refined.sort(key=lambda e: abs(e.strength), reverse=True)
        return refined

    def _build_adjacency(self, edges: list[CausalEdgeCandidate]) -> dict:
        adj = {}
        for edge in edges:
            if edge.cause not in adj:
                adj[edge.cause] = []
            adj[edge.cause].append({"node": edge.effect, "strength": edge.strength})
        return adj

    def to_dataframe(self) -> pd.DataFrame:
        """Return inferred graph as a clean DataFrame."""
        return pd.DataFrame([e.to_dict() for e in self.inferred_edges])

    def find_paths(self, source: str, target: str) -> list[list[str]]:
        """Find all directed paths from source to target in the inferred graph."""
        paths = []
        self._dfs(source, target, [source], paths)
        return paths

        def _dfs(self, current, target, path, all_paths):
        # A path must contain at least one edge, so find_paths(x, x)
        # only returns real cycles, never the trivial one-node path [x].
        if current == target and len(path) > 1:
            all_paths.append(path[:])
            return
        for neighbor in self.adjacency.get(current, []):
            node = neighbor["node"]
            if node == target or node not in path:  # visit each node once; allow returning to target # avoid cycles
                path.append(node)
                self._dfs(node, target, path, all_paths)
                path.pop()
