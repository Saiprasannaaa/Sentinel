from dotenv import load_dotenv
import os
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
api_key = os.getenv("ANTHROPIC_API_KEY")
print("API key found: running with LLM narration." if api_key else "No API key found: running in stats-only mode.")
from sentinel.bench.generator import SentinelBenchGenerator
from sentinel.pipeline import SentinelPipeline
gen = SentinelBenchGenerator(output_dir="data/bench")
pre, post, gt = gen.generate("scenario_d", drift_type="mean_shift", drift_magnitude=2.5)
pipeline = SentinelPipeline(provider="anthropic", stats_only=not api_key)
report = pipeline.run(reference_data=pre, current_data=post, schema_context={"partner_logins": "Partner logins per month", "deals_created": "New deals in pipeline", "deals_closed": "Deals closed", "quarterly_revenue": "Revenue in USD"}, simulate_features=[{"feature": "partner_logins", "delta": -20, "type": "percentage"}])
print(report.summary())
