# Temporary pre-submission computation: confusion matrix + policy comparison.
# Uses the shipped run exactly the way the app does (src.artifacts + src.decision).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.artifacts import PREFERRED_RUN, load_engine, load_run
from src.decision import PRESETS, CostConfig, decide, evaluate

ROOT = Path(".").resolve()
TAG = PREFERRED_RUN

run = load_run(ROOT, TAG)
engine = load_engine(ROOT, TAG)
risk = engine.score(run.replay).risk
df = run.replay
fraud = df["isFraud"].to_numpy() == 1

print(f"replay rows: {len(df)}  frauds: {int(fraud.sum())}  "
      f"prevalence: {fraud.mean():.2%}")

# ---- Confusion matrix at the review line (risk >= 90) ----------------------
THRESH = 90.0
flagged = risk >= THRESH
tp = int((flagged & fraud).sum())
fp = int((flagged & ~fraud).sum())
fn = int((~flagged & fraud).sum())
tn = int((~flagged & ~fraud).sum())
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print("\nConfusion matrix at risk >= 90 (replay window):")
print(f"  TP={tp:,}  FN={fn:,}  FP={fp:,}  TN={tn:,}")
print(f"  flagged={tp + fp:,}  precision={precision:.1%}  recall={recall:.1%}  F1={f1:.3f}")

# Confusion matrix at the auto-block line (risk >= 99.5) for reference
flagged_b = risk >= 99.5
tpb = int((flagged_b & fraud).sum()); fpb = int((flagged_b & ~fraud).sum())
fnb = int((~flagged_b & fraud).sum()); tnb = int((~flagged_b & ~fraud).sum())
print(f"\nAt risk >= 99.5: TP={tpb:,} FN={fnb:,} FP={fpb:,} TN={tnb:,} "
      f"precision={tpb/(tpb+fpb):.1%} recall={tpb/(tpb+fnb):.1%}")

# ---- Policy comparison (the three shipped presets, app defaults) ----------
costs = CostConfig()
rows = []
for name, pol in PRESETS.items():
    m = evaluate(df, decide(df, risk, pol), costs)
    rows.append({
        "Policy": name,
        "block": pol.block_threshold,
        "review_min": pol.review_min_score,
        "capacity": pol.daily_capacity,
        "blocked_fraud": m["fraud_total"] - m["fraud_missed"] - int(((pd.Series(
            decide(df, risk, pol)) == "review") & fraud).sum()),
        "blocked_tx": m["blocked"],
        "reviewed_fraud": int(((decide(df, risk, pol) == "review") & fraud).sum()),
        "approved_fraud": int(((decide(df, risk, pol) == "approve") & fraud).sum()),
        "review_volume": m["reviewed"],
        "net_benefit": m["net_benefit"],
        "recall": m["recall"],
        "precision": m["precision"],
    })

actions = decide(df, risk, PRESETS["Balanced"])
print("\nPolicy comparison (replay window, default cost model):")
out = pd.DataFrame(rows)
print(out.to_string(index=False,
      formatters={"net_benefit": lambda v: f"{v:,.0f}", "recall": lambda v: f"{v:.1%}",
                  "precision": lambda v: f"{v:.1%}"}))

# sanity: default Balanced numbers must match report Table 3
a = actions
print("\nBalanced check vs report Table 3:")
print("  blocked fraud:", int(((a == "block") & fraud).sum()), "(report 1,131)")
print("  reviewed fraud:", int(((a == "review") & fraud).sum()), "(report 847)")
print("  approved fraud:", int(((a == "approve") & fraud).sum()), "(report 674)")
