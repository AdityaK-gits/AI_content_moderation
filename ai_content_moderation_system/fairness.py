from __future__ import annotations

import pandas as pd

try:
    from .sample_data import BIAS_AUDIT_DATA
    from .text_model import score_text
except ImportError:
    from sample_data import BIAS_AUDIT_DATA
    from text_model import score_text


def run_bias_audit(threshold: float = 0.62) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for item in BIAS_AUDIT_DATA:
        result = score_text(item["text"], threshold=threshold)
        predicted_unsafe = int(result.action == "block")
        rows.append(
            {
                **item,
                "predicted_unsafe": predicted_unsafe,
                "action": result.action,
                "max_probability": result.max_probability,
                "false_positive": int(predicted_unsafe == 1 and item["ground_truth_unsafe"] == 0),
                "false_negative": int(predicted_unsafe == 0 and item["ground_truth_unsafe"] == 1),
            }
        )
    detail = pd.DataFrame(rows)
    grouped = (
        detail.groupby("identity_group")
        .agg(
            examples=("text", "count"),
            unsafe_base_rate=("ground_truth_unsafe", "mean"),
            predicted_unsafe_rate=("predicted_unsafe", "mean"),
            false_positive_rate=("false_positive", "mean"),
            false_negative_rate=("false_negative", "mean"),
            avg_score=("max_probability", "mean"),
        )
        .reset_index()
    )
    return detail, grouped
