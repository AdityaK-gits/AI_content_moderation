from __future__ import annotations

import pandas as pd

PREFERRED_TEXT_COLUMNS = [
    "text",
    "content",
    "comment",
    "comments",
    "message",
    "messages",
    "post",
    "caption",
    "body",
    "review",
    "description",
    "title",
]


def infer_text_column(dataframe: pd.DataFrame) -> str | None:
    """Pick the most likely text column from an arbitrary uploaded CSV."""
    if dataframe.empty or len(dataframe.columns) == 0:
        return None

    normalized = {str(column).strip().lower(): column for column in dataframe.columns}
    for preferred in PREFERRED_TEXT_COLUMNS:
        if preferred in normalized:
            return str(normalized[preferred])

    candidates: list[tuple[float, str]] = []
    for column in dataframe.columns:
        series = dataframe[column].dropna()
        if series.empty:
            continue
        as_text = series.astype(str).str.strip()
        non_empty = as_text[as_text != ""]
        if non_empty.empty:
            continue
        average_length = float(non_empty.str.len().mean())
        unique_ratio = float(non_empty.nunique() / len(non_empty))
        text_score = average_length * unique_ratio
        candidates.append((text_score, str(column)))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def extract_text_rows(dataframe: pd.DataFrame, column: str) -> list[str]:
    if column not in dataframe.columns:
        return []
    rows = dataframe[column].dropna().astype(str).str.strip()
    return rows[rows != ""].tolist()

