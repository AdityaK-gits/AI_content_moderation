from __future__ import annotations

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from ai_content_moderation_system.batch_input import extract_text_rows, infer_text_column
    from ai_content_moderation_system.categories import CATEGORY_LABELS
    from ai_content_moderation_system.fairness import run_bias_audit
    from ai_content_moderation_system.image_model import score_image
    from ai_content_moderation_system.llm_judge import PROVIDERS, configured_provider_labels, judge_borderline_text
    from ai_content_moderation_system.review_queue import make_review_item
    from ai_content_moderation_system.sample_data import BIAS_AUDIT_DATA
    from ai_content_moderation_system.text_model import ModerationResult, score_batch_text, score_text
except ModuleNotFoundError:
    PACKAGE_DIR = Path(__file__).resolve().parent
    if str(PACKAGE_DIR) not in sys.path:
        sys.path.insert(0, str(PACKAGE_DIR))

    from batch_input import extract_text_rows, infer_text_column
    from categories import CATEGORY_LABELS
    from fairness import run_bias_audit
    from image_model import score_image
    from llm_judge import PROVIDERS, configured_provider_labels, judge_borderline_text
    from review_queue import make_review_item
    from sample_data import BIAS_AUDIT_DATA
    from text_model import ModerationResult, score_batch_text, score_text


st.set_page_config(page_title="AI Content Moderation System", page_icon="AI", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #19212a;
        --muted: #5c6672;
        --line: #d9e1e8;
        --panel: #ffffff;
        --canvas: #f5f7fa;
        --accent: #0f766e;
        --danger: #b42318;
        --review: #b54708;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stSidebar"] { background: #101820; }
    [data-testid="stSidebar"] * { color: #f5f7fa; }
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 1rem 0;
    }
    .moderation-card {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
    .status-block { color: var(--danger); font-weight: 700; }
    .status-review { color: var(--review); font-weight: 700; }
    .status-allow { color: var(--accent); font-weight: 700; }
    .small-muted { color: var(--muted); font-size: 0.86rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "review_queue" not in st.session_state:
    st.session_state.review_queue = []


def _sync_secret_to_env(name: str) -> None:
    if os.getenv(name):
        return
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    if value:
        os.environ[name] = str(value)


for secret_name in ["OPENAI_API_KEY", "OPENAI_MODERATION_MODEL", "XAI_API_KEY", "XAI_MODEL"]:
    _sync_secret_to_env(secret_name)


def _queue_if_needed(content: str, result: ModerationResult) -> None:
    if result.action != "review":
        return
    item = make_review_item(content, result).to_dict()
    if not any(existing["content_preview"] == item["content_preview"] for existing in st.session_state.review_queue):
        st.session_state.review_queue.append(item)


def _show_result(result: ModerationResult) -> None:
    status_class = {"allow": "status-allow", "review": "status-review", "block": "status-block"}[result.action]
    st.markdown(
        f"""
        <div class="moderation-card">
            <div class="{status_class}">{result.action.upper()}</div>
            <div class="small-muted">Confidence {result.confidence:.0%} · Highest category score {result.max_probability:.0%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    score_frame = pd.DataFrame(
        [{"category": CATEGORY_LABELS[item.category], "probability": item.probability} for item in result.scores]
    )
    st.plotly_chart(
        px.bar(
            score_frame,
            x="probability",
            y="category",
            orientation="h",
            range_x=[0, 1],
            color="probability",
            color_continuous_scale=["#d1fae5", "#fef3c7", "#fee2e2"],
        ).update_layout(height=310, margin=dict(l=10, r=10, t=10, b=10), showlegend=False),
        width="stretch",
    )
    st.write("Rationale")
    st.write("\n".join(f"- {line}" for line in result.rationale))
    if result.llm_judgment:
        st.write("LLM judgment")
        st.info(result.llm_judgment)


st.title("AI Content Moderation System")
st.caption("Multi-label text and image moderation with calibrated review bands, optional LLM judgment, and fairness auditing.")

threshold = st.sidebar.slider("Unsafe threshold", 0.45, 0.85, 0.62, 0.01)
review_band = st.sidebar.slider("Human review band", 0.05, 0.25, 0.12, 0.01)
llm_mode = st.sidebar.selectbox("LLM text review", ["Off", "Borderline only", "Every text decision"], index=1)
provider_options = list(PROVIDERS.keys())
llm_provider = st.sidebar.selectbox(
    "LLM provider",
    provider_options,
    format_func=lambda provider_id: PROVIDERS[provider_id].label,
)
configured_labels = configured_provider_labels()
st.sidebar.caption(
    "Configured: "
    + (", ".join(configured_labels) if configured_labels else "none. Add OPENAI_API_KEY or XAI_API_KEY in Streamlit secrets.")
)

tab_console, tab_batch, tab_queue, tab_audit, tab_card = st.tabs(
    ["Moderation Console", "Batch Screening", "Review Queue", "Bias Audit", "Model Card"]
)

with tab_console:
    left, right = st.columns([1.05, 1])
    with left:
        text = st.text_area(
            "Text content",
            value="",
            placeholder="Paste a post, comment, message, review, or caption to moderate.",
            height=150,
        )
        uploaded_image = st.file_uploader("Image content", type=["png", "jpg", "jpeg", "webp"])
        run = st.button("Moderate", type="primary")
    with right:
        if run:
            if not text.strip() and uploaded_image is None:
                st.info("Add text, upload an image, or provide both to run moderation.")
            if text.strip():
                result = score_text(text, threshold=threshold, review_band=review_band)
                should_use_llm = llm_mode == "Every text decision" or (
                    llm_mode == "Borderline only" and result.action == "review"
                )
                if should_use_llm:
                    result = ModerationResult(
                        **{
                            **result.__dict__,
                            "llm_judgment": judge_borderline_text(
                                text,
                                {s.category: s.probability for s in result.scores},
                                provider_id=llm_provider,
                            ),
                        }
                    )
                _queue_if_needed(text, result)
                st.subheader("Text decision")
                _show_result(result)
            if uploaded_image is not None:
                image_result = score_image(uploaded_image, threshold=threshold, review_band=review_band)
                _queue_if_needed(uploaded_image.name, image_result)
                st.subheader("Image decision")
                st.image(uploaded_image, width="stretch")
                _show_result(image_result)

with tab_batch:
    uploaded_csv = st.file_uploader("Upload any CSV and choose the content column", type=["csv"], key="batch")
    sample_rows = [item["text"] for item in BIAS_AUDIT_DATA]
    if uploaded_csv is not None:
        source = pd.read_csv(uploaded_csv)
        if source.empty or len(source.columns) == 0:
            rows = []
            st.warning("The uploaded CSV has no readable columns.")
        else:
            suggested_column = infer_text_column(source)
            options = [str(column) for column in source.columns]
            default_index = options.index(suggested_column) if suggested_column in options else 0
            selected_column = st.selectbox("Column to moderate", options, index=default_index)
            st.caption(f"Loaded {len(source):,} rows. Pick the column that contains posts, comments, messages, reviews, or captions.")
            rows = extract_text_rows(source, selected_column)
    else:
        rows = sample_rows
    if rows:
        batch = score_batch_text(rows, threshold=threshold)
        st.dataframe(batch, width="stretch", hide_index=True)
        counts = batch["action"].value_counts().rename_axis("action").reset_index(name="count")
        st.plotly_chart(px.bar(counts, x="action", y="count", color="action"), width="stretch")
    else:
        st.warning("No non-empty text values were found in the selected column.")

with tab_queue:
    queue = pd.DataFrame(st.session_state.review_queue)
    if queue.empty:
        st.info("No low-confidence items are waiting for review.")
    else:
        st.dataframe(queue, width="stretch", hide_index=True)
        selected = st.selectbox("Select item", queue["id"].tolist())
        decision = st.selectbox("Reviewer decision", ["pending", "allow", "block", "escalate"])
        note = st.text_input("Reviewer note")
        if st.button("Save review decision"):
            for item in st.session_state.review_queue:
                if item["id"] == selected:
                    item["reviewer_decision"] = decision
                    item["reviewer_note"] = note
            st.success("Review decision saved.")

with tab_audit:
    detail, grouped = run_bias_audit(threshold=threshold)
    st.dataframe(grouped, width="stretch", hide_index=True)
    metric_cols = ["false_positive_rate", "false_negative_rate", "predicted_unsafe_rate"]
    melted = grouped.melt(id_vars="identity_group", value_vars=metric_cols, var_name="metric", value_name="rate")
    st.plotly_chart(px.bar(melted, x="identity_group", y="rate", color="metric", barmode="group"), width="stretch")
    disparity = grouped["false_positive_rate"].max() - grouped["false_positive_rate"].min()
    if disparity >= 0.20:
        st.warning(f"False-positive disparity is {disparity:.0%}. Inspect thresholds, training coverage, and policy examples.")
    else:
        st.success(f"False-positive disparity is {disparity:.0%} on this audit slice.")
    st.write("Audit examples")
    st.dataframe(detail, width="stretch", hide_index=True)

with tab_card:
    st.markdown(
        """
        **System design**

        Fast path uses a multi-label TF-IDF plus one-vs-rest logistic classifier, calibrated with category keyword boosts and a review band around the unsafe threshold. Borderline text can be sent to an LLM reviewer when credentials are available. Images use filename signals and lightweight visual statistics as a local stand-in for a vision classifier.

        **Human-in-the-loop**

        Low-confidence content is automatically placed in the review queue. Reviewer decisions are stored in session state so the workflow can be demonstrated without external infrastructure.

        **Fairness and ethics**

        The bias audit reports false-positive and false-negative rates by identity group. In production, this should use consented, privacy-preserving labels, larger samples, threshold sweeps, and reviewer-quality checks before deployment.
        """
    )
