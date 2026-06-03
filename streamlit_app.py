from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "app_data"
CACHE_PATH = DATA_DIR / "llm_feature_cache_english_reason.csv"
COMPARISON_IMG = DATA_DIR / "comparison_result.png"
IMPORTANCE_IMG = DATA_DIR / "feature_importance.png"


METRIC_CONFIG = [
    ("llm_demand_score", "Demand Score", "0-10", "demand_reason", "Overall expected demand strength."),
    ("llm_trend_signal", "Trend Signal", "-1 / 0 / 1", "trend_reason", "Direction of recent demand movement."),
    ("llm_urgency", "Urgency", "0-1", "urgency_reason", "Near-term purchase pressure."),
    ("llm_conversion_quality", "Conversion Quality", "0-1", "conversion_reason", "Quality of conversion flow."),
    ("llm_purchase_intent", "Purchase Intent", "0-1", "conversion_reason", "Likelihood that interest becomes purchases."),
    ("llm_demand_stability", "Demand Stability", "0-1", "trend_reason", "Reliability of the demand pattern."),
    ("llm_anomaly_risk", "Anomaly Risk", "0-1", "risk_reason", "Risk of abnormal spikes or noise."),
]


@st.cache_data(show_spinner=False)
def load_llm_cache() -> pd.DataFrame:
    df = pd.read_csv(CACHE_PATH, encoding="utf-8-sig")
    df = df.sort_values(["llm_is_covered", "llm_demand_score"], ascending=[False, False])
    return df.reset_index(drop=True)


def value_text(value: float, column: str) -> str:
    if column == "llm_trend_signal":
        if value > 0:
            return "1 Rising"
        if value < 0:
            return "-1 Falling"
        return "0 Stable"
    if column == "llm_demand_score":
        return f"{value:.1f}"
    return f"{value:.2f}"


def value_width(value: float, column: str) -> int:
    if column == "llm_trend_signal":
        return int(((value + 1) / 2) * 100)
    if column == "llm_demand_score":
        return int((value / 10) * 100)
    return int(value * 100)


def setup_style() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; max-width: 1240px; }
        h1, h2, h3, p, div { letter-spacing: 0; }
        .top-band {
            border: 1px solid #d8dee8;
            border-radius: 8px;
            padding: 18px 20px;
            background: #f8fafc;
            margin-bottom: 16px;
        }
        .app-title { font-size: 28px; font-weight: 760; color: #132238; margin-bottom: 6px; }
        .app-subtitle { color: #526071; font-size: 15px; line-height: 1.55; }
        .metric-card {
            border: 1px solid #d7deea;
            border-radius: 8px;
            background: white;
            padding: 15px 16px;
            margin-bottom: 13px;
            min-height: 232px;
        }
        .metric-top { display: flex; justify-content: space-between; gap: 12px; align-items: flex-start; }
        .metric-title { color: #12243a; font-size: 17px; font-weight: 760; margin-bottom: 4px; }
        .metric-desc { color: #5a6575; font-size: 13px; line-height: 1.35; }
        .metric-value { min-width: 82px; text-align: right; color: #0f3f77; font-size: 24px; font-weight: 800; }
        .metric-range { color: #778293; font-size: 12px; margin-top: 10px; }
        .bar-bg { height: 8px; background: #e7ecf3; border-radius: 999px; overflow: hidden; margin: 7px 0 12px 0; }
        .bar-fill { height: 8px; background: #2f6db3; border-radius: 999px; }
        .reason-title { color: #1f2f46; font-size: 13px; font-weight: 720; margin-bottom: 4px; }
        .reason-text { color: #354255; font-size: 13px; line-height: 1.45; }
        .summary-box {
            border-left: 4px solid #2f6db3;
            background: #f5f8fc;
            padding: 14px 16px;
            border-radius: 6px;
            color: #28364a;
            line-height: 1.55;
            margin: 8px 0 14px 0;
        }
        div.stButton > button { width: 100%; border-radius: 7px; height: 44px; font-weight: 760; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(column: str, title: str, scale: str, reason_col: str, description: str, row: pd.Series) -> None:
    value = float(row[column])
    width = max(0, min(100, value_width(value, column)))
    reason = str(row.get(reason_col, "")).strip()
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-top">
                <div>
                    <div class="metric-title">{title}</div>
                    <div class="metric-desc">{description}</div>
                </div>
                <div class="metric-value">{value_text(value, column)}</div>
            </div>
            <div class="metric-range">Scale: {scale}</div>
            <div class="bar-bg"><div class="bar-fill" style="width:{width}%"></div></div>
            <div class="reason-title">LLM rationale</div>
            <div class="reason-text">{reason}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="LLM Demand Judgment", layout="wide")
    setup_style()
    df = load_llm_cache()

    st.markdown(
        """
        <div class="top-band">
            <div class="app-title">LLM 보조 판단 기반 이커머스 수요예측 데모</div>
            <div class="app-subtitle">
                2019년 10~11월 전체 이커머스 행동 로그로 생성한 7차 LLM 판단 캐시를 사용합니다.
                LLM은 segment별 수요 신호 7개와 영어 근거를 생성했고, 예측 모델에는 숫자 피처만 입력했습니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([0.36, 0.64], gap="large")
    with left:
        st.subheader("데이터 및 분석 대상")
        st.dataframe(
            pd.DataFrame(
                {
                    "item": [
                        "source period",
                        "source rows",
                        "prediction unit",
                        "LLM segments",
                        "LLM numeric metrics",
                        "model input",
                    ],
                    "value": [
                        "2019-Oct + 2019-Nov",
                        "109,950,743 raw log rows",
                        "product_id x year_week",
                        f"{len(df):,}",
                        "7",
                        "numeric features only",
                    ],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        search = st.text_input("Segment 검색", placeholder="예: apple, rising, holiday=1")
        shown = df.copy()
        if search.strip():
            shown = shown[shown["llm_segment_key"].str.contains(search.strip(), case=False, na=False)]
        if shown.empty:
            st.warning("검색 조건에 맞는 segment가 없습니다.")
            return

        segment = st.selectbox("Segment", shown["llm_segment_key"].tolist())
        selected = df[df["llm_segment_key"] == segment].iloc[0]
        run_llm = st.button("LLM 보조 판단", type="primary")

        st.caption("7차 전체 데이터 모델 성능")
        st.dataframe(
            pd.DataFrame(
                {
                    "metric": ["MAE", "RMSE", "MAPE", "R2", "RMSLE", "WAPE"],
                    "baseline": [1.0263, 21.8767, 60.6779, 0.6962, 0.3044, 58.6435],
                    "llm_augmented": [0.8338, 19.7592, 57.1322, 0.7522, 0.2972, 47.6437],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with right:
        if not run_llm:
            st.info("Segment를 선택한 뒤 `LLM 보조 판단` 버튼을 누르세요.")
            if COMPARISON_IMG.exists():
                st.image(str(COMPARISON_IMG), caption="7차 결과: Baseline vs LLM-augmented")
            return

        st.subheader("LLM 보조 판단 결과")
        st.markdown(f"**Selected segment:** `{segment}`")
        st.markdown(f"<div class='summary-box'>{selected['summary']}</div>", unsafe_allow_html=True)

        cols = st.columns(2, gap="medium")
        for idx, config in enumerate(METRIC_CONFIG):
            with cols[idx % 2]:
                metric_card(*config, selected)

        with st.expander("Raw JSON-like numeric output", expanded=False):
            st.json({config[0].replace("llm_", ""): float(selected[config[0]]) for config in METRIC_CONFIG})

        with st.expander("모델 그래프", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                if COMPARISON_IMG.exists():
                    st.image(str(COMPARISON_IMG), caption="Metric comparison")
            with c2:
                if IMPORTANCE_IMG.exists():
                    st.image(str(IMPORTANCE_IMG), caption="Feature importance")


if __name__ == "__main__":
    main()
