"""Streamlit dashboard for exploring data and predicting student GPA."""

from __future__ import annotations

import base64
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Student_performance_data.csv"
MODEL_PATH = ROOT / "student_gpa_model.pkl"
GPA_DISTRIBUTION_PATH = ROOT / "assets" / "gpa-distribution.png"
ABSENCES_GPA_PATH = ROOT / "assets" / "absences-vs-gpa.png"
CORRELATION_HEATMAP_PATH = ROOT / "assets" / "correlation-heatmap.png"
HERO_ILLUSTRATION_PATH = ROOT / "assets" / "student-success-illustration.svg"
PLOTLY_TEMPLATE = "plotly_white"
COLORS = {
    "violet": "#6957E8",
    "teal": "#20B8A7",
    "blue": "#5798F5",
    "coral": "#F17D68",
    "ink": "#182033",
    "muted": "#78839A",
}
GENDER_LABELS = {0: "Male", 1: "Female"}
ETHNICITY_LABELS = {
    0: "Caucasian",
    1: "African American",
    2: "Asian",
    3: "Other",
}
PARENT_EDUCATION_LABELS = {
    0: "None",
    1: "High school",
    2: "Some college",
    3: "Bachelor's degree",
    4: "Higher education",
}

st.set_page_config(
    page_title="Scholar — Student Performance",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner=False)
def load_model_artifact() -> dict[str, Any]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}. Run `python train_model.py` first."
        )
    with MODEL_PATH.open("rb") as model_file:
        artifact = pickle.load(model_file)
    if not isinstance(artifact, dict) or not {
        "pipeline",
        "feature_columns",
        "best_k",
        "cv_scores",
        "validation_metrics",
    }.issubset(artifact):
        raise ValueError(f"Model artifact has an unexpected format: {MODEL_PATH}")
    return artifact


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root { --ink: #182033; --muted: #78839a; --line: #e8ebf3; }
        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        .stApp { background: #f5f7fc; }
        [data-testid="stHeader"] { background: rgba(245,247,252,.86); }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #171d35 0%, #202747 100%);
        }
        [data-testid="stSidebar"] * { color: #eef0ff; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 12px; padding: 9px 11px; margin: 3px 0;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(255,255,255,.09);
        }
        .brand { display:flex; align-items:center; gap:11px; padding:9px 5px 25px; }
        .brand-mark {
            width:39px; height:39px; display:grid; place-items:center;
            border-radius:13px; color:white; font-size:19px;
            background:linear-gradient(135deg,#8272fa,#42cbb6);
            box-shadow:0 7px 20px rgba(105,87,232,.28);
        }
        .brand-name { font:800 21px Inter, ui-sans-serif, system-ui, sans-serif; letter-spacing:-.7px; }
        .brand-caption { color:#aeb6d1!important; font-size:11px; margin-top:-3px; }
        .hero {
            display:flex; align-items:center; justify-content:space-between; gap:25px;
            padding:31px 35px; margin:5px 0 25px; border-radius:24px;
            color:#fff; position:relative; overflow:hidden;
            background:linear-gradient(115deg,#222b50 0%,#5143a3 59%,#6255d7 100%);
            box-shadow:0 14px 36px rgba(45,48,105,.17);
        }
        .hero-copy { position:relative; z-index:1; max-width:620px; }
        .hero-art {
            display:block; position:relative; z-index:1; flex:0 0 36%;
            width:36%; max-width:330px; height:auto;
            filter:drop-shadow(0 10px 18px rgba(13,20,53,.17));
        }
        .hero:after {
            content:''; position:absolute; width:270px; height:270px; right:6%;
            top:-145px; border:1px solid rgba(255,255,255,.17); border-radius:50%;
            box-shadow:0 0 0 26px rgba(255,255,255,.035),0 0 0 54px rgba(255,255,255,.025);
        }
        .eyebrow {
            color:#b9f1e7; font-size:11px; font-weight:700; letter-spacing:1.55px;
            text-transform:uppercase; margin-bottom:10px;
        }
        .hero h1 {
            color:white; font:800 clamp(27px,3.2vw,40px) Inter, ui-sans-serif, system-ui, sans-serif;
            letter-spacing:-1.35px; margin:0 0 9px;
        }
        .hero p { color:#e1e4ff; max-width:620px; font-size:14px; margin:0; }
        .section-title {
            color:var(--ink); font:700 19px Inter, ui-sans-serif, system-ui, sans-serif;
            letter-spacing:-.35px; margin:17px 0 3px;
        }
        .section-caption { color:var(--muted); font-size:13px; margin:0 0 14px; }
        [data-testid="stMetric"] {
            background:white; border:1px solid var(--line); border-radius:17px;
            padding:17px 19px; box-shadow:0 4px 14px rgba(33,45,79,.035);
        }
        [data-testid="stMetricLabel"] { color:#748099; font-size:12px; }
        [data-testid="stMetricValue"] {
            color:#222a42; font:700 26px Inter, ui-sans-serif, system-ui, sans-serif;
        }
        [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
            background:white; border:1px solid var(--line); border-radius:17px;
            padding:8px; box-shadow:0 4px 14px rgba(33,45,79,.035);
        }
        .note-card {
            padding:16px 18px; border:1px solid #dfe9ff; border-radius:15px;
            background:linear-gradient(110deg,#f0f3ff,#effbf8); color:#48546e;
            font-size:13px; line-height:1.6;
        }
        div.stButton > button, div[data-testid="stFormSubmitButton"] button {
            border:0; color:white; font-weight:700; border-radius:11px;
            padding:11px 20px; background:linear-gradient(100deg,#6957e8,#8272fa);
            box-shadow:0 6px 16px rgba(105,87,232,.2);
        }
        div.stButton > button:hover, div[data-testid="stFormSubmitButton"] button:hover {
            color:white; border:0; filter:brightness(1.05);
        }
        .prediction-card {
            padding:24px; border-radius:19px; color:#fff;
            background:linear-gradient(120deg,#252f57,#5143a3);
        }
        .prediction-card small { color:#c8ccf8; letter-spacing:1px; text-transform:uppercase; }
        .prediction-value {
            font:800 48px Inter, ui-sans-serif, system-ui, sans-serif; letter-spacing:-2px; margin:4px 0;
        }
        .footer {
            color:#8992a7; text-align:center; font-size:11px;
            padding:28px 0 8px; border-top:1px solid #e8ebf3; margin-top:35px;
        }
        @media (max-width: 700px) {
            .hero { display:block; padding:24px 22px; border-radius:19px; }
            .hero:after { right:-28%; }
            .hero-art { width:68%; max-height:145px; margin:12px 0 -12px auto; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(
    title: str,
    subtitle: str,
    eyebrow: str,
    illustration_path: Path | None = None,
) -> None:
    illustration = ""
    if illustration_path is not None:
        if not illustration_path.is_file():
            raise FileNotFoundError(f"Hero illustration not found: {illustration_path}")
        encoded_image = base64.b64encode(illustration_path.read_bytes()).decode("ascii")
        illustration = (
            '<img class="hero-art" '
            'alt="Books, a graduation cap, and a rising academic progress chart" '
            f'src="data:image/svg+xml;base64,{encoded_image}">'
        )
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-copy">
                <div class="eyebrow">{eyebrow}</div>
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
            {illustration}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, caption: str = "") -> None:
    st.markdown(
        f'<div class="section-title">{title}</div>'
        f'<div class="section-caption">{caption}</div>',
        unsafe_allow_html=True,
    )


def chart_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=12, r=16, t=22, b=12),
        font=dict(family="Inter, sans-serif", color=COLORS["muted"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e8ebf3")
    fig.update_yaxes(gridcolor="#edf0f6", zeroline=False)
    return fig


def render_overview(data: pd.DataFrame, artifact: dict[str, Any]) -> None:
    render_hero(
        "See the story behind student performance.",
        "Explore academic patterns in the data, then get a GPA estimate from a "
        "validated K-nearest-neighbors model.",
        "STUDENT SUCCESS • ANALYTICS",
        illustration_path=HERO_ILLUSTRATION_PATH,
    )
    average_gpa = data["GPA"].mean()
    median_study = data["StudyTimeWeekly"].median()
    metrics = st.columns(4)
    metrics[0].metric("Students analyzed", f"{len(data):,}")
    metrics[1].metric("Average GPA", f"{average_gpa:.2f}", "out of 4.00")
    metrics[2].metric("Median study time", f"{median_study:.1f} hrs / week")
    metrics[3].metric(
        "Model holdout R²",
        f"{artifact['validation_metrics']['r2']:.0%}",
        f"Best k = {artifact['best_k']}",
    )

    section_heading(
        "Explore the academic patterns",
        "GPA distribution and its relationship with student absences.",
    )
    chart_columns = st.columns(2, gap="large")
    for column, chart_path, caption in (
        (chart_columns[0], GPA_DISTRIBUTION_PATH, "GPA distribution"),
        (chart_columns[1], ABSENCES_GPA_PATH, "Absences compared with GPA"),
    ):
        if not chart_path.is_file():
            raise FileNotFoundError(f"Chart image not found: {chart_path}")
        with column:
            st.image(str(chart_path), caption=caption, width="stretch")

    section_heading(
        "Feature correlations",
        "A view of how the numeric features relate to one another.",
    )
    if not CORRELATION_HEATMAP_PATH.is_file():
        raise FileNotFoundError(f"Correlation heatmap not found: {CORRELATION_HEATMAP_PATH}")
    heatmap_column, insight_column = st.columns([1.5, 1], gap="large")
    with heatmap_column:
        st.image(
            str(CORRELATION_HEATMAP_PATH),
            caption="Correlation heatmap for student profile and academic features",
            width="stretch",
        )
    with insight_column:
        absence_correlation = data["Absences"].corr(data["GPA"])
        st.markdown(
            f'<div class="note-card"><b>What stands out</b><br><br>'
            f'Absences and GPA have a correlation of '
            f'<b>{absence_correlation:.2f}</b> in this dataset. Correlation '
            'describes an association, not proof that one factor causes the '
            'other.<br><br><b>Modeling safeguard</b><br><br>GradeClass is '
            'derived from GPA, so it is excluded from prediction inputs to '
            'avoid leaking the target into the model.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="note-card"><b>About these charts</b> &nbsp; The plots '
        'reflect the supplied student dataset. GradeClass appears in the '
        'exploratory heatmap but is not used to predict GPA.</div>',
        unsafe_allow_html=True,
    )


def render_prediction(artifact: dict[str, Any]) -> None:
    render_hero(
        "A clearer view of the road ahead.",
        "Enter a student's profile to estimate GPA from study habits, "
        "attendance, and support factors.",
        "PERSONALIZED ESTIMATE",
    )
    st.markdown(
        '<div class="note-card">This is a statistical estimate based on '
        'historical data, not a guarantee or a judgment of a student. '
        'Choose descriptive values below; the app maps each choice to the '
        'matching category used by the model.</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        st.markdown("#### Student profile")
        first, second, third = st.columns(3)
        with first:
            age = st.selectbox("Age", options=[15, 16, 17, 18], index=2)
            gender = st.selectbox(
                "Gender",
                options=list(GENDER_LABELS),
                format_func=lambda value: GENDER_LABELS[value],
            )
            ethnicity = st.selectbox(
                "Ethnicity",
                options=list(ETHNICITY_LABELS),
                format_func=lambda value: ETHNICITY_LABELS[value],
            )
            parent_education = st.selectbox(
                "Parent education",
                options=list(PARENT_EDUCATION_LABELS),
                format_func=lambda value: PARENT_EDUCATION_LABELS[value],
            )
        with second:
            study_time = st.slider(
                "Study time (hours / week)", min_value=0.0, max_value=20.0, value=10.0, step=0.5
            )
            absences = st.slider("Absences", min_value=0, max_value=29, value=5)
            tutoring = st.selectbox("Tutoring", options=[0, 1], format_func=lambda value: "No" if value == 0 else "Yes")
            parental_support = st.select_slider(
                "Parental support code", options=[0, 1, 2, 3, 4], value=2
            )
        with third:
            extracurricular = st.selectbox(
                "Extracurricular activities",
                options=[0, 1],
                format_func=lambda value: "No" if value == 0 else "Yes",
            )
            sports = st.selectbox("Sports", options=[0, 1], format_func=lambda value: "No" if value == 0 else "Yes")
            music = st.selectbox("Music", options=[0, 1], format_func=lambda value: "No" if value == 0 else "Yes")
            volunteering = st.selectbox(
                "Volunteering", options=[0, 1], format_func=lambda value: "No" if value == 0 else "Yes"
            )

        submitted = st.form_submit_button("Estimate GPA")

    if submitted:
        student = pd.DataFrame(
            [
                {
                    "Age": age,
                    "Gender": gender,
                    "Ethnicity": ethnicity,
                    "ParentalEducation": parent_education,
                    "StudyTimeWeekly": study_time,
                    "Absences": absences,
                    "Tutoring": tutoring,
                    "ParentalSupport": parental_support,
                    "Extracurricular": extracurricular,
                    "Sports": sports,
                    "Music": music,
                    "Volunteering": volunteering,
                }
            ],
            columns=artifact["feature_columns"],
        )
        estimate = float(artifact["pipeline"].predict(student)[0])
        st.markdown(
            f'<div class="prediction-card"><small>Estimated GPA</small>'
            f'<div class="prediction-value">{estimate:.2f}<span style="font-size:20px;'
            f'color:#c8ccf8"> / 4.00</span></div>'
            f'<div style="color:#e1e4ff">Based on {artifact["best_k"]} nearest '
            f'student profiles</div></div>',
            unsafe_allow_html=True,
        )
        st.progress(max(0.0, min(1.0, estimate / 4)))


def render_data_explorer(data: pd.DataFrame) -> None:
    render_hero(
        "Explore the student dataset.",
        "Understand the distribution of grades, habits, and support factors "
        "before drawing conclusions.",
        "DATA EXPLORER",
    )
    metrics = st.columns(3)
    metrics[0].metric("Rows", f"{len(data):,}")
    metrics[1].metric("Columns", str(len(data.columns)))
    metrics[2].metric("Missing values", f"{int(data.isna().sum().sum()):,}")

    section_heading("Feature distribution", "Choose a field to inspect its spread.")
    feature = st.selectbox(
        "Field",
        options=["GPA", "StudyTimeWeekly", "Absences", "Age", "ParentalSupport"],
        format_func=lambda value: {
            "GPA": "GPA",
            "StudyTimeWeekly": "Study time (hours / week)",
            "Absences": "Absences",
            "Age": "Age",
            "ParentalSupport": "Parental support code",
        }[value],
    )
    fig = px.histogram(
        data,
        x=feature,
        nbins=30,
        color_discrete_sequence=[COLORS["teal"]],
        labels={feature: feature.replace("Weekly", " (hours / week)")},
    )
    chart_layout(fig, height=280)
    st.plotly_chart(fig, width="stretch")

    section_heading("Dataset preview", "A sample of the original source rows.")
    st.dataframe(data.head(20), width="stretch", hide_index=True)
    st.download_button(
        "Download source dataset",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="student_performance_data.csv",
        mime="text/csv",
    )


def render_model_insights(artifact: dict[str, Any]) -> None:
    render_hero(
        "Model performance, made transparent.",
        "Neighbor count is selected using cross-validation. Holdout metrics "
        "are computed on data excluded from model selection.",
        "MODEL INSIGHTS",
    )
    metrics_data = artifact["validation_metrics"]
    cols = st.columns(4)
    cols[0].metric("Selected neighbors", str(artifact["best_k"]))
    cols[1].metric("Holdout R²", f"{metrics_data['r2']:.3f}")
    cols[2].metric("Mean absolute error", f"{metrics_data['mae']:.3f} GPA")
    cols[3].metric("Root mean square error", f"{metrics_data['rmse']:.3f} GPA")

    section_heading(
        "Choosing the number of neighbors",
        "Mean 5-fold cross-validation R² for each candidate value of k.",
    )
    cv_scores = pd.DataFrame(artifact["cv_scores"])
    fig = px.line(
        cv_scores,
        x="neighbors",
        y="mean_r2",
        markers=True,
        error_y="std_r2",
        color_discrete_sequence=[COLORS["violet"]],
        labels={"neighbors": "Number of neighbors (k)", "mean_r2": "Mean CV R²"},
    )
    fig.add_vline(
        x=artifact["best_k"],
        line_dash="dash",
        line_color=COLORS["teal"],
        annotation_text=f"Selected k = {artifact['best_k']}",
    )
    chart_layout(fig, height=350)
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        '<div class="note-card">The model uses a standardization step inside '
        'the pipeline so distance-based KNN treats features on different '
        'scales consistently. R² and error scores describe performance on '
        'one held-out split; individual estimates can still be inaccurate.</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    apply_styles()
    data = load_dataset()
    artifact = load_model_artifact()
    if artifact["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Model feature columns do not match the application.")

    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-mark">✦</div><div>'
            '<div class="brand-name">scholar</div>'
            '<div class="brand-caption">STUDENT PERFORMANCE STUDIO</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )
        st.caption("YOUR WORKSPACE")
        page = st.radio(
            "Navigate",
            ["Overview", "GPA prediction", "Explore data", "Model insights"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption(f"{len(data):,} student records")
        st.caption("KNN regression · GPA / 4.00")

    if page == "Overview":
        render_overview(data, artifact)
    elif page == "GPA prediction":
        render_prediction(artifact)
    elif page == "Explore data":
        render_data_explorer(data)
    else:
        render_model_insights(artifact)

    st.markdown(
        '<div class="footer">SCHOLAR · A student performance exploration tool · '
        'Predictions are estimates, not guarantees.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
