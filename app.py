
import sys
import json
import time
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import download_dataset, load_data, load_split
from src.config import MODEL_DIR, REPORT_DIR, ACTIVITY_NAMES
from src.pipeline import build_models, fit_model
from src.train import train_all


st.set_page_config(
    page_title="FitSense | Activity AI",
    page_icon="⌁",
    layout="wide"
)


st.markdown("""
<style>
@import url('https://googleapis.com');

.stApp {
  background: linear-gradient(135deg, #08111f, #101d32 60%, #111827);
  color: #ffffff;
  font-family: 'DM Sans', sans-serif;
}

/* 1. White text ONLY on dark dashboard & sidebar surfaces */
section[data-testid="stSidebar"] {
  background: #0b1424;
  border-right: 1px solid #293c58;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] div[role="radiogroup"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  color: #ffffff !important;
}

h1, h2, h3,
.stMarkdown p,
.stMarkdown li,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
  color: #ffffff !important;
}

/* 2. Dark charcoal/black text inside white/light containers */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section p,
[data-testid="stFileUploader"] button,
[data-baseweb="select"] div,
[data-baseweb="select"] span,
[data-baseweb="popover"] li,
[data-baseweb="input"] input {
  color: #111827 !important;
}

/* Keep the uploaded filename badge text dark and readable */
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileData"] small {
  color: #111827 !important;
}

/* Hero & custom cards */
.hero {
  padding: 30px;
  border: 1px solid #30445f;
  border-radius: 22px;
  background: linear-gradient(120deg, #14243c, #20354c);
  margin-bottom: 22px;
}

.eyebrow {
  color: #70e4d2;
  font-weight: 700;
  letter-spacing: 2px;
  font-size: 12px;
}

.hero p {
  color: #ffffff !important;
  font-size: 17px;
  max-width: 850px;
}

.tile {
  padding: 20px;
  border-radius: 16px;
  background: #14243a;
  border: 1px solid #2b405d;
  min-height: 110px;
}

.tile strong {
  display: block;
  color: #70e4d2;
  font-size: 28px;
}

.tile span {
  color: #ffffff !important;
}

/* Metrics & Buttons */
div[data-testid="stMetric"] {
  background: #14243a;
  padding: 13px;
  border: 1px solid #2b405d;
  border-radius: 14px;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] div {
  color: #ffffff !important;
}

.stButton > button {
  background: #176d68;
  color: #ffffff !important;
  border: 1px solid #57d9c5;
  border-radius: 10px;
  font-weight: 700;
}

section[data-testid="stSidebar"] [data-testid="stAlert"] p,
section[data-testid="stSidebar"] [data-testid="stAlert"] div {
  color: #111827 !important;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## ⌁ FitSense")
    st.caption("Human Activity Intelligence")

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "PCA Explorer",
            "Model Training",
            "Evaluation & Errors",
            "Try a Prediction",
            "Privacy & Ethics"
        ]
    )

    st.divider()

    if st.button(
        "⬇ Prepare / download dataset",
        width="stretch"
    ):
        try:
            with st.spinner("Downloading UCI HAR..."):
                download_dataset()

            st.success("Dataset ready")

        except Exception as e:
            st.error(f"Dataset preparation failed: {e}")

    st.caption("UCI HAR · 561 features · subject-wise split")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def ready():
    return (ROOT / "data/raw/features.txt").exists()


def getdata():
    if not ready():
        st.warning(
            "Prepare the dataset using the sidebar button."
        )
        return None

    try:
        return load_data()

    except Exception as e:
        st.error(f"Unable to load dataset: {e}")
        return None


def chart(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">WEARABLE AI · COURSE PROJECT</div>
        <h1>Understand movement.<br>Respect the person.</h1>
        <p>
            An end-to-end activity recognition workbench.
            Explore dimensionality reduction, compare classical
            and neural classifiers, and inspect model errors
            with privacy at the centre.
        </p>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)

    for c, n, label in zip(
        cols,
        ["561", "6", "3", "128"],
        [
            "Engineered features",
            "Original labels",
            "Classifiers",
            "Readings/window"
        ]
    ):
        c.markdown(
            f"""
            <div class="tile">
                <span>{label}</span>
                <strong>{n}</strong>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Project workflow")

    cols = st.columns(4)

    for c, heading, description in zip(
        cols,
        [
            "01 · Prepare",
            "02 · Compress",
            "03 · Compare",
            "04 · Audit"
        ],
        [
            "Official subject split",
            "PCA + variance trade-off",
            "Linear/RBF SVM + MLP",
            "Confusion + privacy"
        ]
    ):
        c.markdown(
            f"""
            <div class="tile">
                <strong style="font-size:18px">{heading}</strong>
                <span>{description}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(
        "UCI contains six labels: walking, upstairs, downstairs, "
        "sitting, standing and laying. Both stair directions "
        "are retained for evaluation."
    )

    if ready():
        st.success("Dataset ready locally.")
    else:
        st.warning(
            "Use the sidebar to download the official UCI HAR dataset."
        )


# --------------------------------------------------
# PCA EXPLORER
# --------------------------------------------------

elif page == "PCA Explorer":

    st.header("PCA Explorer")

    st.write(
        "Compare predictive accuracy with dimensionality "
        "and retained variance."
    )

    d = getdata()

    if d is not None:

        Xtr, Xte, ytr, yte, *_ = d

        available_components = [
            5, 10, 15, 20, 30, 40, 50, 75,
            100, 125, 150, 200, 300, 400, 561
        ]

        opts = st.multiselect(
            "PCA component counts",
            available_components,
            default=[10, 20, 30, 50, 75, 100, 150]
        )

        if st.button(
            "Run PCA experiment",
            type="primary"
        ):

            if not opts:
                st.warning("Select at least one component count.")

            elif max(opts) > min(Xtr.shape):
                st.error(
                    "Selected component count exceeds the "
                    "available training dimensions."
                )

            else:
                try:
                    with st.spinner(
                        "Fitting train-only scaler/PCA and evaluating..."
                    ):

                        scaler = StandardScaler().fit(Xtr)

                        A = scaler.transform(Xtr)
                        B = scaler.transform(Xte)

                        full_pca = PCA().fit(A)

                        rows = []

                        for n in sorted(set(opts)):

                            pca = PCA(
                                n_components=n,
                                random_state=42
                            )

                            train_pca = pca.fit_transform(A)
                            test_pca = pca.transform(B)

                            clf = LinearSVC(
                                C=0.5,
                                dual="auto",
                                random_state=42,
                                max_iter=10000
                            )

                            clf.fit(train_pca, ytr)

                            predictions = clf.predict(test_pca)

                            rows.append({
                                "components": n,
                                "accuracy": accuracy_score(
                                    yte,
                                    predictions
                                ),
                                "explained_variance":
                                    pca.explained_variance_ratio_.sum()
                            })

                        st.session_state.pca = pd.DataFrame(rows)

                        st.session_state.variance = np.cumsum(
                            full_pca.explained_variance_ratio_
                        )

                except Exception as e:
                    st.error(f"PCA experiment failed: {e}")

        if "pca" in st.session_state:

            r = st.session_state.pca

            st.markdown("### Accuracy vs Number of Components")

            fig, ax = plt.subplots(figsize=(9, 4))

            ax.plot(
                r["components"],
                r["accuracy"],
                marker="o"
            )

            ax.set(
                xlabel="PCA components",
                ylabel="Exploratory test accuracy",
                title="Accuracy vs Compactness"
            )

            ax.grid(alpha=0.3)

            chart(fig)

            st.markdown("### Cumulative Explained Variance")

            fig, ax = plt.subplots(figsize=(9, 4))

            ax.plot(
                np.arange(
                    1,
                    len(st.session_state.variance) + 1
                ),
                st.session_state.variance
            )

            ax.set(
                xlabel="Components",
                ylabel="Cumulative explained variance",
                title="Explained Variance"
            )

            ax.grid(alpha=0.3)

            chart(fig)

            st.markdown("### PCA Results")

            st.dataframe(
                r.style.format({
                    "accuracy": "{:.2%}",
                    "explained_variance": "{:.2%}"
                }),
                width="stretch"
            )

            st.caption(
                "The scaler and PCA are fitted using training subjects only. "
                "The component-count comparison uses the official test set "
                "for exploratory analysis. Do not use these test results "
                "to select the final component count."
            )


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

elif page == "Model Training":

    st.header("Model Training")

    st.write(
        "Train all three models on official UCI training subjects."
    )

    if st.button(
        "Train all classifiers",
        type="primary"
    ):

        try:
            with st.spinner(
                "Training and measuring inference latency..."
            ):
                result = train_all()

            st.success(
                "Training complete. Models saved in artifacts/models."
            )

            st.dataframe(
                pd.DataFrame(result).T,
                width="stretch"
            )

        except Exception as e:
            st.error(f"Training failed: {e}")

    metrics_file = REPORT_DIR / "model_metrics.json"

    if metrics_file.exists():

        df = pd.DataFrame(
            json.loads(metrics_file.read_text())
        ).T

        st.markdown("### Latest model comparison")

        st.dataframe(
            df.style.format({
                "accuracy": "{:.2%}",
                "macro_f1": "{:.2%}",
                "inference_ms_per_window": "{:.4f}"
            }),
            width="stretch"
        )

        if "accuracy" in df.columns:

            st.markdown("### Model Accuracy Comparison")

            fig, ax = plt.subplots(figsize=(8, 4))

            df["accuracy"].plot(
                kind="bar",
                ax=ax
            )

            ax.set_ylim(0, 1)
            ax.set_ylabel("Accuracy")
            ax.set_xlabel("Model")
            ax.set_title("Classifier Accuracy")

            plt.xticks(rotation=20)

            chart(fig)

    else:
        st.info(
            "Train models to populate comparison metrics."
        )


# --------------------------------------------------
# EVALUATION AND ERROR ANALYSIS
# --------------------------------------------------

elif page == "Evaluation & Errors":

    st.header("Evaluation & Error Analysis")

    d = getdata()

    if d is not None:

        Xtr, Xte, ytr, yte, *_ = d

        names = list(build_models())

        name = st.selectbox(
            "Select classifier",
            names,
            index=0
        )

        if st.button(
            "Evaluate on held-out subjects",
            type="primary"
        ):

            try:
                with st.spinner("Evaluating..."):

                    model = fit_model(
                        build_models()[name],
                        Xtr,
                        ytr
                    )

                    predictions = model.predict(Xte)

                    st.session_state.audit = (
                        yte.to_numpy(),
                        predictions,
                        sorted(yte.unique())
                    )

                    st.session_state.audit_model = name

            except Exception as e:
                st.error(f"Evaluation failed: {e}")

        if "audit" in st.session_state:

            actual, predictions, labels = st.session_state.audit

            st.caption(
                f"Currently displayed evaluation: "
                f"{st.session_state.get('audit_model', 'Selected model')}"
            )

            cm = confusion_matrix(
                actual,
                predictions,
                labels=labels
            )

            fig, ax = plt.subplots(figsize=(9, 7))

            ConfusionMatrixDisplay(
                cm,
                display_labels=labels
            ).plot(
                ax=ax,
                xticks_rotation=35,
                cmap="Blues",
                colorbar=False
            )

            chart(fig)

            st.metric(
                "Overall accuracy",
                f"{accuracy_score(actual, predictions):.2%}"
            )

            st.metric(
                "Sitting → Standing",
                int(
                    (
                        (actual == "SITTING") &
                        (predictions == "STANDING")
                    ).sum()
                )
            )

            st.metric(
                "Standing → Sitting",
                int(
                    (
                        (actual == "STANDING") &
                        (predictions == "SITTING")
                    ).sum()
                )
            )

            st.markdown(
                "### Why sitting and standing are confused"
            )

            st.write(
                "Both are low-motion postures. Short windows may "
                "contain little dynamic information; body orientation "
                "and phone placement also vary across participants."
            )

            st.markdown("### Improvements to test")

            st.markdown("""
            - Add temporal context across adjacent windows and transition examples.
            - Collect more diverse subjects and device placements.
            - Evaluate orientation/gravity features and class-specific calibration using training validation only.
            - Report class-wise precision and recall.
            - Allow an uncertain prediction rather than forcing a label.
            """)


# --------------------------------------------------
# TRY A PREDICTION
# --------------------------------------------------

elif page == "Try a Prediction":

    st.header("Try a Prediction")

    st.write(
        "Upload one CSV row containing 561 engineered features. "
        "This is not a raw 128×9 sensor window."
    )

    model_files = {
        "Linear SVM": "linear_svm.joblib",
        "RBF SVM": "rbf_svm.joblib",
        "Neural Network": "neural_network_mlp.joblib"
    }

    choice = st.selectbox(
        "Model",
        list(model_files),
        index=0
    )

    upload = st.file_uploader(
        "One-row CSV, 561 numeric columns",
        type=["csv"]
    )

    if upload is not None:

        try:
            raw = pd.read_csv(
                upload,
                header=None
            )

            # Remove a text header if one was included.
            if raw.shape == (2, 561):

                first_row = pd.to_numeric(
                    raw.iloc[0],
                    errors="coerce"
                )

                if first_row.isna().any():
                    raw = raw.iloc[1:].reset_index(drop=True)

            row = raw.apply(
                pd.to_numeric,
                errors="coerce"
            )

            if row.shape != (1, 561):

                st.error(
                    f"Expected one row with 561 features, got {row.shape}."
                )

            elif row.isna().any().any():

                st.error(
                    "CSV contains missing or non-numeric feature values."
                )

            elif st.button(
                "Predict activity",
                type="primary"
            ):

                model_path = MODEL_DIR / model_files[choice]

                if not model_path.exists():

                    st.warning(
                        "Train models first. The selected model file is missing."
                    )

                else:

                    X, _, _ = load_split("train")

                    row.columns = X.columns

                    model = joblib.load(model_path)

                    start_time = time.perf_counter()

                    prediction = model.predict(row)[0]

                    elapsed_ms = (
                        time.perf_counter() - start_time
                    ) * 1000

                    activity = ACTIVITY_NAMES.get(
                        prediction,
                        prediction
                    )

                    st.success(
                        "Predicted activity: " + str(activity)
                    )

                    st.metric(
                        "Inference time",
                        f"{elapsed_ms:.3f} ms"
                    )

                    st.caption(
                        "An estimate only; not a medical, employment "
                        "or insurance assessment."
                    )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.caption(
        "To create a valid CSV, export one row from the UCI HAR "
        "X_test.txt file with 561 comma-separated numeric values."
    )



# --------------------------------------------------
# PRIVACY AND ETHICS
# --------------------------------------------------

elif page == "Privacy & Ethics":

    st.header("Privacy & Ethics")

    st.write(
        "FitSense follows privacy-conscious design principles "
        "for responsible Human Activity Recognition."
    )

    st.subheader("Core Privacy Principles")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Consent")
        st.write(
            "A real-world application should clearly explain sensor-data "
            "collection, obtain appropriate permission and allow users "
            "to withdraw consent where applicable."
        )

        st.markdown("### Data Minimisation")
        st.write(
            "Collect only information necessary for activity recognition. "
            "Prefer on-device processing and activity summaries instead "
            "of retaining unnecessary raw sensor records."
        )

    with col2:
        st.markdown("### Purpose Limitation")
        st.write(
            "Use activity information only for clearly communicated "
            "purposes. Do not use individual activity records for employer "
            "surveillance, insurance profiling or discriminatory decisions."
        )

        st.markdown("### Transparency")
        st.write(
            "Explain what data is processed, how activity predictions "
            "are generated, their limitations and how information is handled."
        )

    st.divider()

    st.subheader("Risks and Safeguards")

    st.markdown("""
    - **Inference Risk:** Continuous movement patterns may reveal daily
      routines, sleep-related behaviour and periods of inactivity.

    - **Function Creep:** Employers or insurers could seek activity data
      for productivity monitoring, eligibility assessments or premium
      decisions. Restrict access technically and through appropriate
      policies and agreements.

    - **Prediction Risk:** Activity classifications can be incorrect,
      especially for similar activities such as sitting and standing.
      Predictions should not be treated as medical conclusions.

    - **GDPR Principles:** Apply relevant principles such as lawfulness,
      fairness, transparency, purpose limitation, data minimisation,
      storage limitation, security and accountability. Respect applicable
      data-subject rights.

    - **Security:** A real-world deployment should use appropriate
      encryption, least-privilege access controls, access logging,
      secure transmission and defined deletion schedules.
    """)

    st.divider()

    st.subheader("Current Prototype Limitations")

    st.info(
        "FitSense uses prepared UCI HAR observations containing "
        "561 engineered features. It does not directly collect live "
        "sensor data from a user's smartphone or fitness band."
    )

    st.caption(
        "The security measures and safeguards described above are "
        "recommendations for a future real-world deployment, not claims "
        "that all these controls are currently implemented."
    )

    st.divider()

    st.subheader("Full Privacy Notice")

    privacy_path = ROOT / "docs" / "PRIVACY_NOTICE.md"

    if privacy_path.exists():
        with st.expander("Read Complete Privacy Notice"):
            privacy_text = privacy_path.read_text(encoding="utf-8")
            st.markdown(privacy_text)
    else:
        st.warning(
            "PRIVACY_NOTICE.md not found inside the docs folder."
        )
