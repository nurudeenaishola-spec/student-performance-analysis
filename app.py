"""Interactive Streamlit Dashboard for Student Performance Analysis & Math Score Prediction."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from src.analysis import (
    DEMOGRAPHIC_COLUMNS,
    SUBJECT_COLUMNS,
    categorize_performance,
    compute_subject_summary,
    load_dataset,
    train_math_score_model,
)

st.set_page_config(page_title="Student Performance Analytics", page_icon="📊", layout="wide")


@st.cache_data
def get_data():
    return load_dataset("StudentsPerformance.csv")


@st.cache_resource
def get_model(df):
    return train_math_score_model(df)


df = get_data()
model_bundle = get_model(df)

st.title("📊 Student Performance Analysis & ML Predictor")
st.caption("Exploratory analysis, demographic breakdowns, and predictive modeling on 1,000 student exam records.")

# Sidebar demographic filters
st.sidebar.header("Filter Cohort")
filtered = df.copy()
for col in DEMOGRAPHIC_COLUMNS:
    options = sorted(df[col].unique().tolist())
    selected = st.sidebar.multiselect(col.title(), options, default=options)
    if selected:
        filtered = filtered[filtered[col].isin(selected)]

filtered = categorize_performance(filtered)

# KPI Metrics
k1, k2, k3, k4 = st.columns(4)
k1.metric("Students Shown", len(filtered))
k2.metric("Mean Math Score", f"{filtered['math score'].mean():.1f}")
k3.metric("Mean Reading Score", f"{filtered['reading score'].mean():.1f}")
k4.metric("Excellent Tier (%)", f"{(filtered['Performance Category'] == 'Excellent').mean() * 100:.1f}%")

st.subheader("Subject Summary")
st.dataframe(compute_subject_summary(filtered), use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Average Scores by Test Prep")
    prep_df = filtered.groupby("test preparation course")[SUBJECT_COLUMNS].mean()
    st.bar_chart(prep_df)

with col2:
    st.subheader("Performance Tier Breakdown")
    st.bar_chart(filtered["Performance Category"].value_counts())

# Live ML Predictor
st.divider()
st.subheader("🤖 Predict Mathematics Score (Linear Regression Baseline)")
st.write(
    f"Model Performance — **Linear Regression R²:** `{model_bundle['metrics']['linear_regression']['r2']}` "
    f"(MAE `{model_bundle['metrics']['linear_regression']['mae']}` pts) | "
    f"**Random Forest R²:** `{model_bundle['metrics']['random_forest']['r2']}`"
)

p_col1, p_col2, p_col3 = st.columns(3)
with p_col1:
    gender = st.selectbox("Gender", sorted(df["gender"].unique()))
    race = st.selectbox("Race/Ethnicity", sorted(df["race/ethnicity"].unique()))
with p_col2:
    parent_ed = st.selectbox("Parental Education", sorted(df["parental level of education"].unique()))
    lunch = st.selectbox("Lunch Type", sorted(df["lunch"].unique()))
with p_col3:
    prep = st.selectbox("Test Prep Course", sorted(df["test preparation course"].unique()))
    reading = st.slider("Reading Score", 0, 100, 72)
    writing = st.slider("Writing Score", 0, 100, 74)

sample = pd.DataFrame([{
    "gender": gender,
    "race/ethnicity": race,
    "parental level of education": parent_ed,
    "lunch": lunch,
    "test preparation course": prep,
    "reading score": reading,
    "writing score": writing,
}])

pred = float(model_bundle["best_model"].predict(sample)[0])
st.success(f"Predicted Mathematics Score: **{min(100, max(0, pred)):.1f} / 100**")
