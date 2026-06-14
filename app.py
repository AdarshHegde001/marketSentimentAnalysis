# app.py

import streamlit as st
import pandas as pd
import plotly.express as px

from statistical_analysis import (
    load_data,
    generate_results
)


st.set_page_config(
    page_title="Market Sentiment Analysis",
    layout="wide"
)

st.title(
    "📈 Market Sentiment and Stock Market Stability"
)

st.markdown(
    "Inferential Statistics Project using DJIA News Dataset"
)


@st.cache_data
def get_dataset():
    """Load sentiment dataset."""

    return load_data()


df = get_dataset()

results = generate_results(df)


# ==========================
# Dataset Overview
# ==========================

st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Rows",
        len(df)
    )

with col2:
    st.metric(
        "Positive Days",
        (df["Label"] == 1).sum()
    )

with col3:
    st.metric(
        "Negative Days",
        (df["Label"] == 0).sum()
    )

st.write(
    f"Date Range: {df['Date'].min()} to {df['Date'].max()}"
)


# ==========================
# Sentiment Distribution
# ==========================

st.header("Sentiment Distribution")

sentiment_counts = (
    df["Sentiment_Label"]
    .value_counts()
    .reset_index()
)

sentiment_counts.columns = [
    "Sentiment",
    "Count"
]

pie_chart = px.pie(
    sentiment_counts,
    names="Sentiment",
    values="Count",
    title="Sentiment Categories"
)

st.plotly_chart(
    pie_chart,
    use_container_width=True
)


# ==========================
# Sentiment Histogram
# ==========================

st.header("Sentiment Score Distribution")

histogram = px.histogram(
    df,
    x="Sentiment_Score",
    nbins=30,
    title="Distribution of Sentiment Scores"
)

st.plotly_chart(
    histogram,
    use_container_width=True
)


# ==========================
# Sentiment vs Market Direction
# ==========================

st.header(
    "Sentiment vs Market Direction"
)

box_plot = px.box(
    df,
    x="Label",
    y="Sentiment_Score",
    title="Sentiment Scores by Market Direction"
)

st.plotly_chart(
    box_plot,
    use_container_width=True
)


# ==========================
# Statistical Tests
# ==========================

st.header("Inferential Statistics")


# One Sample T-Test

st.subheader(
    "One Sample T-Test"
)

one_sample = results[
    "one_sample_t_test"
]

st.write(
    f"T Statistic: {one_sample['t_statistic']:.4f}"
)

st.write(
    f"P Value: {one_sample['p_value']:.6f}"
)

if one_sample["p_value"] < 0.05:
    st.success(
        "Reject H₀: Mean sentiment differs significantly from zero."
    )
else:
    st.info(
        "Fail to reject H₀."
    )


# Independent T-Test

st.subheader(
    "Independent T-Test"
)

independent = results[
    "independent_t_test"
]

st.write(
    f"T Statistic: {independent['t_statistic']:.4f}"
)

st.write(
    f"P Value: {independent['p_value']:.6f}"
)

if independent["p_value"] < 0.05:
    st.success(
        "Reject H₀: Up days and down days have significantly different sentiment."
    )
else:
    st.info(
        "Fail to reject H₀."
    )


# Correlation

st.subheader(
    "Pearson Correlation"
)

corr = results["correlation"]

st.write(
    f"Correlation: {corr['correlation']:.4f}"
)

st.write(
    f"P Value: {corr['p_value']:.6f}"
)

if corr["p_value"] < 0.05:
    st.success(
        "Significant relationship detected."
    )
else:
    st.info(
        "No significant relationship detected."
    )


# Confidence Interval

st.subheader(
    "95% Confidence Interval"
)

ci = results[
    "confidence_interval"
]

st.write(
    f"Mean Sentiment: {ci['mean']:.4f}"
)

st.write(
    f"Lower Bound: {ci['lower_bound']:.4f}"
)

st.write(
    f"Upper Bound: {ci['upper_bound']:.4f}"
)


# Chi Square

st.subheader(
    "Chi-Square Test"
)

chi = results["chi_square"]

st.write(
    f"Chi-Square Statistic: {chi['chi_square']:.4f}"
)

st.write(
    f"P Value: {chi['p_value']:.6f}"
)

if chi["p_value"] < 0.05:
    st.success(
        "Sentiment categories are not equally distributed."
    )
else:
    st.info(
        "Sentiment categories appear equally distributed."
    )


# ==========================
# Conclusion
# ==========================

st.header("Research Conclusion")

conclusions = []

if independent["p_value"] < 0.05:
    conclusions.append(
        "Market-up and market-down days show significantly different sentiment levels."
    )

if corr["p_value"] < 0.05:
    conclusions.append(
        "Market sentiment has a statistically significant relationship with market direction."
    )

if one_sample["p_value"] < 0.05:
    conclusions.append(
        "Overall sentiment is significantly different from neutral."
    )

if chi["p_value"] < 0.05:
    conclusions.append(
        "Sentiment categories are unevenly distributed."
    )

if not conclusions:
    conclusions.append(
        "No statistically significant evidence was found."
    )

for item in conclusions:
    st.write("•", item)


# ==========================
# Raw Data
# ==========================

st.header("Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)