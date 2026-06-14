# statistical_analysis.py

import pandas as pd
import numpy as np

from scipy.stats import (
    ttest_1samp,
    ttest_ind,
    pearsonr,
    t,
    chisquare
)


def load_data(
        file_path="sentiment_data.csv"
):
    """Load sentiment dataset."""

    return pd.read_csv(file_path)


def one_sample_t_test(df):
    """Test if mean sentiment differs from zero."""

    scores = df["Sentiment_Score"]

    t_stat, p_value = ttest_1samp(
        scores,
        popmean=0
    )

    return {
        "t_statistic": t_stat,
        "p_value": p_value
    }


def independent_t_test(df):
    """Compare sentiment on up and down market days."""

    up_days = df[
        df["Label"] == 1
    ]["Sentiment_Score"]

    down_days = df[
        df["Label"] == 0
    ]["Sentiment_Score"]

    t_stat, p_value = ttest_ind(
        up_days,
        down_days,
        equal_var=False
    )

    return {
        "t_statistic": t_stat,
        "p_value": p_value
    }


def correlation_test(df):
    """Measure relation between sentiment and market movement."""

    corr, p_value = pearsonr(
        df["Sentiment_Score"],
        df["Label"]
    )

    return {
        "correlation": corr,
        "p_value": p_value
    }


def confidence_interval(
        data,
        confidence=0.95
):
    """Calculate confidence interval."""

    n = len(data)

    mean = np.mean(data)

    std_error = (
        np.std(data, ddof=1)
        / np.sqrt(n)
    )

    margin = (
        std_error *
        t.ppf(
            (1 + confidence) / 2,
            n - 1
        )
    )

    return {
        "mean": mean,
        "lower_bound": mean - margin,
        "upper_bound": mean + margin
    }


def sentiment_confidence_interval(df):
    """Confidence interval for sentiment score."""

    return confidence_interval(
        df["Sentiment_Score"]
    )


def chi_square_test(df):
    """Check sentiment distribution."""

    observed = (
        df["Sentiment_Label"]
        .value_counts()
    )

    expected = [
        len(df) / len(observed)
    ] * len(observed)

    chi2, p_value = chisquare(
        observed,
        expected
    )

    return {
        "chi_square": chi2,
        "p_value": p_value
    }


def generate_results(df):
    """Run all statistical tests."""

    return {

        "one_sample_t_test":
        one_sample_t_test(df),

        "independent_t_test":
        independent_t_test(df),

        "correlation":
        correlation_test(df),

        "confidence_interval":
        sentiment_confidence_interval(df),

        "chi_square":
        chi_square_test(df)

    }


def print_results(results):
    """Print statistical results."""

    print("\n===== ONE SAMPLE T TEST =====")
    print(
        results["one_sample_t_test"]
    )

    print("\n===== INDEPENDENT T TEST =====")
    print(
        results["independent_t_test"]
    )

    print("\n===== CORRELATION =====")
    print(
        results["correlation"]
    )

    print("\n===== CONFIDENCE INTERVAL =====")
    print(
        results["confidence_interval"]
    )

    print("\n===== CHI SQUARE =====")
    print(
        results["chi_square"]
    )


if __name__ == "__main__":

    df = load_data()

    results = generate_results(df)

    print_results(results)