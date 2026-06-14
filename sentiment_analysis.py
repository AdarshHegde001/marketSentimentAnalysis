# sentiment_analysis.py

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Initialize VADER analyzer
analyzer = SentimentIntensityAnalyzer()


def load_processed_data(
        file_path="processed_news.csv"
):
    """Load processed news data."""

    return pd.read_csv(file_path)


def get_sentiment_score(text):
    """Calculate compound sentiment score."""

    score = analyzer.polarity_scores(
        str(text)
    )

    return score["compound"]


def classify_sentiment(score):
    """Convert score to sentiment label."""

    if score >= 0.05:
        return "Positive"

    if score <= -0.05:
        return "Negative"

    return "Neutral"


def generate_sentiment(df):
    """Generate sentiment metrics."""

    df["Sentiment_Score"] = (
        df["Combined_Headline"]
        .apply(get_sentiment_score)
    )

    df["Sentiment_Label"] = (
        df["Sentiment_Score"]
        .apply(classify_sentiment)
    )

    return df


def get_sentiment_summary(df):
    """Print sentiment statistics."""

    print("\nSentiment Distribution:")

    print(
        df["Sentiment_Label"]
        .value_counts()
    )

    print("\nAverage Score:")

    print(
        round(
            df["Sentiment_Score"].mean(),
            4
        )
    )


def prepare_sentiment_dataset(
        file_path="processed_news.csv"
):
    """Create final sentiment dataset."""

    df = load_processed_data(
        file_path
    )

    df = generate_sentiment(df)

    return df


if __name__ == "__main__":

    df = prepare_sentiment_dataset()

    get_sentiment_summary(df)

    print("\nSample Data:")

    print(
        df[
            [
                "Date",
                "Label",
                "Sentiment_Score",
                "Sentiment_Label"
            ]
        ].head()
    )

    df.to_csv(
        "sentiment_data.csv",
        index=False
    )

    print(
        "\nsentiment_data.csv saved successfully."
    )