# data_processing.py

import pandas as pd


def load_data(file_path="Combined_News_DJIA.csv"):
    """Load the news dataset."""

    return pd.read_csv(file_path)


def get_headline_columns(df):
    """Get all headline columns."""

    return [
        col
        for col in df.columns
        if col.startswith("Top")
    ]


def combine_headlines(df):
    """Combine all headlines into one string."""

    headline_cols = get_headline_columns(df)

    df["Combined_Headline"] = (
        df[headline_cols]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    return df


def clean_dataset(df):
    """Prepare final dataframe."""

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    df = combine_headlines(df)

    final_df = df[
        [
            "Date",
            "Label",
            "Combined_Headline"
        ]
    ].copy()

    final_df.dropna(
        subset=["Combined_Headline"],
        inplace=True
    )

    return final_df


def prepare_data(
        file_path="Combined_News_DJIA.csv"
):
    """Create cleaned dataset."""

    df = load_data(file_path)

    df = clean_dataset(df)

    return df


if __name__ == "__main__":

    df = prepare_data()

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nSample Data:")
    print(df.head())

    df.to_csv(
        "processed_news.csv",
        index=False
    )

    print(
        "\nprocessed_news.csv saved successfully."
    )