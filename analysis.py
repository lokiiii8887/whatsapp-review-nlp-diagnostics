from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import numpy as np
import pandas as pd
import re
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import torch
from transformers import pipeline

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def clean_text(text: str) -> str:
    """Remove non-ASCII characters/emojis, strip punctuation, and lowercase."""
    ascii_text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z\s]", "", ascii_text).lower()


def get_top_ngrams(corpus: pd.Series, n: int, stop_words: list[str], top_k: int = 10) -> pd.DataFrame:
    """Return top N-grams and frequencies for a text series."""
    vec = CountVectorizer(ngram_range=(n, n), stop_words=stop_words).fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.toarray().sum(axis=0)
    words_freq = sorted(
        [(word, int(sum_words[idx])) for word, idx in vec.vocabulary_.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    return pd.DataFrame(words_freq[:top_k], columns=[f"{n}-gram", "frequency"])


def run_diagnostics(csv_path: str = "reviews.csv", chart_path: str = "sentiment_analysis_graph.png") -> None:
    """Run version regression, support audit, NLP, transformer sentiment, clustering, and exports."""
    input_file = Path(csv_path)
    if not input_file.exists():
        raise FileNotFoundError(
            f"Could not find '{input_file.resolve()}'. Run 'python scraper.py' first to generate reviews.csv."
        )

    df = pd.read_csv(input_file)
    df["at"] = pd.to_datetime(df["at"], errors="coerce")
    if "repliedAt" in df.columns:
        df["repliedAt"] = pd.to_datetime(df["repliedAt"], errors="coerce")

    print(f"Loaded {len(df)} reviews from '{input_file.name}'.")

    # 1. Version-by-Version Regression (Cell 8)
    df_filtered = df.dropna(subset=["reviewCreatedVersion"]).copy()
    df_filtered["is_1_star"] = df_filtered["score"] == 1
    version_analysis = (
        df_filtered.groupby("reviewCreatedVersion")
        .agg(
            total_reviews=("score", "count"),
            average_score=("score", "mean"),
            one_star_reviews=("is_1_star", "sum"),
        )
        .reset_index()
        .sort_values(by="total_reviews", ascending=False)
    )
    print("\n--- Version-by-Version Regression Analysis (Top 15 Builds) ---")
    print(version_analysis.head(15).to_string(index=False))

    # 2. Rating Distribution & Daily Volume (Cells 9-10)
    print("\n--- Rating Proportions ---")
    print(df["score"].value_counts(normalize=True).to_string())

    daily_counts = df.dropna(subset=["at"]).set_index("at").resample("D")["score"].count()
    print("\n--- Daily Review Counts ---")
    print(daily_counts.to_string())

    # 3. Support Reply Audit (Cell 16)
    overall_replied_ratio = df["replyContent"].notna().mean()
    print(f"\nOverall Support Reply Rate: {overall_replied_ratio:.2%}")
    reply_rate_by_rating = (
        df.groupby("score")["replyContent"].apply(lambda x: x.notna().mean()).reset_index()
    )
    reply_rate_by_rating.columns = ["Star Rating", "Reply Rate"]
    print("\n--- Reply Rates by Star Rating ---")
    print(reply_rate_by_rating.to_string(index=False))

    # 4. N-Grams & LDA Topic Modeling on Low Ratings (Cells 12-13)
    nltk.download("stopwords", quiet=True)
    stop_words = list(stopwords.words("english"))
    negative_reviews = df[df["score"] <= 2]["content"].dropna().astype(str)
    cleaned_negative = negative_reviews.apply(clean_text)
    non_empty_negative = cleaned_negative[cleaned_negative.str.strip().str.len() > 0]

    if not non_empty_negative.empty:
        print("\n--- Top 10 Bigrams in Negative Reviews ---")
        print(get_top_ngrams(non_empty_negative, 2, stop_words, 10).to_string(index=False))

        print("\n--- Top 10 Trigrams in Negative Reviews ---")
        print(get_top_ngrams(non_empty_negative, 3, stop_words, 10).to_string(index=False))

        vectorizer = CountVectorizer(stop_words=stop_words, max_df=0.95, min_df=2)
        tf = vectorizer.fit_transform(non_empty_negative)
        if tf.shape[1] > 0:
            n_topics = min(5, tf.shape[1])
            lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=15)
            lda.fit(tf)
            feature_names = vectorizer.get_feature_names_out()
            print("\n--- Extracted Thematic Complaint Clusters (LDA Topics) ---")
            for topic_idx, topic in enumerate(lda.components_):
                top_indices = topic.argsort()[-10:][::-1]
                top_words = " | ".join(str(feature_names[i]) for i in top_indices)
                print(f"Theme #{topic_idx + 1}: {top_words}")

    # 5. VADER Baseline Check (Cells 14-15)
    nltk.download("vader_lexicon", quiet=True)
    sia = SentimentIntensityAnalyzer()
    df_sentiment = df.dropna(subset=["content"]).copy()
    df_sentiment["compound"] = df_sentiment["content"].astype(str).apply(lambda x: sia.polarity_scores(x)["compound"])
    print("\n--- Average VADER Compound Sentiment Score by Rating ---")
    print(df_sentiment.groupby("score")["compound"].mean().reset_index().to_string(index=False))

    # 6. CardiffNLP XLM-RoBERTa 3-Class Transformer Sentiment (Cell 17)
    device = 0 if torch.cuda.is_available() else -1
    sentiment_pipeline = pipeline(  # type: ignore[call-overload]
        "sentiment-analysis",  # type: ignore[arg-type]
        model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
        device=device,
    )
    df_transformer = df.dropna(subset=["content"]).copy()
    df_transformer["cleaned_content"] = df_transformer["content"].astype(str).str.slice(0, 500)
    texts = df_transformer["cleaned_content"].tolist()

    batch_size = 64
    results = []
    for i in range(0, len(texts), batch_size):
        results.extend(sentiment_pipeline(texts[i : i + batch_size]))

    label_map = {"negative": "NEGATIVE", "neutral": "NEUTRAL", "positive": "POSITIVE"}
    df_transformer["sentiment_label"] = [label_map[res["label"].lower()] for res in results]
    df_transformer["sentiment_score"] = [res["score"] for res in results]

    print("\n--- Overall Transformer Sentiment Distribution ---")
    print(df_transformer["sentiment_label"].value_counts(normalize=True).to_string())

    print("\n--- Sentiment Label vs. User Rating Cross-Tabulation ---")
    print(pd.crosstab(df_transformer["score"], df_transformer["sentiment_label"]).to_string())

    # 7. Robust Mismatches & K-Means Clustering (Cells 18 & 20)
    df_robust = df_transformer[df_transformer["content"].astype(str).str.strip().str.len() >= 15].copy()
    sarcastic_robust = df_robust[
        (df_robust["score"] == 5)
        & (df_robust["sentiment_label"] == "NEGATIVE")
        & (df_robust["sentiment_score"] >= 0.70)
    ].copy()
    accidental_robust = df_robust[
        (df_robust["score"] == 1)
        & (df_robust["sentiment_label"] == "POSITIVE")
        & (df_robust["sentiment_score"] >= 0.70)
    ].copy()

    print(f"\nRobust 5-Star Sarcastic Mismatches (len >= 15): {len(sarcastic_robust)}")
    print(f"Robust 1-Star Accidental Mismatches (len >= 15): {len(accidental_robust)}")

    if len(sarcastic_robust) > 5:
        vectorizer_cl = TfidfVectorizer(stop_words="english", max_df=0.95, min_df=1)
        X = vectorizer_cl.fit_transform(sarcastic_robust["content"].astype(str))
        num_clusters = min(3, len(sarcastic_robust))
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        sarcastic_robust["issue_cluster"] = kmeans.fit_transform(X).argmin(axis=1)

        feature_names = np.array(vectorizer_cl.get_feature_names_out())
        automated_groups = []
        for cluster_id in range(num_clusters):
            cluster_data = sarcastic_robust[sarcastic_robust["issue_cluster"] == cluster_id]
            cluster_indices = np.where(sarcastic_robust["issue_cluster"] == cluster_id)[0]
            if len(cluster_indices) > 0:
                mean_tfidf = np.mean(
                    [X.getrow(int(i)).toarray().ravel() for i in cluster_indices], axis=0
                )
                top_words = feature_names[mean_tfidf.argsort()[-4:][::-1]]
            else:
                top_words = np.array([])

            total_thumbs = int(cluster_data["thumbsUpCount"].sum()) if "thumbsUpCount" in cluster_data else 0
            versions_series = cluster_data["reviewCreatedVersion"].dropna()
            dominant_version = versions_series.mode().iloc[0] if not versions_series.empty else "Unknown"
            top_keywords_str = ", ".join(top_words) if len(top_words) > 0 else "N/A"
            title_pair = f"{top_words[0].upper()} & {top_words[1].upper()}" if len(top_words) >= 2 else top_keywords_str

            automated_groups.append(
                {
                    "Cluster": f"Cluster {cluster_id + 1} ({title_pair})",
                    "Viral Score (Thumbs-Up)": total_thumbs,
                    "Top Keywords": top_keywords_str,
                    "Dominant Build": dominant_version,
                }
            )

        auto_summary_df = pd.DataFrame(automated_groups)

        # Save CSV exports in the project root
        sarcastic_cols = [
            "reviewId",
            "userName",
            "content",
            "score",
            "thumbsUpCount",
            "reviewCreatedVersion",
            "at",
            "sentiment_label",
            "sentiment_score",
            "issue_cluster",
        ]
        available_sarcastic_cols = [c for c in sarcastic_cols if c in sarcastic_robust.columns]
        sarcastic_robust[available_sarcastic_cols].to_csv("sarcastic_reviews.csv", index=False)

        accidental_cols = [
            "reviewId",
            "userName",
            "content",
            "score",
            "thumbsUpCount",
            "reviewCreatedVersion",
            "at",
            "sentiment_label",
            "sentiment_score",
        ]
        available_accidental_cols = [c for c in accidental_cols if c in accidental_robust.columns]
        accidental_robust[available_accidental_cols].to_csv("accidental_1_star_reviews.csv", index=False)

        # 8. Save Chart to Root Folder (Cell 21 & 23 adapted locally)
        plt.figure(figsize=(11, 5.5))
        sns.set_theme(style="whitegrid")
        ax = sns.barplot(
            x="Viral Score (Thumbs-Up)",
            y="Cluster",
            data=auto_summary_df,
            palette="flare",
            hue="Cluster",
            legend=False,
        )
        plt.title(
            "Sarcastic 5-Star Reviews: Automated Viral Impact & Complaint Themes\n"
            "(All Themes and Labels Automatically Derived From Corpus)",
            fontsize=14,
            pad=15,
            fontweight="bold",
        )
        plt.xlabel("Total Thumbs-Up (Viral Validation Score)", fontsize=12, fontweight="bold")
        plt.ylabel("")

        for i, p in enumerate(ax.patches):
            width = getattr(p, "width", 0)
            top_words = auto_summary_df.loc[i, "Top Keywords"]
            build = auto_summary_df.loc[i, "Dominant Build"]
            ax.text(
                width + 1,
                i,
                f"Keywords: {top_words}  |  Build: {build}",
                ha="left",
                va="center",
                fontsize=10,
                fontweight="medium",
                bbox=dict(boxstyle="round,pad=0.3", fc="#f9f9f9", ec="gray", lw=0.5, alpha=0.8),
            )

        max_val = auto_summary_df["Viral Score (Thumbs-Up)"].max()
        plt.xlim(0, max_val + 35)
        plt.tight_layout()
        out_chart = Path(chart_path)
        plt.savefig(out_chart, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"\nSaved chart to '{out_chart.resolve()}'.")


if __name__ == "__main__":
    run_diagnostics()