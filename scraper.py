from pathlib import Path
import pandas as pd
from google_play_scraper import Sort, reviews


def scrape_reviews(
    app_id: str = "com.whatsapp",
    lang: str = "en",
    country: str = "in",
    count: int = 5000,
    output_path: str = "reviews.csv",
) -> pd.DataFrame:
    """Fetch Google Play Store reviews and save them as a CSV file."""
    print(f"Fetching up to {count} reviews for '{app_id}' ({lang}/{country})...")

    result, _ = reviews(
        app_id,
        lang=lang,
        country=country,
        sort=Sort.NEWEST,
        count=count,
    )

    df = pd.DataFrame(result)

    if df.empty:
        print("Warning: No reviews were returned. Skipping CSV export.")
        return df

    target = Path(output_path)
    df.to_csv(target, index=False, encoding="utf-8")
    print(f"Saved {len(df)} reviews to '{target.resolve()}'.")
    return df


if __name__ == "__main__":
    df_reviews = scrape_reviews()
    if not df_reviews.empty:
        print(df_reviews.head())