import pickle
import re
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_DIR = Path("data")
BOOKS_CSV = DATA_DIR / "books.csv"
BOOKS_PKL = DATA_DIR / "books_processed.pkl"
SIMILARITY_PKL = DATA_DIR / "book_similarity.pkl"

DELIMITER_RE = re.compile(r"[;,/&]")


def split_names(value, limit=None):
    if pd.isna(value):
        return []
    names = [name.strip() for name in DELIMITER_RE.split(str(value)) if name.strip()]
    if limit is not None:
        names = names[:limit]
    return names


def clean_tokens(names):
    return [name.replace(" ", "").lower() for name in names]


def clean_text(text):
    if pd.isna(text):
        return []
    return [word.lower() for word in str(text).split()]


def main():
    if not BOOKS_CSV.exists():
        raise FileNotFoundError(
            "Please place books.csv (7k Books with Metadata) inside the data/ folder."
        )

    print("Loading dataset...")
    books = pd.read_csv(BOOKS_CSV)

    print("Removing rows with missing important values...")
    books.dropna(subset=["title", "description", "categories", "authors"], inplace=True)

    print("Extracting metadata...")
    books["authors_display"] = books["authors"].apply(split_names)
    books["categories_display"] = books["categories"].apply(split_names)
    books["authors_list"] = books["authors_display"].apply(clean_tokens)
    books["categories_list"] = books["categories_display"].apply(clean_tokens)
    books["description_list"] = books["description"].apply(clean_text)

    print("Building metadata soup...")
    books["tags_list"] = (
        books["description_list"]
        + books["categories_list"]
        + books["authors_list"]
    )

    books["tags"] = books["tags_list"].apply(lambda x: " ".join(x))
    books["genres_text"] = books["categories_display"].apply(lambda x: ", ".join(x))
    books["poster_url"] = books["thumbnail"].fillna("")

    processed_books = books[
        ["title", "tags", "genres_text", "poster_url"]
    ].copy()

    print("Vectorizing tags with TF-IDF...")
    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    vectors = tfidf.fit_transform(processed_books["tags"]).toarray()

    print("Reducing dimensions with PCA (5000 → 300)...")
    n_components = min(300, vectors.shape[0], vectors.shape[1])
    pca = PCA(n_components=n_components)
    vectors_reduced = pca.fit_transform(vectors)
    explained = pca.explained_variance_ratio_.sum() * 100
    print(f"  Variance retained: {explained:.1f}%")

    print("Calculating cosine similarity...")
    similarity = cosine_similarity(vectors_reduced)

    print("Saving processed files...")
    with open(BOOKS_PKL, "wb") as f:
        pickle.dump(processed_books, f)

    with open(SIMILARITY_PKL, "wb") as f:
        pickle.dump(similarity, f)

    print("Done.")
    print(f"Created: {BOOKS_PKL}")
    print(f"Created: {SIMILARITY_PKL}")


if __name__ == "__main__":
    main()
