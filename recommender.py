import pickle
from pathlib import Path
from typing import List, Dict

DATA_DIR = Path("data")
BOOKS_PKL = DATA_DIR / "books_processed.pkl"
SIMILARITY_PKL = DATA_DIR / "book_similarity.pkl"


def load_books():
    if not BOOKS_PKL.exists():
        raise FileNotFoundError(f"{BOOKS_PKL} not found")
    with open(BOOKS_PKL, "rb") as f:
        return pickle.load(f)


def load_similarity():
    if not SIMILARITY_PKL.exists():
        raise FileNotFoundError(f"{SIMILARITY_PKL} not found")
    with open(SIMILARITY_PKL, "rb") as f:
        return pickle.load(f)


def recommend_books(book_title: str, books, similarity, top_n: int = 5) -> List[Dict]:
    match = books[books["title"] == book_title]

    if match.empty:
        return []

    book_index = match.index[0]
    distances = list(enumerate(similarity[book_index]))
    distances = sorted(distances, key=lambda x: x[1], reverse=True)

    recommendations = []
    for idx, score in distances[1: top_n + 1]:
        row = books.iloc[idx]
        recommendations.append(
            {
                "title": row.get("title", ""),
                "genres_text": row.get("genres_text", ""),
                "poster_url": row.get("poster_url", ""),
                "score": float(score),
            }
        )

    return recommendations
