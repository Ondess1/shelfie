from flask import Flask, jsonify, render_template, request

from recommender import load_books, load_similarity, recommend_books
from utils.ratings import get_aggregates, load_ratings, save_rating
from utils.svd_model import get_model, predict_for_user

app = Flask(__name__)

print("Loading book data…")
_books = load_books()
_similarity = load_similarity()
print(f"✓ {len(_books)} books loaded")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/books")
def api_books():
    search = request.args.get("search", "").strip()
    genre = request.args.get("genre", "").strip()
    limit = min(int(request.args.get("limit", 24)), 48)

    df = _books.copy()
    if search:
        df = df[df["title"].str.contains(search, case=False, na=False)]
    if genre and genre != "All":
        df = df[df["genres_text"].str.contains(genre, case=False, na=False)]
    df = df.dropna(subset=["title"]).head(limit)

    return jsonify([
        {
            "title": row["title"],
            "genres": row.get("genres_text", ""),
            "poster": row.get("poster_url", ""),
        }
        for _, row in df.iterrows()
    ])


@app.route("/api/genres")
def api_genres():
    genres = sorted({
        g.strip()
        for gs in _books["genres_text"].dropna()
        for g in gs.split(",")
        if g.strip()
    })
    return jsonify(["All"] + genres)


@app.route("/api/recommend")
def api_recommend():
    title = request.args.get("title", "").strip()
    if not title:
        return jsonify([])
    recs = recommend_books(title, books=_books, similarity=_similarity, top_n=12)
    return jsonify(recs)


@app.route("/api/rate", methods=["POST"])
def api_rate():
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id", "anonymous")
    title   = data.get("title", "")
    rating  = int(data.get("rating", 0))
    save_rating(user_id, title, rating)
    return jsonify({"ok": True})


@app.route("/api/ratings")
def api_ratings():
    """Aggregate counts per title — used by the UI to show 👍/👎 totals."""
    return jsonify(get_aggregates())


@app.route("/api/ratings/raw")
def api_ratings_raw():
    """Full flat list — used by SurpriseLib in Phase 2."""
    return jsonify(load_ratings())


@app.route("/api/recommend/me")
def api_recommend_me():
    user_id = request.args.get("user_id", "").strip()
    if not user_id:
        return jsonify({"ready": False, "reason": "no user_id"})

    all_ratings  = load_ratings()
    user_ratings = [r for r in all_ratings if r["user_id"] == user_id]

    if len(user_ratings) < 10:
        return jsonify({
            "ready": False,
            "reason": f"Need {10 - len(user_ratings)} more ratings",
        })

    model = get_model(all_ratings)
    if model is None:
        return jsonify({"ready": False, "reason": "Model not ready"})

    already_rated = {r["title"] for r in user_ratings}
    all_titles    = _books["title"].dropna().tolist()
    top           = predict_for_user(model, user_id, all_titles, already_rated, top_n=12)

    results = []
    for pred in top:
        title = pred["title"]
        row   = _books[_books["title"] == title]
        if row.empty:
            continue
        row = row.iloc[0]
        results.append({
            "title":     title,
            "genres":    row.get("genres_text", ""),
            "poster":    row.get("poster_url", ""),
            "svd_score": pred["svd_score"],
        })

    return jsonify({"ready": True, "recommendations": results})


@app.route("/api/ratings/me")
def api_ratings_me():
    """Ratings for a single session user."""
    user_id = request.args.get("user_id", "")
    all_ratings = load_ratings()
    mine = [r for r in all_ratings if r["user_id"] == user_id]
    return jsonify({
        "user_id": user_id,
        "count": len(mine),
        "svd_ready": len(mine) >= 10,
        "ratings": mine,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
