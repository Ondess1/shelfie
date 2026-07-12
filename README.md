# Shelfie

Shelfie is a hybrid book recommendation system: a content-based engine that
suggests similar books based on metadata (description, categories, authors),
plus a personalized "For You" engine that learns from your own ratings via
collaborative filtering (matrix factorization / SVD).

Built on the [7k Books with Metadata](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata)
dataset. Same recommender core as [Movie Matcher](../movie-matcher-app), swapped
to a different domain — see [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) for the
full architecture writeup.

## Getting Started

Set up a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install "numpy<2"       # scikit-surprise's wheel isn't NumPy 2.x compatible
```

Get the dataset — either download `books.csv` from Kaggle manually and place it
at `data/books.csv`, or fetch it with `kagglehub`:

```bash
pip install kagglehub
python -c "import kagglehub, shutil; p = kagglehub.dataset_download('dylanjcastillo/7k-books-with-metadata'); shutil.copy(f'{p}/books.csv', 'data/books.csv')"
```

Run the offline preprocessing step (builds the TF-IDF/PCA/cosine similarity
matrix):

```bash
python preprocessing.py
```

Start the app:

```bash
python server.py
```

The app will be available at `http://localhost:5000`.

## Notes

- Content-based recommendations work instantly, with no ratings needed.
- Rate 10+ books (👍/👎 on any card) to unlock the personalized "For You"
  section, powered by an SVD collaborative-filtering model trained on
  everyone's ratings.
- Book cover images come straight from the dataset's `thumbnail` column — no
  external API integration needed.
- `data/ratings.json` is generated at runtime and is gitignored.

## License

This project is intended for educational and demonstration purposes.
