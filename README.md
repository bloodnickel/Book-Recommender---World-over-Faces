# World Over Faces Bookshelf

A compact book recommendation project about biographies, memoirs, and nonfiction life stories.

The idea is simple: countries and history are easier to understand through people. This project turns 1,654 cleaned biography-related books into an explorable recommendation shelf, using text features, genre signals, clustering, and book-to-book similarity.

## What It Does

- Searches for a starting book or keyword.
- Lets you choose a reference book from matching titles.
- Recommends similar books using a precomputed similarity matrix.
- Supports filters for rating, language, genres, and cluster behavior.
- Shows covers, authors, notes, metadata, source links, and similarity scores in a Streamlit interface.

## Project Snapshot

- Dataset: 1,654 ML-ready books
- App fields: title, author, rating, language, year, genres, note, links, cover URL, cluster
- Model shape: TF-IDF text features, genre indicators, TruncatedSVD, K-Means, cosine similarity
- Clusters: 4 interpretable reading neighborhoods
- Final product: Streamlit app called `World Over Faces Bookshelf`

## Repository Structure

```text
.
+-- notebooks_en/
|   +-- 01_Goodreads_Biographies_Memoirs_Web_Scraping.ipynb
|   +-- 02_Open_Library_Biography_API_Notebook.ipynb
|   +-- 03_Merged_Processing.ipynb
|   +-- source and checkpoint CSV files
+-- streamlit_app/
|   +-- app.py
|   +-- run_streamlit.py
|   +-- books_recommender_ready.csv
|   +-- combined_similarity_matrix.npy
|   +-- visual assets and local logs
+-- world-over-faces-bookshelf-project.pptx
```

## Pipeline

1. Collect book data from Goodreads scraping and Open Library API.
2. Merge sources and remove duplicate titles.
3. Clean descriptions, genres, languages, ratings, years, covers, and links.
4. Build text and genre features for machine learning.
5. Reduce text dimensions with `TruncatedSVD`.
6. Group books with `KMeans` into 4 clusters.
7. Build recommendations with cosine similarity over the combined feature space.
8. Export the final CSV and NPY files for a fast Streamlit app.

## Run the App

Install the main runtime dependencies:

```bash
pip install streamlit pandas numpy
```

Then run:

```bash
streamlit run streamlit_app/app.py
```

Or use the helper script:

```bash
python streamlit_app/run_streamlit.py
```

The app expects these prepared files to exist:

- `streamlit_app/books_recommender_ready.csv`
- `streamlit_app/combined_similarity_matrix.npy`

If they are missing, rerun the export section in `notebooks_en/03_Merged_Processing.ipynb` with `SAVE_STREAMLIT_FILES = True`.

## Notebooks

- `01_Goodreads_Biographies_Memoirs_Web_Scraping.ipynb` collects biography and memoir book data from Goodreads list pages.
- `02_Open_Library_Biography_API_Notebook.ipynb` enriches the collection with Open Library records.
- `03_Merged_Processing.ipynb` cleans, merges, models, clusters, evaluates, and exports the app-ready files.

For the full notebook workflow, install the extra analysis packages:

```bash
pip install requests beautifulsoup4 scikit-learn matplotlib ipython
```

## Presentation

The included PowerPoint, `world-over-faces-bookshelf-project.pptx`, summarizes the project story: why biographies were chosen, how the dataset was built, how the unsupervised model works, what the clusters mean, and how the Streamlit product turns the model into an interactive reading experience.

## Notes

The cluster names are interpretive labels, not fixed truth. They are meant to make the model easier to explore and explain. Good next improvements would be tuning similarity weights, enriching metadata, improving cluster labels, and shaping a polished final demo story.
