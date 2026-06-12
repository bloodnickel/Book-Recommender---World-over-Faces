from html import escape
from pathlib import Path
import re

import numpy as np
import pandas as pd
import streamlit as st


# ==========================================
# Application paths and configuration
# This block defines where the app should look for prepared data files.
# ==========================================

APP_DIR = Path(__file__).resolve().parent
BOOKS_FILE = APP_DIR / "books_recommender_ready.csv"
SIMILARITY_FILE = APP_DIR / "combined_similarity_matrix.npy"


# ==========================================
# Manual layout tuning
# Change these values when you want to move or resize the main UI blocks.
# X moves a block left/right. Y moves a block up/down.
# Positive X -> right, negative X -> left.
# Positive Y -> down, negative Y -> up.
# ==========================================

SIDEBAR_BRAND_X = "0px"
SIDEBAR_BRAND_Y = "0px"
SIDEBAR_BRAND_WIDTH = "100%"
SIDEBAR_BRAND_MIN_HEIGHT = "210px"
SIDEBAR_BRAND_TITLE_SIZE = "30px"
SIDEBAR_BRAND_SUBTITLE_SIZE = "25px"

SIDEBAR_CONTROL_X = "0px"
SIDEBAR_CONTROL_Y = "0px"
SIDEBAR_CONTROL_WIDTH = "100%"
SIDEBAR_CONTROL_MIN_HEIGHT = "auto"

REFERENCE_BOOK_X = "0px"
REFERENCE_BOOK_Y = "0px"
REFERENCE_BOOK_WIDTH = "100%"
REFERENCE_BOOK_MIN_HEIGHT = "115px"
REFERENCE_BOOK_LABEL_SIZE = "22px"
REFERENCE_BOOK_WIDGET_KEY = "reference_book_widget_index"

MAIN_TITLE_X = "0px"
MAIN_TITLE_Y = "0px"
MAIN_TITLE_WIDTH = "100%"
MAIN_TITLE_FONT_SIZE = "46px"
MAIN_TITLE_SUBTITLE_SIZE = "36px"


st.set_page_config(
    page_title="World Over Faces Bookshelf",
    layout="wide",
)


# ==========================================
# Data loading helpers
# These functions load prepared files and cache them for faster Streamlit reruns.
# ==========================================

@st.cache_data
def load_books():
    """Load the prepared books dataset used by the recommendation engine."""
    if not BOOKS_FILE.exists():
        return None
    return pd.read_csv(BOOKS_FILE)


@st.cache_data
def load_similarity_matrix():
    """Load the precomputed similarity matrix for book-to-book recommendations."""
    if not SIMILARITY_FILE.exists():
        return None
    return np.load(SIMILARITY_FILE)


# ==========================================
# Text cleaning and formatting helpers
# These helpers make raw dataset values safe and readable in the UI.
# ==========================================

def safe_text(value):
    """Convert missing values to empty strings and all other values to text."""
    if pd.isna(value):
        return ""
    return str(value)


def short_text(value, limit=360):
    """Shorten long text fields so cards and panels stay visually compact."""
    text_value = safe_text(value)
    if len(text_value) > limit:
        return text_value[:limit].rstrip() + "..."
    return text_value


def format_publication_year(value):
    """Format publication year values as clean integer strings when available."""
    year = pd.to_numeric(value, errors="coerce")
    if pd.isna(year):
        return ""
    return str(int(round(year)))


def safe_option_index(value, option_count, default=0):
    """Convert Streamlit widget state into a valid zero-based option index."""
    if option_count <= 0:
        return 0

    try:
        index = int(float(value))
    except (TypeError, ValueError):
        index = default

    return max(0, min(index, option_count - 1))


# ==========================================
# Filtering and recommendation logic
# These functions prepare user filters and generate final book recommendations.
# ==========================================

def normalize_genre_filter(genre_filter):
    """Normalize selected genres into lowercase values for consistent matching."""
    if not genre_filter:
        return []

    if isinstance(genre_filter, str):
        raw_genres = genre_filter.split(",")
    else:
        raw_genres = genre_filter

    return [
        safe_text(genre).strip().casefold()
        for genre in raw_genres
        if safe_text(genre).strip()
    ]


def get_genre_options(books_df, top_n=150):
    """Extract the most frequent genres from the dataset for the sidebar selector."""
    genre_counts = {}
    genre_labels = {}

    for raw_value in books_df["genres"].dropna().astype(str):
        for genre in raw_value.split(","):
            label = genre.strip()
            if not label:
                continue

            key = label.casefold()
            genre_counts[key] = genre_counts.get(key, 0) + 1
            genre_labels.setdefault(key, label)

    sorted_keys = sorted(
        genre_counts,
        key=lambda key: (-genre_counts[key], genre_labels[key].casefold()),
    )
    return [genre_labels[key] for key in sorted_keys[:top_n]]


def passes_filters(row, min_stars=None, language=None, genre_filter=None):
    """Check whether a candidate book passes rating, language, and genre filters."""
    if min_stars is not None:
        stars = pd.to_numeric(row.get("Stars"), errors="coerce")
        if pd.isna(stars) or stars < min_stars:
            return False

    if language and language != "Any":
        row_language = safe_text(row.get("language")).casefold()
        language_query = language.casefold()
        if language_query == "english":
            if "english" not in row_language and "eng" not in row_language:
                return False
        elif language_query not in row_language:
            return False

    requested_genres = normalize_genre_filter(genre_filter)
    if requested_genres:
        row_genres = safe_text(row.get("genres")).casefold()
        if requested_genres and not any(genre in row_genres for genre in requested_genres):
            return False

    return True


def find_title_matches(books_df, query, limit=50):
    """Find possible anchor books whose metadata matches the user search query."""
    query = query.strip()

    if not query:
        return books_df.head(0)

    query_terms = re.findall(r"\w+", query.casefold())

    searchable_text = (
        books_df["title"].fillna("") + " " +
        books_df["author"].fillna("") + " " +
        books_df["genres"].fillna("") + " " +
        books_df["note"].fillna("")
    ).str.casefold()

    title_text = books_df["title"].fillna("").str.casefold()
    author_text = books_df["author"].fillna("").str.casefold()
    query_text = query.casefold()

    phrase_pattern = re.escape(query_text)
    title_phrase_mask = title_text.str.contains(phrase_pattern, regex=True, na=False)
    author_phrase_mask = author_text.str.contains(phrase_pattern, regex=True, na=False)
    metadata_phrase_mask = searchable_text.str.contains(phrase_pattern, regex=True, na=False)

    if query_terms:
        terms_mask = searchable_text.apply(
            lambda value: all(term in value for term in query_terms)
        )
    else:
        terms_mask = metadata_phrase_mask

    matches = books_df[
        title_phrase_mask |
        author_phrase_mask |
        metadata_phrase_mask |
        terms_mask
    ].copy()

    if matches.empty:
        return matches

    matches["_search_score"] = (
        title_phrase_mask.loc[matches.index].astype(int) * 4 +
        author_phrase_mask.loc[matches.index].astype(int) * 3 +
        metadata_phrase_mask.loc[matches.index].astype(int) * 2 +
        terms_mask.loc[matches.index].astype(int)
    )
    matches["_stars_sort"] = pd.to_numeric(
        matches.get("Stars"),
        errors="coerce",
    ).fillna(0)

    return (
        matches
        .sort_values(["_search_score", "_stars_sort", "title"], ascending=[False, False, True])
        .drop(columns=["_search_score", "_stars_sort"])
        .head(limit)
        .copy()
    )


def recommend_books(
    books_df,
    similarity_matrix,
    selected_position,
    n_recommendations=5,
    same_cluster_only=True,
    min_stars=None,
    language=None,
    genre_filter=None,
):
    """Recommend books by similarity score, with optional cluster and metadata filters."""
    selected_book = books_df.iloc[selected_position]
    selected_cluster = selected_book["cluster"]

    scores = sorted(
        enumerate(similarity_matrix[selected_position]),
        key=lambda item: item[1],
        reverse=True,
    )

    recommendation_rows = []

    for candidate_position, score in scores:
        if candidate_position == selected_position:
            continue

        candidate = books_df.iloc[candidate_position]

        if same_cluster_only and candidate["cluster"] != selected_cluster:
            continue

        if not passes_filters(
            candidate,
            min_stars=min_stars,
            language=language,
            genre_filter=genre_filter,
        ):
            continue

        recommendation = candidate.copy()
        recommendation["similarity_score"] = score
        recommendation_rows.append(recommendation)

        if len(recommendation_rows) >= n_recommendations:
            break

    if not recommendation_rows:
        return pd.DataFrame()

    return pd.DataFrame(recommendation_rows)


# ==========================================
# HTML rendering helpers
# These functions build reusable HTML snippets for covers, links, shelves, and panels.
# ==========================================

def book_cover_html(row, width=118, height=176):
    """Render a book cover image or a placeholder when the cover URL is missing."""
    title = escape(safe_text(row.get("title")))
    cover_url = safe_text(row.get("cover_url"))

    if cover_url:
        return (
            f'<img src="{escape(cover_url, quote=True)}" alt="{title}" '
            f'style="width:{width}px;height:{height}px;object-fit:cover;'
            'border-radius:6px;border:1px solid rgba(255,255,255,.22);'
            'box-shadow:0 22px 42px rgba(0,0,0,.65);">'
        )

    return (
        f'<div class="cover-placeholder" style="width:{width}px;height:{height}px;">'
        "No cover</div>"
    )


def book_link_html(row):
    """Render the book title as a clickable link when a source URL is available."""
    title = escape(safe_text(row.get("title")))
    book_url = safe_text(row.get("book_url"))
    if not book_url:
        return title
    return f'<a href="{escape(book_url, quote=True)}" target="_blank">{title}</a>'


def render_shelf_book(row, is_anchor=False, score=None):
    """Render one book item on the visual shelf, including cover, title, and score."""
    author = escape(safe_text(row.get("author")))
    title_link = book_link_html(row)
    score_html = ""
    if score is not None:
        score_html = f'<div class="shelf-score">{float(score):.2f}</div>'

    anchor_class = "shelf-anchor" if is_anchor else ""
    cover_width = 145 if is_anchor else 105
    cover_height = 218 if is_anchor else 158

    return (
        f'<div class="shelf-book {anchor_class}">'
        f'{score_html}'
        f'<div class="shelf-book-cover">'
        f'{book_cover_html(row, width=cover_width, height=cover_height)}'
        f'</div>'
        f'<div class="shelf-label">'
        f'<div class="shelf-title">{title_link}</div>'
        f'<div class="shelf-author">{author}</div>'
        f'</div>'
        f'</div>'
    )


def render_shelf(selected_book, recommendations_df):
    """Render the central bookshelf with the selected anchor book and recommendations."""
    recommendation_rows = [
        row
        for _, row in recommendations_df.head(6).iterrows()
    ]
    split_position = min(2, len(recommendation_rows))
    left_books = recommendation_rows[:split_position]
    right_books = recommendation_rows[split_position:]

    shelf_books_html = []
    for row in left_books:
        shelf_books_html.append(
            render_shelf_book(row, score=row.get("similarity_score"))
        )

    shelf_books_html.append(render_shelf_book(selected_book, is_anchor=True))

    for row in right_books:
        shelf_books_html.append(
            render_shelf_book(row, score=row.get("similarity_score"))
        )

    return (
        '<div class="shelf-stage">'
        '<div class="shelf-glow"></div>'
        f'<div class="shelf-row">{"".join(shelf_books_html)}</div>'
        '<div class="wood-shelf"></div>'
        '</div>'
    )


def render_selected_summary(row):
    """Render the details panel for the currently selected anchor book."""
    title = book_link_html(row)
    author = escape(safe_text(row.get("author")))
    cluster_name = escape(safe_text(row.get("cluster_name")))
    cluster = escape(safe_text(row.get("cluster")))
    stars = escape(safe_text(row.get("Stars")))
    language = escape(safe_text(row.get("language")))
    publication_year = escape(format_publication_year(row.get("publication_year")))
    note = escape(short_text(row.get("note"), 700))
    genres = escape(short_text(row.get("genres"), 360))

    return (
        '<div class="selected-summary">'
        '<div class="panel-title">Selected Book Details</div>'
        f'<h2>{title}</h2>'
        f'<div class="selected-author">{author}</div>'
        '<div class="selected-meta-grid">'
        f'<span>Stars: {stars}</span>'
        f'<span>Publication year: {publication_year}</span>'
        f'<span>Language: {language}</span>'
        f'<span>Cluster {cluster}: {cluster_name}</span>'
        '</div>'
        f'<p>{note}</p>'
        f'<div class="tagline">{genres}</div>'
        '</div>'
    )


def render_recommendation_list(recommendations_df):
    """Render the vertical list of recommended books with metadata and descriptions."""
    rows = []
    for _, row in recommendations_df.iterrows():
        note = escape(short_text(row.get("note"), 250))
        genres = escape(short_text(row.get("genres"), 180))
        rows.append(
            '<div class="recommendation-card">'
            f'<div>{book_cover_html(row, width=96, height=144)}</div>'
            '<div>'
            f'<div class="recommendation-title">{book_link_html(row)}</div>'
            f'<div class="recommendation-meta">{escape(safe_text(row.get("author")))}</div>'
            '<div class="recommendation-meta">'
            f'Similarity {float(row.get("similarity_score", 0)):.2f}'
            f' | Stars {escape(safe_text(row.get("Stars")))}'
            '</div>'
            f'<p>{note}</p>'
            f'<div class="mini-genres">{genres}</div>'
            '</div>'
            '</div>'
        )
    return (
        '<div class="recommendations-panel">'
        '<div class="panel-title">Recommended Cards</div>'
        f'<div class="recommendation-grid">{"".join(rows)}</div>'
        '</div>'
    )


def render_cluster_distribution(books_df):
    """Render a compact visual summary of how books are distributed across clusters."""
    cluster_counts = books_df["cluster"].value_counts().sort_index()
    total_books = int(cluster_counts.sum())
    colors = ["#D4AF37", "#2EC4B6", "#E1772E", "#9B5DE5", "#EF476F", "#8F8F8F"]
    gradient_parts = []
    rows = []
    current_percent = 0
    for index, (cluster_id, count) in enumerate(cluster_counts.items()):
        percent = (count / total_books) * 100 if total_books else 0
        color = colors[index % len(colors)]
        next_percent = current_percent + percent
        cluster_rows = books_df[books_df["cluster"] == cluster_id]
        cluster_name = ""
        if "cluster_name" in books_df.columns and not cluster_rows.empty:
            cluster_name_values = cluster_rows["cluster_name"].dropna().mode()
            if not cluster_name_values.empty:
                cluster_name = safe_text(cluster_name_values.iloc[0])

        gradient_parts.append(
            f"{color} {current_percent:.2f}% {next_percent:.2f}%"
        )
        current_percent = next_percent

        rows.append(
            '<div class="cluster-row">'
            '<span>'
            f'<span class="dot" style="background:{color};"></span>'
            f'Cluster {escape(safe_text(cluster_id))}'
            f'<small>{escape(cluster_name)}</small>'
            '</span>'
            f'<span>{count} books | {percent:.1f}%</span>'
            '</div>'
        )
    gradient = ", ".join(gradient_parts) if gradient_parts else "#8F8F8F 0% 100%"

    return (
        f'<div class="cluster-total">{total_books} books in the current dataset</div>'
        f'<div class="cluster-bar" style="background: linear-gradient(90deg, {gradient});"></div>'
        f'{"".join(rows)}'
    )


# ==========================================
# Styling and branding
# These functions define the visual identity of the Streamlit application.
# ==========================================

def render_css():
    import base64
    from pathlib import Path

    image_path = Path(__file__).parent / "390f8b82-accb-408d-bc6f-47f7c48e7ba2.png"

    with open(image_path, "rb") as f:
        bg_image = base64.b64encode(f.read()).decode()

    css = """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700&family=Playfair+Display:wght@600;700&display=swap');

        :root {
            --bg: #101010;
            --panel: rgba(27, 29, 30, .88);
            --panel-strong: rgba(20, 22, 23, .94);
            --gold: #D4AF37;
            --gold-soft: #F0CE68;
            --text: #F5F5F5;
            --muted: #B8B8B8;
            --border: rgba(212, 175, 55, .24);
        }

       .stApp {
        background:
        linear-gradient(rgba(0,0,0,.18), rgba(0,0,0,.28)),
        url("data:image/png;base64,{bg_image}");
        background-size: cover;
        background-position: center -10%;
        background-attachment: fixed;
        color: var(--text);
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(14,16,18,.98), rgba(25,27,28,.96));
            border-right: 1px solid var(--border);
        }

        .st-key-sidebar_brand_block {
            position: relative;
            z-index: 5;
            width: {sidebar_brand_width} !important;
            min-height: {sidebar_brand_min_height};
            transform: translate({sidebar_brand_x}, {sidebar_brand_y});
        }

        .st-key-sidebar_control_panel {
            position: relative;
            z-index: 5;
            width: {sidebar_control_width} !important;
            min-height: {sidebar_control_min_height};
            transform: translate({sidebar_control_x}, {sidebar_control_y});
            padding: 18px 20px;
            background: linear-gradient(145deg, rgba(28,31,32,.92), rgba(18,20,21,.88));
            border: 1px solid rgba(255,255,255,.14);
            border-radius: 13px;
            box-shadow: 0 24px 70px rgba(0,0,0,.42);
        }

        .st-key-sidebar_control_panel div[data-baseweb="input"] > div,
        .st-key-sidebar_control_panel div[data-baseweb="select"] > div {
            background: rgba(26, 29, 30, .94) !important;
            border: 1px solid rgba(255,255,255,.16) !important;
            color: var(--text) !important;
            box-shadow: none !important;
        }

        .st-key-sidebar_control_panel div[data-baseweb="input"] input,
        .st-key-sidebar_control_panel div[data-baseweb="select"] input,
        .st-key-sidebar_control_panel div[data-baseweb="select"] span,
        .st-key-sidebar_control_panel div[data-baseweb="select"] svg {
            color: var(--text) !important;
            fill: var(--text) !important;
        }

        .st-key-sidebar_control_panel div[data-baseweb="input"] > div:hover,
        .st-key-sidebar_control_panel div[data-baseweb="input"] > div:focus-within,
        .st-key-sidebar_control_panel div[data-baseweb="select"] > div:hover,
        .st-key-sidebar_control_panel div[data-baseweb="select"] > div:focus-within {
            background: rgba(34, 37, 39, .98) !important;
            border-color: rgba(240,206,104,.28) !important;
        }

        .st-key-sidebar_control_panel input::placeholder {
            color: rgba(245,245,245,.55) !important;
        }

        .st-key-reference_book_panel {
            position: relative;
            z-index: 6;
            width: {reference_book_width} !important;
            min-height: {reference_book_min_height};
            margin-left: auto;
            margin-right: auto;
            transform: translate({reference_book_x}, {reference_book_y});
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: var(--gold-soft);
            font-family: 'Playfair Display', serif;
        }

        .main .block-container {
            max-width: 1480px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            font-family: 'Playfair Display', serif;
        }

        .hero-title {
            text-align: center;
            font-family: 'Playfair Display', serif;
            color: var(--gold-soft);
            margin-bottom: 10px;
            text-shadow: 0 2px 24px rgba(212,175,55,.25);
            width: {main_title_width};
            transform: translate({main_title_x}, {main_title_y});
        }

        .project-title-main {
            display: block;
            color: var(--gold-soft);
            font-family: 'Playfair Display', serif;
            font-size: {main_title_font_size};
            font-weight: 700;
            line-height: .98;
            letter-spacing: .01em;
            text-shadow: 0 2px 24px rgba(212,175,55,.28);
        }

        .project-title-subtitle {
            display: block;
            color: var(--text);
            font-family: 'Playfair Display', serif;
            font-size: {main_title_subtitle_size};
            font-weight: 600;
            line-height: 1.05;
            letter-spacing: .01em;
            margin-top: 6px;
        }

        .sidebar-project-title .project-title-main {
            font-size: {sidebar_brand_title_size};
            text-align: left;
        }

        .sidebar-project-title .project-title-subtitle {
            font-size: {sidebar_brand_subtitle_size};
            color: var(--text);
            text-align: center;
        }

        .hero-subtitle {
            text-align: center;
            color: var(--text);
            margin-bottom: 26px;
        }

        .brand {
            font-family: 'Playfair Display', serif;
            color: var(--text);
            font-size: {sidebar_brand_title_size};
            margin: 4px 0 8px 0;
        }

        .brand span {
            color: #A6A6A6;
        }

        .sidebar-copy {
            color: var(--text);
            font-size: 17px;
            line-height: 1.3;
            margin-bottom: 18px;
        }

        .glass-panel {
            background: linear-gradient(145deg, rgba(28,31,32,.92), rgba(18,20,21,.88));
            border: 1px solid rgba(255,255,255,.14);
            border-radius: 13px;
            box-shadow: 0 24px 70px rgba(0,0,0,.42);
        }

        .panel-pad {
            padding: 18px 20px;
        }

        .panel-title {
            color: var(--gold-soft);
            text-transform: uppercase;
            letter-spacing: .04em;
            font-weight: 700;
            margin-bottom: 12px;
        }

        .reference-book-label {
            font-size: {reference_book_label_size};
            font-weight: 700;
            color: var(--gold-soft);
            margin-bottom: 8px;
        }

        .st-key-reference_book_panel div[data-baseweb="select"] > div {
            background: rgba(35, 38, 39, .88) !important;
            border: 1px solid rgba(255,255,255,.18) !important;
            color: var(--text) !important;
            box-shadow: none !important;
        }

        .st-key-reference_book_panel div[data-baseweb="select"] span,
        .st-key-reference_book_panel div[data-baseweb="select"] input,
        .st-key-reference_book_panel div[data-baseweb="select"] svg {
            color: var(--text) !important;
            fill: var(--text) !important;
        }

        .st-key-reference_book_panel div[data-baseweb="select"] > div:hover,
        .st-key-reference_book_panel div[data-baseweb="select"] > div:focus-within {
            background: rgba(45, 48, 50, .94) !important;
            border-color: rgba(240,206,104,.32) !important;
        }

        .shelf-stage {
            position: relative;
            min-height: 430px;
            border-radius: 24px;
            overflow: hidden;
            padding: 62px 28px 38px;
            background:
                linear-gradient(rgba(10,8,6,.42), rgba(10,8,6,.8)),
                radial-gradient(circle at 50% 30%, rgba(212,175,55,.18), transparent 34%),
                linear-gradient(180deg, rgba(56,32,18,.72), rgba(15,12,10,.95));
            border: 1px solid rgba(255,255,255,.12);
            box-shadow: inset 0 0 90px rgba(0,0,0,.55), 0 26px 80px rgba(0,0,0,.45);
        }

        .shelf-stage::before {
            content: "";
            position: absolute;
            inset: 0;
            background:
                linear-gradient(90deg, rgba(255,255,255,.04) 1px, transparent 1px),
                linear-gradient(180deg, transparent 68%, rgba(88,47,22,.42) 68%, rgba(88,47,22,.42) 72%, transparent 72%);
            background-size: 105px 100%, 100% 120px;
            opacity: .45;
            pointer-events: none;
        }

        .shelf-glow {
            position: absolute;
            left: 20%;
            right: 20%;
            top: 22px;
            height: 90px;
            background: radial-gradient(ellipse at center, rgba(240,206,104,.26), transparent 70%);
            pointer-events: none;
        }

        .shelf-row {
            position: relative;
            z-index: 2;
            display: flex;
            align-items: flex-end;
            justify-content: center;
            gap: 24px;
            min-height: 295px;
        }

        .shelf-book {
            position: relative;
            width: 145px;
            text-align: center;
            transition: transform .18s ease, filter .18s ease;
        }

        .shelf-book:hover {
            transform: translateY(-6px);
            filter: brightness(1.08);
        }

        .shelf-anchor {
            width: 190px;
            margin: 0 12px;
        }

        .shelf-book-cover {
            display: inline-block;
            padding: 7px;
            border-radius: 10px;
            background: radial-gradient(circle, rgba(212,175,55,.2), rgba(0,0,0,.22));
        }

        .shelf-label {
            margin-top: 8px;
            min-height: 74px;
            background: rgba(0,0,0,.56);
            border: 1px solid rgba(255,255,255,.08);
            border-radius: 9px;
            padding: 8px 9px;
        }

        .shelf-title a,
        .shelf-title {
            color: var(--text);
            font-weight: 700;
            text-decoration: none;
        }

        .shelf-author {
            color: var(--muted);
            font-size: 13px;
        }

        .shelf-score {
            position: absolute;
            right: 3px;
            top: -9px;
            z-index: 4;
            min-width: 44px;
            height: 34px;
            border-radius: 18px;
            background: rgba(23,26,27,.96);
            border: 1px solid rgba(240,206,104,.35);
            color: var(--gold-soft);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            box-shadow: 0 10px 24px rgba(0,0,0,.45);
        }

        .wood-shelf {
            position: relative;
            z-index: 1;
            height: 28px;
            margin: -4px auto 0;
            max-width: 92%;
            border-radius: 5px;
            background: linear-gradient(180deg, #7A421E, #2A160C);
            border-top: 1px solid rgba(240,206,104,.28);
            box-shadow: 0 18px 40px rgba(0,0,0,.55);
        }

        .selected-summary {
            margin-top: 18px;
            padding: 22px 24px;
            border-radius: 13px;
            background: linear-gradient(145deg, rgba(28,31,32,.92), rgba(18,20,21,.9));
            border: 1px solid rgba(255,255,255,.12);
        }

        .selected-summary h2 {
            margin: 0 0 4px 0;
            color: var(--gold-soft);
            font-size: 30px;
        }

        .selected-summary h2 a {
            color: var(--gold-soft);
            text-decoration: none;
        }

        .selected-author {
            color: var(--text);
            font-weight: 700;
            margin-bottom: 12px;
        }

        .selected-meta-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px 18px;
            color: var(--muted);
            font-size: 14px;
            margin-bottom: 14px;
        }

        .tagline {
            color: var(--muted);
            font-size: 14px;
        }

        .cover-placeholder {
            border: 1px solid rgba(255,255,255,.2);
            border-radius: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: var(--muted);
            background: rgba(255,255,255,.06);
        }

        .side-card {
            padding: 18px 20px;
            margin-bottom: 14px;
            border-radius: 12px;
            background: linear-gradient(145deg, rgba(31,34,35,.92), rgba(16,18,19,.92));
            border: 1px solid rgba(255,255,255,.13);
        }

        .side-card ul {
            margin: 0;
            padding-left: 20px;
        }

        .side-card li {
            margin-bottom: 10px;
        }

        .model-line,
        .cluster-row {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            margin: 9px 0;
            color: var(--text);
        }

        .cluster-row span:first-child {
            max-width: 62%;
        }

        .cluster-row small {
            display: block;
            margin-left: 20px;
            color: var(--muted);
            font-size: 12px;
        }

        .cluster-total {
            color: var(--muted);
            margin-bottom: 10px;
        }

        .cluster-bar {
            display: flex;
            width: 100%;
            height: 14px;
            overflow: hidden;
            border-radius: 999px;
            background: rgba(255,255,255,.08);
            margin-bottom: 14px;
        }

        .cluster-bar-segment {
            display: block;
            min-width: 2px;
        }

        .dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 8px;
        }

        .recommendations-panel {
            margin-top: 18px;
            padding: 18px 20px;
            border-radius: 13px;
            background: linear-gradient(145deg, rgba(31,34,35,.92), rgba(16,18,19,.92));
            border: 1px solid rgba(255,255,255,.13);
        }

        .recommendation-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 14px;
        }

        .recommendation-card {
            display: flex;
            align-items: flex-start;
            gap: 14px;
            padding: 16px;
            border-radius: 12px;
            background: rgba(17,19,20,.82);
            border: 1px solid rgba(255,255,255,.1);
        }

        .recommendation-title a,
        .recommendation-title {
            color: var(--gold-soft);
            font-weight: 700;
            text-decoration: none;
        }

        .recommendation-meta,
        .mini-genres {
            color: var(--muted);
            font-size: 13px;
        }

        .stButton > button {
            width: 100%;
            border-radius: 8px;
            background: linear-gradient(90deg, #D4AF37, #F0CE68);
            color: #111;
            border: none;
            font-weight: 700;
        }
        </style>
        """

    css_replacements = {
        "{bg_image}": bg_image,
        "{sidebar_brand_x}": SIDEBAR_BRAND_X,
        "{sidebar_brand_y}": SIDEBAR_BRAND_Y,
        "{sidebar_brand_width}": SIDEBAR_BRAND_WIDTH,
        "{sidebar_brand_min_height}": SIDEBAR_BRAND_MIN_HEIGHT,
        "{sidebar_brand_title_size}": SIDEBAR_BRAND_TITLE_SIZE,
        "{sidebar_brand_subtitle_size}": SIDEBAR_BRAND_SUBTITLE_SIZE,
        "{sidebar_control_x}": SIDEBAR_CONTROL_X,
        "{sidebar_control_y}": SIDEBAR_CONTROL_Y,
        "{sidebar_control_width}": SIDEBAR_CONTROL_WIDTH,
        "{sidebar_control_min_height}": SIDEBAR_CONTROL_MIN_HEIGHT,
        "{reference_book_x}": REFERENCE_BOOK_X,
        "{reference_book_y}": REFERENCE_BOOK_Y,
        "{reference_book_width}": REFERENCE_BOOK_WIDTH,
        "{reference_book_min_height}": REFERENCE_BOOK_MIN_HEIGHT,
        "{reference_book_label_size}": REFERENCE_BOOK_LABEL_SIZE,
        "{main_title_x}": MAIN_TITLE_X,
        "{main_title_y}": MAIN_TITLE_Y,
        "{main_title_width}": MAIN_TITLE_WIDTH,
        "{main_title_font_size}": MAIN_TITLE_FONT_SIZE,
        "{main_title_subtitle_size}": MAIN_TITLE_SUBTITLE_SIZE,
    }

    for placeholder, value in css_replacements.items():
        css = css.replace(placeholder, value)

    st.markdown(css, unsafe_allow_html=True)


def render_sidebar_brand():
    """Render the sidebar brand block and short app description."""
    with st.sidebar:
        with st.container(key="sidebar_brand_block"):
            st.markdown(
                """
                <div class="sidebar-project-title">
                    <span class="project-title-main">World over Faces</span>
                    <span class="project-title-subtitle">Bookshelf</span>
                </div>
                <div class="sidebar-copy">
                    Discover similar books using unsupervised machine learning.
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==========================================
# Main application flow
# This block loads data, renders controls, generates recommendations, and displays results.
# ==========================================

books_df = load_books()
similarity_matrix = load_similarity_matrix()
render_css()

if books_df is None or similarity_matrix is None:
    st.warning(
        "Prepared app files were not found. Run the Streamlit export section in "
        "03_Merged_Processing.ipynb with SAVE_STREAMLIT_FILES = True."
    )
    st.stop()


render_sidebar_brand()
genre_options = get_genre_options(books_df)

# ==========================================
# Sidebar controls
# This block collects the user search query and recommendation filters.
# ==========================================

with st.sidebar:
    control_panel = st.container(key="sidebar_control_panel")

with control_panel:
    st.markdown('<div class="panel-title">Control Panel</div>', unsafe_allow_html=True)
    query = st.text_input("Key word", value="", placeholder="e.g., Sapiens")
    min_stars = st.slider("Minimum rating", 0.0, 5.0, 0.0, 0.1)

    language_options = ["Any"]
    if "language" in books_df.columns:
        common_languages = (
            books_df["language"]
            .dropna()
            .astype(str)
            .str.split(",")
            .explode()
            .str.strip()
            .replace("", np.nan)
            .dropna()
            .value_counts()
            .head(15)
            .index
            .tolist()
        )
        language_options.extend(common_languages)

    selected_language = st.selectbox("Language", language_options, index=0)
    selected_genres = st.multiselect(
        "Genres (optional)",
        genre_options,
        default=[],
        help="Choose one genre or several genres. A book is kept if it matches at least one selected genre.",
    )
    same_cluster_only = st.checkbox("Same cluster only", value=False)
    n_recommendations = st.slider("Number of recommendations", 3, 6, 5)


# ==========================================
# Anchor book selection and recommendation generation
# This block finds the selected book and computes similar books.
# ==========================================

if not query.strip():
    st.markdown(
        """
        <div class="hero-title">
            <span class="project-title-main">World Over Faces</span>
            <span class="project-title-subtitle">Bookshelf</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("Enter a keyword or book title in the sidebar to start exploring recommendations.")
    st.stop()

matches = find_title_matches(books_df, query)

if matches.empty:
    st.markdown(
        """
        <div class="hero-title">
            <span class="project-title-main">World Over Faces</span>
            <span class="project-title-subtitle">Bookshelf</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("No matching books found. Try another title search.")
    st.stop()

match_labels = [
    f"{row.title} - {row.author}"
    for row in matches.itertuples()
]


def format_anchor_match_label(index):
    """Return a readable label for the reference-book selector."""
    safe_index = safe_anchor_match_index(index)
    return match_labels[safe_index]


def safe_anchor_match_index(value, default=0):
    """Convert a reference-book widget value into a valid match index."""
    if value in match_labels:
        return match_labels.index(value)

    return safe_option_index(value, len(match_labels), default=default)


def show_next_anchor_match(match_count):
    """Move the reference-book selector to the next available search match."""
    if match_count <= 0:
        return

    current_index = safe_anchor_match_index(
        st.session_state.get(
            REFERENCE_BOOK_WIDGET_KEY,
            st.session_state.get("anchor_match_index", 0),
        ),
    )
    next_index = (current_index + 1) % match_count
    st.session_state["anchor_match_index"] = next_index
    st.session_state[REFERENCE_BOOK_WIDGET_KEY] = next_index


if st.session_state.get("last_anchor_query") != query:
    st.session_state["last_anchor_query"] = query
    st.session_state["anchor_match_index"] = 0
    st.session_state[REFERENCE_BOOK_WIDGET_KEY] = 0

raw_anchor_index = st.session_state.get(
    REFERENCE_BOOK_WIDGET_KEY,
    st.session_state.get("anchor_match_index", 0),
)
current_anchor_index = safe_anchor_match_index(raw_anchor_index)

st.session_state["anchor_match_index"] = current_anchor_index
if st.session_state.get(REFERENCE_BOOK_WIDGET_KEY) != current_anchor_index:
    st.session_state[REFERENCE_BOOK_WIDGET_KEY] = current_anchor_index
selected_match_position = current_anchor_index
st.session_state["anchor_match_index"] = selected_match_position


# ==========================================
# Dashboard layout
# This block displays the shelf, selected book details, recommendations, and model notes.
# ==========================================

main_col, right_col = st.columns([3, 1])

with main_col:
    st.markdown(
        """
        <div class="hero-title">
            <span class="project-title-main">World Over Faces</span>
            <span class="project-title-subtitle">Bookshelf</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-subtitle">A horizontal recommendation shelf arranged by combined similarity</div>',
        unsafe_allow_html=True,
    )

    shelf_placeholder = st.empty()

    with st.container(key="reference_book_panel"):
        st.caption(f"Found {len(match_labels)} possible anchor books for this search.")

        st.button(
            "Show another matching book",
            disabled=len(match_labels) <= 1,
            on_click=show_next_anchor_match,
            args=(len(match_labels),),
        )

        st.markdown(
            '<div class="reference-book-label">Reference Book</div>',
            unsafe_allow_html=True,
        )

        selected_match_position = st.selectbox(
            "Reference Book",
            options=range(len(match_labels)),
            format_func=format_anchor_match_label,
            label_visibility="collapsed",
            key=REFERENCE_BOOK_WIDGET_KEY,
        )

        st.session_state["anchor_match_index"] = safe_anchor_match_index(selected_match_position)
        selected_match_position = st.session_state["anchor_match_index"]

    selected_book_position = int(matches.iloc[selected_match_position]["book_position"])
    selected_book = books_df.iloc[selected_book_position]

    recommendations_df = recommend_books(
        books_df=books_df,
        similarity_matrix=similarity_matrix,
        selected_position=selected_book_position,
        n_recommendations=n_recommendations,
        same_cluster_only=same_cluster_only,
        min_stars=min_stars,
        language=selected_language,
        genre_filter=selected_genres,
    )

    with shelf_placeholder.container():
        if recommendations_df.empty:
            st.info("No recommendations matched the current filters. Try relaxing the filters.")
        else:
            st.markdown(render_shelf(selected_book, recommendations_df), unsafe_allow_html=True)

    st.markdown(render_selected_summary(selected_book), unsafe_allow_html=True)

    if not recommendations_df.empty:
        st.markdown(render_recommendation_list(recommendations_df), unsafe_allow_html=True)

with right_col:
    selected_cluster = safe_text(selected_book.get("cluster"))
    selected_cluster_name = escape(safe_text(selected_book.get("cluster_name")))
    genre_filter_text = ", ".join(selected_genres) if selected_genres else "Any"
    cluster_count = books_df["cluster"].nunique()
    max_similarity = 0
    if not recommendations_df.empty:
        max_similarity = recommendations_df["similarity_score"].max()

    right_panel_html = (
        '<div class="side-card">'
        '<div class="panel-title">Current Selection Parameters</div>'
        '<ul>'
        f'<li>Same cluster: {"Yes" if same_cluster_only else "Optional"} (Cluster {selected_cluster})</li>'
        f'<li>Cluster theme: {selected_cluster_name}</li>'
        f'<li>Text + genre similarity: up to {max_similarity:.2f}</li>'
        f'<li>Language filter: {escape(selected_language)}</li>'
        f'<li>Genre filter: {escape(genre_filter_text)}</li>'
        '</ul>'
        '</div>'
        '<div class="side-card">'
        '<div class="panel-title">Model Info</div>'
        '<div class="model-line"><span>Vectorization</span><span>Text</span></div>'
        '<div class="model-line"><span>TruncatedSVD</span><span>300 dims</span></div>'
        f'<div class="model-line"><span>Clustering</span><span>{cluster_count} clusters</span></div>'
        '<div class="model-line"><span>Similarity</span><span>Combined</span></div>'
        '<div class="model-line"><span>Learning Type</span><span>Unsupervised</span></div>'
        '</div>'
        '<div class="side-card">'
        '<div class="panel-title">Cluster Distribution</div>'
        f'{render_cluster_distribution(books_df)}'
        '</div>'
    )
    st.markdown(right_panel_html, unsafe_allow_html=True)
