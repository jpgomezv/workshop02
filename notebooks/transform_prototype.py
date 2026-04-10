# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Data Cleaning & Transformation Prototype
# This notebook prototypes the data cleaning logic using Pandas. It prepares the raw Spotify dataset and the staging Grammys dataset for eventual loading into a Data Warehouse.

# %%
import os
import sys
import re
import difflib
import pandas as pd

# Enforce UTF-8 for Windows console printing
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
from sqlalchemy import create_engine
from dotenv import load_dotenv

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)

# Load environment variables
load_dotenv("../.env")

# %% [markdown]
# ---
# # Step 1: Clean Spotify Data
# First, we load the raw data.

# %%
spotify_raw = pd.read_csv("../data/raw/spotify_dataset.csv")

# 1. Drop Unnamed: 0, null rows, and exact row duplicates
spotify_clean = spotify_raw.drop(columns=['Unnamed: 0']).dropna().drop_duplicates().copy()
print(f"Original shape: {spotify_raw.shape}, After droping nulls & exact duplicates: {spotify_clean.shape}")

# %%
non_musical_genres = ['german', 'french', 'iranian', 'spanish', 'swedish', 'turkish', 'indian', 'brazil', 'world-music', 'comedy']
 
# 1. Identify track_ids that have AT LEAST ONE valid (musical) genre
valid_tracks = spotify_clean[~spotify_clean['track_genre'].isin(non_musical_genres)]['track_id'].unique()

# 2. Identify tracks that ONLY have non-musical genres (Exceptions to keep)
only_invalid_tracks_df = spotify_clean[~spotify_clean['track_id'].isin(valid_tracks)]
print(f"Tracks that ONLY have non-musical genres and will be kept as exceptions: {only_invalid_tracks_df['track_id'].nunique()}")
print("Sample of tracks kept despite non-musical genres:")
print(only_invalid_tracks_df[['track_id', 'track_name', 'track_genre']].head(5))

# 3. Apply Safe Filtering:
# - Keep the row if the genre is musical.
# - Keep the row if the genre is non-musical BUT the track has no musical alternative.
spotify_filtered = spotify_clean[
    (~spotify_clean['track_genre'].isin(non_musical_genres)) | 
    (~spotify_clean['track_id'].isin(valid_tracks))
].copy()

print(f"Total rows after safe genre filtering: {spotify_filtered.shape[0]}")

# %% [markdown]
# ### Macro Genre Mapping
# We map the 114 subgenres into ~12 broader Macro Genres to reduce cardinality for the Data Warehouse DIM_GENRE table.

# %%
genre_macro_map = {
    'pop': ['pop', 'indie-pop', 'j-pop', 'k-pop', 'cantopop', 'mandopop', 'power-pop', 'synth-pop', 'pop-film'],
    'rock': ['rock', 'alt-rock', 'alternative', 'hard-rock', 'punk-rock', 'psych-rock', 'rock-n-roll', 'rockabilly', 'grunge', 'j-rock', 'goth', 'emo', 'punk', 'british', 'indie'],
    'metal': ['metal', 'heavy-metal', 'black-metal', 'death-metal', 'metalcore', 'grindcore', 'hardcore'],
    'electronic/dance': ['dance', 'edm', 'electro', 'electronic', 'house', 'deep-house', 'chicago-house', 'progressive-house', 'techno', 'detroit-techno', 'minimal-techno', 'club', 'disco', 'drum-and-bass', 'dubstep', 'trance', 'hardstyle', 'breakbeat', 'idm', 'j-dance', 'party', 'garage', 'industrial'],
    'hip-hop': ['hip-hop', 'trip-hop'],
    'r&b/soul': ['r-n-b', 'soul', 'funk', 'groove', 'gospel'],
    'latin': ['latin', 'latino', 'reggaeton', 'salsa', 'tango', 'samba', 'forro', 'pagode', 'sertanejo', 'mpb'],
    'classical': ['classical', 'opera', 'piano'],
    'jazz/blues': ['jazz', 'blues'],
    'folk/acoustic': ['folk', 'acoustic', 'singer-songwriter', 'songwriter', 'bluegrass', 'guitar', 'honky-tonk', 'romance'],
    'country': ['country'],
    'world/other': ['afrobeat', 'malay', 'reggae', 'dub', 'ska', 'disney', 'show-tunes', 'anime', 'j-idol', 'children', 'kids', 'chill', 'sleep', 'sad', 'happy', 'study', 'new-age', 'ambient', 'dancehall']
}

# Invert dictionary for fast mapping
inv_map = {v: k for k, values in genre_macro_map.items() for v in values}
# We use the map and default to 'other' if not present
spotify_filtered['macro_genre'] = spotify_filtered['track_genre'].map(lambda x: inv_map.get(x, 'other'))

print("Sample Macro Genre Mappings:")
print(spotify_filtered[['track_genre', 'macro_genre']].drop_duplicates().sample(8))

# %% [markdown]
# ### Deduplicate tracks
# We resolve duplicate `track_id`s by summarizing genres into lists and taking the maximum popularity.
# **Design Evolution**: To safely handle "Conceptual Duplicates" (same track name & artists, but different releases/IDs), we must *first* perform our `track_id` grouping so we don't lose associated genres. *Then* we sort by popularity and drop the conceptual duplicates.

# %%
# Aggregation dictionary for track_id grouping
agg_funcs = {
    col: 'first' for col in spotify_filtered.columns if col not in ['track_genre', 'macro_genre', 'popularity', 'track_id']
}
# Make sure genres group into a list, and popularity takes the max
agg_funcs['track_genre'] = lambda x: list(set(x))
agg_funcs['macro_genre'] = lambda x: list(set(x))
agg_funcs['popularity'] = 'max'

spotify_grouped = spotify_filtered.groupby('track_id', as_index=False).agg(agg_funcs)

# Now Handle Conceptual Duplicates: Sort by pop, drop duplicates by 'track_name' + 'artists'
spotify_dedup = spotify_grouped.sort_values('popularity', ascending=False).drop_duplicates(subset=['track_name', 'artists'], keep='first')

print(f"Shape after track_id grouping (Aggregation): {spotify_grouped.shape}")
print(f"Shape after conceptual deduplication (Final Tracks): {spotify_dedup.shape}")

# Check for a track that previously had multiple genres
multi_genre_sample = spotify_dedup[spotify_dedup['track_genre'].map(len) > 1].head(1)
if not multi_genre_sample.empty:
    print("\nCheck - Track with multiple aggregated genres:")
    print(multi_genre_sample[['track_name', 'track_genre', 'macro_genre']])

# %% [markdown]
# ### Artist Prep & Feature Engineering
# **Design Choice on Artists**: 
# Choosing just the primary artist *does* strip credit away from collaborators. To solve this, we create `primary_artist` (for simple analytics) BUT we also keep an `artist_list` that we can use later for a dimensional model's Bridge Table. 

# %%
# Artist Prep
spotify_dedup['primary_artist'] = spotify_dedup['artists'].str.split(';').str[0].str.strip()
spotify_dedup['artist_list'] = spotify_dedup['artists'].str.split(';')

# Feature Engineering
# 1. duration_min
spotify_dedup['duration_min'] = round(spotify_dedup['duration_ms'] / 60000, 2)

# 2. popularity_cat
bins = [-1, 33, 66, 100]
labels = ['low', 'medium', 'high']
spotify_dedup['popularity_cat'] = pd.cut(spotify_dedup['popularity'], bins=bins, labels=labels)

# 3. is_loud
spotify_dedup['is_loud'] = spotify_dedup['loudness'] > -5.0

# 4. is_live
spotify_dedup['is_live'] = spotify_dedup['liveness'] > 0.8

# 5. emotion
def categorize_emotion(valence):
    if valence < 0.33:
        return 'Sad/Melancholy'
    elif valence < 0.66:
        return 'Neutral'
    else:
        return 'Happy/Cheerful'

spotify_dedup['emotion'] = spotify_dedup['valence'].apply(categorize_emotion)

# 6. Music Theory Mappings
spotify_dedup['mode_name'] = spotify_dedup['mode'].map({0: 'Minor', 1: 'Major'})

pitch_map = {-1: 'No Key', 0: 'C', 1: 'C♯/D♭', 2: 'D', 3: 'D♯/E♭', 4: 'E', 5: 'F', 6: 'F♯/G♭', 7: 'G', 8: 'G♯/A♭', 9: 'A', 10: 'A♯/B♭', 11: 'B'}
spotify_dedup['key_name'] = spotify_dedup['key'].map(pitch_map)

spotify_dedup['explicit_str'] = spotify_dedup['explicit'].map({True: 'Yes', False: 'No'})

print("\nFinal Spotify Feature Engineering Result:")
print(spotify_dedup[['track_name', 'macro_genre', 'duration_min', 'popularity_cat', 'key_name', 'mode_name', 'emotion']].head(5))

# %% [markdown]
# ---
# # Step 2: Clean Grammys Data

# %%
# Database connection setup
USER = os.getenv("POSTGRES_USER")
PASSWORD = os.getenv("POSTGRES_PASSWORD")
HOST = os.getenv("POSTGRES_HOST")
PORT = os.getenv("POSTGRES_PORT")
DB = os.getenv("POSTGRES_DB")

DATABASE_URL = f"postgresql+psycopg2://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}"
engine = create_engine(DATABASE_URL)

# Read the grammys table into a DataFrame
grammy_raw = pd.read_sql_table("grammys", engine, schema="staging")

# %% [markdown]
# ### 1. Basic Cleanup & Renaming
# Based on our EDA findings, we drop unused columns and rows without nominees. We also correct the misleading `winner` column.

# %%
print(f"Grammy original shape: {grammy_raw.shape}")

# Drop unused columns
grammy_raw.drop(columns=['published_at', 'updated_at', 'img'], inplace=True, errors='ignore')

# Drop null nominees
grammy_raw.dropna(subset=['nominee'], inplace=True)

# Rename winner because it actually means 'is_nominated' (all values are True)
grammy_raw.rename(columns={'winner': 'is_nominated'}, inplace=True)

# Clean '(Various Artists)' in the artist column if it exists natively
if 'artist' in grammy_raw.columns:
    grammy_raw['artist'] = grammy_raw['artist'].replace('(Various Artists)', 'Various Artists')

print(f"Grammy shape after basic cleanup: {grammy_raw.shape}")
print(grammy_raw[['year', 'category', 'nominee', 'artist']].head(3))

# %% [markdown]
# ### Advanced Category Normalization (NLP)
# We use strict dictionary mapping for the 'Big Four' categories to ensure 100% accuracy, and conservative Fuzzy Matching (90% threshold) for the rest.

# %%
# We seed our official list with the major categories
official_core_categories = [
    'Record Of The Year', 'Album Of The Year', 'Song Of The Year', 'Best New Artist',
    'Producer Of The Year, Non-Classical', 'Songwriter Of The Year, Non-Classical',
    'Pop Solo Performance', 'Pop Duo/Group Performance', 'Pop Vocal Album',
    'Dance/Electronic Recording', 'Dance Pop Recording', 'Dance/Electronic Album',
    'Remixed Recording', 'Rock Performance', 'Metal Performance', 'Rock Song',
    'Rock Album', 'Alternative Music Performance', 'Alternative Music Album',
    'R&B Performance', 'Traditional R&B Performance', 'R&B Song', 'Progressive R&B Album',
    'R&B Album', 'Rap Performance', 'Melodic Rap Performance', 'Rap Song', 'Rap Album',
    'Spoken Word Poetry Album', 'Jazz Performance', 'Jazz Vocal Album', 'Jazz Instrumental Album',
    'Large Jazz Ensemble Album', 'Latin Jazz Album', 'Alternative Jazz Album',
    'Traditional Pop Vocal Album', 'Contemporary Instrumental Album',
    'Musical Theater Album', 'Country Solo Performance', 'Country Duo/Group Performance',
    'Country Song', 'Country Album', 'American Roots Performance', 'Americana Performance',
    'American Roots Song', 'Americana Album', 'Bluegrass Album', 'Traditional Blues Album',
    'Contemporary Blues Album', 'Folk Album', 'Regional Roots Music Album',
    'Gospel Performance/Song', 'Contemporary Christian Music Performance/Song',
    'Gospel Album', 'Contemporary Christian Music Album', 'Roots Gospel Album',
    'Latin Pop Album', 'Música Urbana Album', 'Latin Rock or Alternative Album',
    'Música Mexicana Album (Including Tejano)', 'Tropical Latin Album', 'Global Music Performance',
    'African Music Performance', 'Global Music Album', 'Reggae Album', 'New Age, Ambient, Or Chant Album',
    "Children's Music Album", 'Comedy Album', 'Audio Book, Narration and Storytelling Recording',
    'Compilation Soundtrack For Visual Media', 'Score Soundtrack For Visual Media',
    'Score Soundtrack For Video Games and Other Interactive Media', 'Song Written For Visual Media',
    'Music Video', 'Music Film', 'Recording Package', 'Boxed/Special Limited Edition Package',
    'Album Notes', 'Historical Album', 'Engineered Album, Non-Classical', 'Engineered Album, Classical',
    'Producer Of The Year, Classical', 'Immersive Audio Album', 'Instrumental Composition',
    'Arrangement, Instrumental Or A Cappella', 'Arrangement, Instruments And Vocals',
    'Orchestral Performance', 'Opera Recording', 'Choral Performance', 'Chamber Music/Small Ensemble Performance',
    'Classical Instrumental Solo', 'Classical Solo Vocal Album', 'Classical Compendium',
    'Contemporary Classical Composition'
]

def normalize_category(cat):
    if pd.isna(cat): return cat
    
    # Strict matching for Big Four
    big_four = ['Album Of The Year', 'Record Of The Year', 'Song Of The Year', 'Best New Artist']
    for bf in big_four:
        if bf.lower() in cat.lower():
            return bf
            
    # Fuzzy Matching (>90%) against our official list
    matches = difflib.get_close_matches(cat, official_core_categories, n=1, cutoff=0.90)
    if matches:
        return matches[0]
    return cat

grammy_raw['mapped_category'] = grammy_raw['category'].apply(normalize_category)
print(f"Original Categories: {grammy_raw['category'].nunique()}")
print(f"Mapped Categories: {grammy_raw['mapped_category'].nunique()}")
print("\nSample mapped categories:")
print(grammy_raw[['category', 'mapped_category']].drop_duplicates().head(10))

# %% [markdown]
# ### Extracting the Artist (Role-Based Extraction)
# We surgically parse the nominee, artist, or workers column based on roles.

# %%
def extract_clean_artist(row):
    category = row['mapped_category'] if pd.notna(row['mapped_category']) else ""
    category_lower = category.lower()
    
    # 1. Smarter Artist Imputation from Nominees
    imply_nominee_is_artist = ['best new artist', 'producer of the year', 'remixer']
    if any(keyword in category_lower for keyword in imply_nominee_is_artist):
        return row['nominee']
    
    # 2. If 'artist' column is already populated natively
    if pd.notna(row['artist']):
        return row['artist']
    
    # 3. Role-Based search inside 'workers'
    if pd.notna(row['workers']):
        workers_str = row['workers'].lower()
        
        # We explicitly ignore these roles
        ignore_keywords = ['producer', 'engineer', 'mixer']
        # We explicitly keep these roles (or if it's implicitly a performance role)
        keep_keywords = ['soloist', 'conductor', 'artist', 'performer', 'songwriter', 'composer']
        
        # 3a. Parenthesis parsing first — parentheses typically contain stage names
        # e.g., "Billie Eilish O'Connell & Finneas O'Connell, songwriters (Billie Eilish)"
        # → extracts "Billie Eilish" (stage name) instead of the legal/songwriter names
        match = re.search(r'\(([^)]+)\)', row['workers'])
        if match:
            extracted = match.group(1).strip()
            
            will_ignore = any(keyword in workers_str for keyword in ignore_keywords)
            will_keep = any(keyword in workers_str for keyword in keep_keywords)
            
            # If it's a kept role, or not explicitly an ignored role, we keep it
            if will_keep or not will_ignore:
                return extracted
        
        # 3b. Fallback: Comma parsing "Name, role" (when no parentheses are present)
        parts = row['workers'].split(',')
        if len(parts) > 1:
            for role in keep_keywords:
                if role in parts[1].lower():
                    return parts[0].strip()
            
    # 4. Default fallback
    return row['nominee']

grammy_raw['clean_artist'] = grammy_raw.apply(extract_clean_artist, axis=1)

print("\nGrammy Artist Extraction Sample (from raw strings):")
# Show cases where 'workers' was used to extract the artist
worker_extracts = grammy_raw[grammy_raw['artist'].isna() & grammy_raw['workers'].notna()].head(5)
print(worker_extracts[['nominee', 'workers', 'clean_artist']])

# Multiple Artist Handling in Grammys
def split_grammy_artists(artist_str):
    if pd.isna(artist_str):
        return []
    # Replace common connectors with a pipe | delimiter
    s = re.sub(r'(?i)\s+featuring\s+|\s+&\s+|\s+and\s+|,', '|', artist_str)
    # Split by pipe and clean
    return [a.strip() for a in s.split('|') if a.strip()]

grammy_raw['grammy_artist_list'] = grammy_raw['clean_artist'].apply(split_grammy_artists)

# Filter to needed columns (note we use mapped_category now)
grammy_clean = grammy_raw[['year', 'mapped_category', 'nominee', 'clean_artist', 'grammy_artist_list', 'is_nominated']].copy()
grammy_clean.rename(columns={'mapped_category': 'category'}, inplace=True)
grammy_clean.head(10)

# %% [markdown]
# ---
# # Step 3: Test the Merge
# If we simply joined `primary_artist` to `clean_artist`, we would miss out on tracks where a Spotify artist was part of a group (or vice versa).
#
# **Our Strategy**:
# To properly measure our success, we will explode BOTH datasets on their artist lists just for the merge. This ensures if "Cardi B" is in a Spotify array, and "Cardi B" is in a Grammy array, the track and award will successfully link!

# %%
# Explode Spotify on artists
spotify_exploded = spotify_dedup.explode('artist_list')
spotify_exploded['join_artist'] = spotify_exploded['artist_list'].str.strip()

# Explode Grammys on artists
grammy_exploded = grammy_clean.explode('grammy_artist_list')
grammy_exploded['join_artist'] = grammy_exploded['grammy_artist_list']

# Execute Inner Join
merged_df = pd.merge(
    spotify_exploded, 
    grammy_exploded, 
    how='inner', 
    on='join_artist'
)

print(f"Spotify Exploded Shape: {spotify_exploded.shape}")
print(f"Grammy Exploded Shape: {grammy_exploded.shape}")
print("-" * 30)
print(f"Merged Dataset Shape (Total Matches): {merged_df.shape}")
print(f"Unique Spotify Tracks that matched a Grammy Award/Nomination: {merged_df['track_id'].nunique()}")

# Let's see some matched results
print("\nSample of Succesful Spotify-Grammy Matches:")
print(merged_df[['track_name', 'join_artist', 'category', 'year']].drop_duplicates().head(10))


# %%
merged_df.head(10)

