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
# # Step 3: Semantically Correct Multi-Level Merge
#
# **The Problem with a naive artist-only join:**
# Joining on `join_artist` alone creates a Cartesian explosion. If an artist has 50 tracks and 5 Grammy 
# nominations, the join produces 250 rows — falsely linking every track to every award.
#
# **Our Multi-Level Strategy:**
# Grammy categories are heterogeneous. Some award songs, some award albums, some award people.
# We classify each Grammy record by its `award_level` and route it to the correct join column:
# 1. **Track-level** (Record Of The Year, Best ___ Performance, etc.) → join on `artist + track_name ≈ nominee`
# 2. **Album-level** (Album Of The Year, Best ___ Album, etc.) → join on `artist + album_name ≈ nominee`
# 3. **Artist-level** (Best New Artist, Producer Of The Year) → NOT merged to tracks. These belong in `dim_artist`.

# %% [markdown]
# ### 3.1 Classify Grammy Award Levels

# %%
def classify_award_level(category):
    cat_lower = category.lower()
    # Artist-level: nominee IS the artist (check first, most specific)
    if any(kw in cat_lower for kw in ['best new artist', 'producer of the year', 'songwriter of the year', 'remixer']):
        return 'artist_level'
    # Track-level: nominee is a song/recording name
    if any(kw in cat_lower for kw in ['record of the year', 'song of the year', 'performance', 'recording', ' song', 'video', 'remix', 'composition']):
        return 'track_level'
    # Album-level: nominee is an album name
    if 'album' in cat_lower:
        return 'album_level'
    return 'other'

grammy_clean['award_level'] = grammy_clean['category'].apply(classify_award_level)

print("Grammy Award Level Distribution:")
print(grammy_clean['award_level'].value_counts())
print(f"\nExample track-level: {grammy_clean[grammy_clean['award_level'] == 'track_level']['category'].unique()[:5]}")
print(f"Example album-level: {grammy_clean[grammy_clean['award_level'] == 'album_level']['category'].unique()[:5]}")

# %% [markdown]
# ### 3.2 Regex Name Cleaning for Matching
# Spotify track names often have suffixes like "(feat. X)", "[Deluxe]", or " - Remastered 2022".
# Grammy nominees are usually cleaner. We normalize both sides with regex.

# %%
def clean_name_for_matching(name):
    if pd.isna(name): return ''
    name = str(name).lower()
    name = re.sub(r'\(.*?\)', '', name)         # Remove parenthesized content: "(feat. X)"
    name = re.sub(r'\[.*?\]', '', name)         # Remove bracketed content: "[Deluxe]"
    name = re.sub(r'\s+[-–—]\s+.*$', '', name)  # Remove suffixes: " - Remastered 2022"
    name = re.sub(r'[^\w\s]', ' ', name)        # Replace special chars with spaces (handles hyphens, apostrophes)
    name = re.sub(r'\s+', ' ', name).strip()    # Normalize whitespace
    # SAFETY: If cleaning stripped everything (symbol-only names like '=', '÷', '+'),
    # return empty string. We'll filter these out before joining to prevent false matches.
    return name

spotify_dedup['clean_track'] = spotify_dedup['track_name'].apply(clean_name_for_matching)
spotify_dedup['clean_album'] = spotify_dedup['album_name'].apply(clean_name_for_matching)
grammy_clean['clean_nominee'] = grammy_clean['nominee'].apply(clean_name_for_matching)

# Diagnostic: How many names cleaned to empty?
empty_tracks = (spotify_dedup['clean_track'] == '').sum()
empty_albums = (spotify_dedup['clean_album'] == '').sum()
empty_nominees = (grammy_clean['clean_nominee'] == '').sum()
print(f"Names that cleaned to empty (excluded from join): tracks={empty_tracks}, albums={empty_albums}, nominees={empty_nominees}")

# Show some cleaning examples
print("\nSpotify Track Cleaning Examples:")
sample_tracks = spotify_dedup[spotify_dedup['track_name'].str.contains(r'[\(\-\[]', na=False)].head(5)
print(sample_tracks[['track_name', 'clean_track']].to_string(index=False))

print("\nGrammy Nominee Cleaning Examples:")
print(grammy_clean[['nominee', 'clean_nominee']].head(5).to_string(index=False))

# %% [markdown]
# ### 3.3 Explode & Lowercase Artist Keys
# We explode both datasets on their artist lists and lowercase the join key to ensure case-insensitive matching.

# %%
spotify_exp = spotify_dedup.explode('artist_list')
spotify_exp['join_artist'] = spotify_exp['artist_list'].str.strip().str.lower()

grammy_exp = grammy_clean.explode('grammy_artist_list')
grammy_exp['join_artist'] = grammy_exp['grammy_artist_list'].str.lower()

print(f"Spotify Exploded Shape: {spotify_exp.shape}")
print(f"Grammy Exploded Shape: {grammy_exp.shape}")

# %% [markdown]
# ### 3.4 Multi-Level Merge Execution
# We perform separate joins for track-level and album-level awards, then combine. Artist-level awards are
# stored separately for the `dim_artist` dimension table.

# %%
# --- Track-Level Merge: artist + clean track name ≈ clean nominee ---
# SAFETY: Filter out rows where cleaned names are empty to prevent false matches
# (e.g., symbol-only albums like '=', '÷' would clean to '' and match each other)
grammy_tracks = grammy_exp[(grammy_exp['award_level'] == 'track_level') & (grammy_exp['clean_nominee'] != '')]
spotify_for_tracks = spotify_exp[spotify_exp['clean_track'] != '']

merge_tracks = pd.merge(
    spotify_for_tracks, grammy_tracks,
    left_on=['join_artist', 'clean_track'],
    right_on=['join_artist', 'clean_nominee'],
    how='inner'
)

# --- Album-Level Merge: artist + clean album name ≈ clean nominee ---
grammy_albums = grammy_exp[(grammy_exp['award_level'] == 'album_level') & (grammy_exp['clean_nominee'] != '')]
spotify_for_albums = spotify_exp[spotify_exp['clean_album'] != '']

merge_albums = pd.merge(
    spotify_for_albums, grammy_albums,
    left_on=['join_artist', 'clean_album'],
    right_on=['join_artist', 'clean_nominee'],
    how='inner'
)

# --- Artist-Level: stored separately for dim_artist ---
grammy_artist_level = grammy_exp[grammy_exp['award_level'] == 'artist_level']

print(f"Track-level matches: {merge_tracks['track_id'].nunique()} unique Spotify tracks")
print(f"Album-level matches: {merge_albums['track_id'].nunique()} unique Spotify tracks")
print(f"Artist-level awards (for dim_artist, not merged to tracks): {grammy_artist_level.shape[0]} records")

# %%
# Combine track + album matches
grammy_cols = ['category', 'year', 'nominee', 'is_nominated', 'award_level']
merge_tracks_slim = merge_tracks[['track_id'] + grammy_cols].drop_duplicates()
merge_albums_slim = merge_albums[['track_id'] + grammy_cols].drop_duplicates()

all_grammy_matches = pd.concat([merge_tracks_slim, merge_albums_slim]).drop_duplicates()

print(f"\nCombined unique tracks with a Grammy association: {all_grammy_matches['track_id'].nunique()}")
print(f"Total Grammy-Track associations (rows): {all_grammy_matches.shape[0]}")

# %% [markdown]
# ### 3.5 Final LEFT JOIN (Preserve All Spotify Tracks)
# We use a LEFT join so that ALL Spotify tracks appear in the final dataset. Tracks without a Grammy match
# will have `has_grammy = False` and null Grammy columns — perfect for dashboard comparisons like
# "average popularity of Grammy-nominated tracks vs. non-nominated tracks".

# %%
spotify_final = spotify_dedup.merge(all_grammy_matches, on='track_id', how='left')

# Fill nulls for tracks that didn't match any Grammy
spotify_final['has_grammy'] = spotify_final['is_nominated'].notna()
spotify_final['is_nominated'] = spotify_final['is_nominated'].fillna(False)

print(f"Final dataset shape: {spotify_final.shape}")
print(f"Tracks WITH a Grammy association: {spotify_final[spotify_final['has_grammy']]['track_id'].nunique()}")
print(f"Tracks WITHOUT a Grammy association: {spotify_final[~spotify_final['has_grammy']]['track_id'].nunique()}")

# %%
# Sample of successful track-level matches
print("Sample Track-Level Matches:")
track_sample = merge_tracks[['track_name', 'join_artist', 'category', 'year', 'nominee']].drop_duplicates().head(10)
print(track_sample.to_string(index=False))

# %%
# Sample of successful album-level matches
print("\nSample Album-Level Matches:")
album_sample = merge_albums[['track_name', 'album_name', 'join_artist', 'category', 'year', 'nominee']].drop_duplicates().head(10)
print(album_sample.to_string(index=False))

# %% [markdown]
# ---
# # Step 4: Export Processed Data to CSV
# Export the final merged dataset and the clean Grammy data for the Load prototype.
# List columns are converted to comma-separated strings for clean flat CSV output.

# %%
spotify_export = spotify_final.copy()

# Convert list columns to comma-separated strings
for col in ['track_genre', 'macro_genre']:
    spotify_export[col] = spotify_export[col].apply(
        lambda x: ', '.join(x) if isinstance(x, list) else str(x)
    )

# Drop intermediate columns that were only needed for matching
drop_cols = ['artist_list', 'clean_track', 'clean_album']
spotify_export = spotify_export.drop(columns=[c for c in drop_cols if c in spotify_export.columns])

# Export
spotify_export.to_csv('../data/processed/spotify_final.csv', index=False)
grammy_clean.to_csv('../data/processed/grammy_clean.csv', index=False)

print(f"Exported spotify_final: {spotify_export.shape} -> data/processed/spotify_final.csv")
print(f"Exported grammy_clean: {grammy_clean.shape} -> data/processed/grammy_clean.csv")
print(f"\nColumns in spotify_final.csv:")
print(list(spotify_export.columns))

