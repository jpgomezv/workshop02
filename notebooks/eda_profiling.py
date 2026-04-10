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
# # Exploratory Data Analysis & Profiling
# This notebook deeply explores the Spotify dataset and the Grammy Awards data stored in PostgreSQL.

# %%
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from dotenv import load_dotenv

# Set display options to ensure we can see all columns and long texts
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)

# Load environment variables
load_dotenv("../.env")

# %% [markdown]
# ---
# # Part 1: Spotify Dataset EDA
# Let's start by exploring the raw Spotify dataset downloaded from the raw folder.

# %%
# Load Spotify data
spotify_df = pd.read_csv("../data/raw/spotify_dataset.csv")

# 1. Structural Overview
print(f"Spotify Dataset Shape: {spotify_df.shape}")
print("-" * 50)
spotify_df.info()

# %% [markdown]
# ### Missing Values Analysis (Spotify)

# %%
print("Missing values per column:")
spotify_nulls = spotify_df.isnull().sum()
print(spotify_nulls[spotify_nulls > 0])

# %% [markdown]
# **Observation**: `artists`, `album_name`, and `track_name` have exactly 1 missing value. Since this is just a single row out of 114,000, we could likely just drop this row during the cleaning phase without any loss of significance.

# %% [markdown]
# ### Deep Dive into Spotify Duplicates

# %%
# Exact row duplicates
print(f"Exact row duplicates (raw with index): {spotify_df.duplicated().sum()}")

# The raw dataset shows 0 because 'Unnamed: 0' acts as a unique row index.
# After dropping that artificial column, true duplicates surface:
spotify_no_idx = spotify_df.drop(columns=['Unnamed: 0'])
print(f"Exact row duplicates (after dropping Unnamed: 0): {spotify_no_idx.duplicated().sum()}")

# Conceptual duplicates: Same song, same artists, possibly different albums or versions
conceptual_dupes = spotify_df.duplicated(subset=['track_name', 'artists']).sum()
print(f"Conceptual duplicates (track_name + artists): {conceptual_dupes}")

# track_id duplicates analysis
# We know there are many duplicate track_ids. Let's see what varies.
track_id_dupe_counts = spotify_df.duplicated(subset=['track_id']).sum()
print(f"Total duplicate 'track_id' instances: {track_id_dupe_counts}")

track_id_dupes_sample = spotify_df[spotify_df.duplicated(subset=['track_id'], keep=False)].sort_values('track_id')
# Show a sample of records sharing the same track_id
print("\nSample of track_id duplicates showing variation in genre and popularity:")
track_id_dupes_sample.head(6)[['track_id', 'track_name', 'track_genre', 'popularity']]

# %% [markdown]
# **Observation on Duplicates**:
# 1. The raw dataset shows **0 exact row duplicates** because `Unnamed: 0` acts as a unique row index. However, after dropping that artificial column, **450 true exact duplicates** surface — rows that are identical across all meaningful columns.
# 2. There are over **24,000 duplicate track_ids**. 
# 3. As seen in the sample, the conflicts usually arise from `track_genre` and `popularity`. A song like "Better" appears multiple times because it belongs to different genres (e.g., 'chill' vs 'soul').
# 4. **Conceptual Duplicates**: 32,846 rows share the same `track_name` and `artists` but might have different `track_id` (different releases/albums).
#    *Action*: We must drop these Conceptual Duplicates by keeping the 'first' (highest popularity) record. However, this strict deduplication must be done **AFTER grouping by `track_id`**, otherwise we would accidentally lose the different genre classifications associated with those duplicated concepts.

# %% [markdown]
# ### Genre & Artist Profiling (Spotify)
# Spotify's dataset presents 114 specific subgenres. To simplify dimensional analysis, we will map these into 10-15 **Macro Genres** (e.g. Pop, Rock, Electronic).

# %%
# Unique genres
unique_genres = sorted(spotify_df['track_genre'].unique())
print(f"Total unique genres: {len(unique_genres)}")

# Identify non-musical or language-based categories
# We can look for specific language/national categories that might not represent 'genre' in a musical sense
non_musical_potential = ['german', 'french', 'iranian', 'spanish', 'swedish', 'turkish', 'indian', 'brazil', 'world-music', 'comedy']
found_non_musical = [g for g in unique_genres if g in non_musical_potential]
print(f"\nPotential non-musical (language/region-based) categories found: {found_non_musical}")

# Artist profiling: Multi-artist tracks
multi_artist_count = spotify_df['artists'].str.contains(';', na=False).sum()
print(f"\nRows with multiple artists (separated by ';'): {multi_artist_count}")
print(f"Percentage of multi-artist tracks: {(multi_artist_count / len(spotify_df)) * 100:.2f}%")

# Top 10 Genres by frequency
print("\nTop 10 Genres by track count:")
print(spotify_df['track_genre'].value_counts().head(10))

# %% [markdown]
# ### Distribution Analysis (Spotify)

# %%
# Descriptive Statistics
spotify_df.describe()

# %%
""" # Visualizing distributions
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

sns.histplot(spotify_df['duration_ms'], bins=50, ax=axes[0, 0], kde=True, color='teal').set_title('Duration (ms) Distribution')
sns.histplot(spotify_df['danceability'], bins=50, ax=axes[0, 1], kde=True, color='orange').set_title('Danceability Distribution')
sns.histplot(spotify_df['energy'], bins=50, ax=axes[1, 0], kde=True, color='crimson').set_title('Energy Distribution')
sns.histplot(spotify_df['valence'], bins=50, ax=axes[1, 1], kde=True, color='purple').set_title('Valence Distribution')

plt.tight_layout()
plt.show() """

# %% [markdown]
# **Insights on Distributions**:
# 1. **Duration**: Highly skewed with some extreme outliers. Converting to minutes (`duration_min`) and capping/handling outliers will be necessary.
# 2. **Danceability & Energy**: Show a relatively normal distribution with a slight left skew for energy (more high-energy tracks).
# 3. **Valence**: Bimodal/Uniform distribution. This represents the 'happiness' of a track.
# 4. **Categorization Potentials**:
#    - `valence` -> `emotion` classification
#    - `popularity` -> `popularity_cat` ('low', 'medium', 'high')
# 5. **Music Theory Feature Engineering**:
#    - `mode` -> Map to 'Minor' / 'Major'.
#    - `key` -> Map to Standard Pitch Classes ('C', 'C♯/D♭', etc).
#    - `explicit` -> Map Boolean to 'Yes' / 'No'.

# %% [markdown]
# ### Analysis of Audio Features Correlations

# %%
""" # Correlation Heatmap
plt.figure(figsize=(12, 8))
# Select only numeric columns
numeric_cols = spotify_df.select_dtypes(include=['float64', 'int64']).columns
# Exclude indexing columns if they exist
numeric_cols = [c for c in numeric_cols if c not in ['Unnamed: 0', 'key', 'mode']]

sns.heatmap(spotify_df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap of Audio Features')
plt.show() """

# %% [markdown]
# **Insight**: `loudness` and `energy` are highly correlated (0.76), which makes sense. `acousticness` has a strong negative correlation with `energy` (-0.73).

# %% [markdown]
# ---
# # Part 2: Grammy Awards Dataset EDA
# Now, let's connect to PostgreSQL and extract the Grammy awards data.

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
grammys_df = pd.read_sql_table("grammys", engine, schema="staging")

# 1. Structural Overview
print(f"Grammy Dataset Shape: {grammys_df.shape}")
print("-" * 50)
grammys_df.info()

# %% [markdown]
# ### Missing Values Analysis (Grammys)
# This dataset presents significant issues with nulls.

# %%
print("Missing values per column:")
grammy_nulls = grammys_df.isnull().sum()
print(grammy_nulls[grammy_nulls > 0])
print("\nPercentage of missing values:")
print((grammy_nulls[grammy_nulls > 0] / len(grammys_df)) * 100)

# %% [markdown]
# **Observation**:
# - `img`: ~28% missing. `published_at`, `updated_at` and `img` are not critically important for text analysis and should be dropped during basic cleanup.
# - `nominee`: 6 missing. We can safely drop these rows.
# - `workers`: ~45% missing. 
# - `artist`: ~38% missing. This is a huge problem. We need an `artist` column to potentially join or compare with the Spotify dataset.

# %% [markdown]
# ### 'Winner' Column Analysis

# %%
print("Value Counts for 'winner' column:")
print(grammys_df['winner'].value_counts(dropna=False))

# %% [markdown]
# **Observation**: 100% of the 4,810 records are `True`. The column name `winner` is highly misleading. It does not act as a win/loss indicator; instead, it acts strictly as an `is_nominated` flag. Every record in this dataset represents a Grammy nomination or winner. There are no "losers" recorded here.

# %% [markdown]
# ### Temporal Trend Analysis (The 2019 Spike)

# %%
""" # Visualizing Grammy nominations over the years
plt.figure(figsize=(14, 6))
yearly_counts = grammys_df['year'].value_counts().sort_index()

sns.lineplot(x=yearly_counts.index, y=yearly_counts.values, marker="o", color="gold")
plt.title('Number of Grammy Records per Year Data')
plt.xlabel('Year')
plt.ylabel('Count of Records')
plt.grid(True, linestyle='--', alpha=0.6)
plt.axvline(x=2019, color='red', linestyle='--', label='2019 Spike')
plt.legend()
plt.show()

# Show the raw numbers at the tail
print("Grammy counts for the last 10 years in the dataset:")
print(yearly_counts.tail(10)) """

# %% [markdown]
# **Insight**: The dataset exhibits a severe temporal anomaly. From 1958 up to 2018, the dataset averages roughly 80 records per year. Suddenly, in 2019, it explodes to 433 records! 
# **Why this matters**: Spotify's dataset focuses heavily on modern tracks. The exponential increase in Grammy data precisely aligns with the modern Spotify era (~2019 releases), which strongly explains why our merge overlap is primarily skewed toward recent years.

# %% [markdown]
# ### Grammy Year Coverage vs. Spotify
# Before we attempt a merge, let's quantify how much Grammy data falls within the "Spotify era".

# %%
grammy_post_2000 = grammys_df[grammys_df['year'] >= 2000].shape[0]
grammy_post_2010 = grammys_df[grammys_df['year'] >= 2010].shape[0]
total_grammy = grammys_df.shape[0]

print(f"Grammy records post-2000: {grammy_post_2000} ({grammy_post_2000/total_grammy*100:.1f}%)")
print(f"Grammy records post-2010: {grammy_post_2010} ({grammy_post_2010/total_grammy*100:.1f}%)")
print(f"Grammy records pre-2000 (historical): {total_grammy - grammy_post_2000} ({(total_grammy - grammy_post_2000)/total_grammy*100:.1f}%)")

# %% [markdown]
# **Observation**: A significant portion of the Grammy dataset comes from the modern era that overlaps with Spotify's catalog. However, historical records (pre-2000) still represent a meaningful chunk. We will keep all historical data as it adds value for temporal trending in our Data Warehouse, even though those records won't match with the modern-focused Spotify dataset.

# %% [markdown]
# ### Category Chaos Analysis

# %%
# Find variations of specific categories
prod_cats = [c for c in grammys_df['category'].dropna().unique() if 'Producer Of The Year' in c]
bna_cats = [c for c in grammys_df['category'].dropna().unique() if 'Best New Artist' in c]

print("Variations of 'Producer Of The Year':")
for c in sorted(prod_cats): print(f"- {c}")

print("\nVariations of 'Best New Artist':")
for c in sorted(bna_cats): print(f"- {c}")

# %% [markdown]
# **Observation**: The dataset boasts an astonishing 638 unique categories, but this is massively inflated due to historical naming variations. For example, "Best New Artist" is identical conceptually to "Best New Artist Of 1964". 
#
# **Needed Transformation**: Simple string equivalence will fail. We will employ a **Hybrid approach**: Strict dictionary mapping for the 'Big Four' core categories to ensure 100% accuracy, and **Fuzzy Matching (NLP)** using an official ~80-item core list with a 90% threshold for the rest.

# %% [markdown]
# ### 'Workers' Column String Profiling

# %%
import collections

roles = []
for worker_str in grammys_df['workers'].dropna():
    parts = worker_str.split(',')
    for part in parts[1:]: # Roles typically appear after the first comma
        role_part = part.split('(')[0].strip() # Look before any parenthesis
        for sub_role in role_part.split('&'):
            clean_role = sub_role.strip().lower()
            if clean_role:
                roles.append(clean_role)

role_counts = collections.Counter(roles)
print("Top 10 Most Frequent Roles in 'Workers':")
for role, count in role_counts.most_common(10):
    print(f"- {role}: {count}")

# %% [markdown]
# **Observation**: The `workers` column is deeply unstructured. While we previously thought simple parenthesis extraction would work, we are finding diverse multi-roles: `engineers/mixers`, `producer`, `songwriters`, `arranger`. 
#
# **Conclusion**: Just extracting from parentheses is not enough. To truly attribute artist credit, we will need **role-based filtering** logic (e.g., keeping 'soloists'/ 'conductors' and rejecting 'engineers'). We will apply a two-step regex flow: **First**, check for parenthesized names which typically contain the **stage name** (e.g., "(Billie Eilish)"). **Then**, if no parentheses are found, fallback to comma-based "Name, role" pattern matching.

# %% [markdown]
# ### Duplicates Analysis (Grammys)

# %%
# Let's check for duplicates, ignoring timestamps
cols_to_check = ['year', 'category', 'nominee', 'workers']
print(f"Duplicates ignoring timestamps: {grammys_df.duplicated(subset=cols_to_check).sum()}")

# %% [markdown]
# **Observation**: No immediate duplicate issues based on the core information (year, category, nominee).

# %% [markdown]
# ### Statistical & Temporal Breakdown (Grammys)

# %%
grammys_df.describe(include='all')

# %% [markdown]
# **Insights**:
# - The dataset spans from `year` 1958 to 2019. This means when we join with Spotify data, we must consider that Spotify data might be focused on newer releases.
# - There are 638 unique `category` types. That's a lot of granularity. We might want to filter down to "General Field" categories (e.g., Album of the Year, Song of the Year, Best New Artist, Record of the Year) depending on our end goal.


# %% [markdown]
# ---
# # Part 3: Cross-Dataset Join Viability (Preliminary Check)

# %%
# We split Spotify artists by ; and take the primary one
spotify_artists_cleaned = spotify_df['artists'].dropna().str.split(';').str[0].str.strip().unique()

# Get names from Grammys
grammy_nominees = grammys_df['nominee'].dropna().str.strip().unique()
grammy_artists = grammys_df['artist'].dropna().str.strip().unique()

# Check overlap
direct_nominee_overlap = set(spotify_artists_cleaned).intersection(set(grammy_nominees))
direct_artist_overlap = set(spotify_artists_cleaned).intersection(set(grammy_artists))

# Broad check in workers: How many spotify artists' names appear anywhere in the workers strings?
# (This is a broader check to see potential hidden matches)
workers_series = grammys_df['workers'].dropna().unique()
workers_text = " ".join(workers_series)
worker_matches = [artist for artist in spotify_artists_cleaned if artist in workers_text]

print(f"Spotify unique primary artists: {len(spotify_artists_cleaned)}")
print(f"Matches in Grammy Nominees: {len(direct_nominee_overlap)}")
print(f"Matches in Grammy Artist Column: {len(direct_artist_overlap)}")
print(f"Broad matches found in Workers string: {len(worker_matches)}")

# Combined unique matches
total_matches = set(direct_nominee_overlap).union(set(direct_artist_overlap)).union(set(worker_matches))
print(f"Total unique artist matches (preliminary): {len(total_matches)}")

# %% [markdown]
# **Observation on Join**: 
# - We found a total of **933** unique artist names that overlap between datasets using simple string matching.
# - The direct match with the Grammy `artist` column is ~433, but searching inside the `workers` column reveals nearly 700 potential matches. 
# - This proves that a join is viable, but we will need **surgical cleaning** of the Grammy text fields to extract and normalize these names properly.

# %% [markdown]
# ---
# # Final Conclusions to guide Transformation
#
# **Spotify Pipeline Needs:**
# 1. **Exact Deduplication**: Drop `Unnamed: 0`, drop null rows, and run `drop_duplicates()` immediately (450 exact duplicates).
# 2. **Macro Genre Mapping**: Map all 114 subgenres into 12 dimensional Macro Genres (no genre should fall to 'other' for musical categories).
# 3. **Smart Aggregation**: Group by `track_id` to aggregate both `track_genre` and `macro_genre` arrays, selecting max `popularity`.
# 4. **Conceptual Deduplication**: AFTER grouping, drop conceptual duplicates (`track_name` + `artists`) retaining the highest popularity record.
# 5. **Feature Engineering**: Map music theory variables (mode, key, explicit) to clean categorical strings.
#
# **Grammys Pipeline Needs:**
# 1. **Basic Cleanup**: Drop unneeded columns (`img`, `updated_at`, `published_at`), drop null nominees, rename `winner` to `is_nominated`, and clean up '(Various Artists)'.
# 2. **Category Normalization (NLP)**: Compress 638 categories into ~80 official lists using difflib fuzzy matching.
# 3. **Smart Extraction**: Aggressively parse and impute the `artist` column:
#    - If the normalized Category matches 'Best New Artist', 'Producer Of The Year', or 'Remixer', we assume `nominee` = `artist`.
#    - Else, parse the `workers` column using a combination of strictly comma-based pattern matching (extrapolating the role next to the comma) and parenthesis RegEx `\(([^)]+)\)`, protecting 'soloist' / 'conductor' and dropping 'engineer' / 'producer'.

