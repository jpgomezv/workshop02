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
print(f"Exact row duplicates: {spotify_df.duplicated().sum()}")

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
# 1. There are **0 exact row duplicates**, meaning every record has at least one difference.
# 2. However, there are over **24,000 duplicate track_ids**. 
# 3. As seen in the sample, the conflicts usually arise from `track_genre` and `popularity`. A song like "Better" appears multiple times because it belongs to different genres (e.g., 'chill' vs 'soul').
# 4. **Conceptual Duplicates**: 32,846 rows share the same `track_name` and `artists` but might have different `track_id` (different releases/albums).

# %% [markdown]
# ### Genre & Artist Profiling (Spotify)

# %%
# Unique genres
unique_genres = sorted(spotify_df['track_genre'].unique())
print(f"Total unique genres: {len(unique_genres)}")

# Identify non-musical or language-based categories
# We can look for specific language/national categories that might not represent 'genre' in a musical sense
non_musical_potential = ['german', 'french', 'iranian', 'spanish', 'swedish', 'turkish', 'indian', 'brazil']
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
# Visualizing distributions
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

sns.histplot(spotify_df['duration_ms'], bins=50, ax=axes[0, 0], kde=True, color='teal').set_title('Duration (ms) Distribution')
sns.histplot(spotify_df['danceability'], bins=50, ax=axes[0, 1], kde=True, color='orange').set_title('Danceability Distribution')
sns.histplot(spotify_df['energy'], bins=50, ax=axes[1, 0], kde=True, color='crimson').set_title('Energy Distribution')
sns.histplot(spotify_df['valence'], bins=50, ax=axes[1, 1], kde=True, color='purple').set_title('Valence Distribution')

plt.tight_layout()
plt.show()

# %% [markdown]
# **Insights on Distributions**:
# 1. **Duration**: Highly skewed with some extreme outliers. Converting to minutes and capping/handling outliers will be necessary.
# 2. **Danceability & Energy**: Show a relatively normal distribution with a slight left skew for energy (more high-energy tracks).
# 3. **Valence**: Bimodal/Uniform distribution. This represents the 'happiness' of a track.
# 4. **Categorization Potentials**:
#    - `valence` -> ['Sad', 'Neutral', 'Happy']
#    - `duration_ms` -> ['Short', 'Medium', 'Long']
#    - `popularity` -> ['Low', 'Mid', 'Viral']

# %% [markdown]
# ### Analysis of Audio Features Correlations

# %%
# Correlation Heatmap
plt.figure(figsize=(12, 8))
# Select only numeric columns
numeric_cols = spotify_df.select_dtypes(include=['float64', 'int64']).columns
# Exclude indexing columns if they exist
numeric_cols = [c for c in numeric_cols if c not in ['Unnamed: 0', 'key', 'mode']]

sns.heatmap(spotify_df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap of Audio Features')
plt.show()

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
# - `img`: ~28% missing. This is a URL to an image, might not be critically important for text analysis.
# - `workers`: ~45% missing. 
# - `artist`: ~38% missing. This is a huge problem. We need an `artist` column to potentially join or compare with the Spotify dataset.
# - `nominee`: 6 missing.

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
# Visualizing Grammy nominations over the years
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
print(yearly_counts.tail(10))

# %% [markdown]
# **Insight**: The dataset exhibits a severe temporal anomaly. From 1958 up to 2018, the dataset averages roughly 80 records per year. Suddenly, in 2019, it explodes to 433 records! 
# **Why this matters**: Spotify's dataset focuses heavily on modern tracks. The exponential increase in Grammy data precisely aligns with the modern Spotify era (~2019 releases), which strongly explains why our merge overlap is primarily skewed toward recent years.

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
# **Needed Transformation**: Simple string equivalence will fail. We will *must* employ **Fuzzy Matching (NLP)** or a strict dictionary mapping step during the transformation pipeline to consolidate these 638 chaotic variations into a clean, core list of major awards. 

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
# **Conclusion**: Just extracting from parentheses is not enough. To truly attribute artist credit, we will need **role-based filtering** logic (e.g., if we want performers, rejecting roles that explicitly say "engineer" or "mixer").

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
# 1. Drop `Unnamed: 0`
# 2. Drop the 1 row with NaN missing `track_name` / `artists`.
# 3. Handle identical `track_id`s that appear in multiple genres. Either aggregate genres into an array, or do a group-by and take the first genre to ensure 1 row per `track_id`.
#
# **Grammys Pipeline Needs:**
# 1. We must parse and impute the `artist` column aggressively:
#    - If category implies the artist is the nominee (like Best New Artist), copy `nominee` to `artist`.
#    - Else parse the `workers` column using RegEx `\(([^)]+)\)` to extract the performing artist's name (which heavily appears in parentheses in modern Grammy data).
# 2. Discard unneeded columns (like `img` and `published_at`) if they don't serve the analytical goal.

