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
# ### Duplicates Analysis (Spotify)

# %%
print(f"Exact row duplicates: {spotify_df.duplicated().sum()}")
print(f"Duplicate 'track_id' count: {spotify_df.duplicated(subset=['track_id']).sum()}")

# To understand WHY there are duplicate track_ids, let's look at a sample:
dupes = spotify_df[spotify_df.duplicated(subset=['track_id'], keep=False)].sort_values('track_id')
dupes.head(4)[['track_id', 'artists', 'track_name', 'track_genre']]

# %% [markdown]
# **Observation**: There are no exact row duplicates. However, there are 24,259 duplicated `track_id`s. When inspecting them, we realize that a single song (same `track_id`) appears multiple times because it's categorized under **multiple genres** (e.g., in the sample above, one song might be both 'chill' and 'soul'). We will need to decide whether to keep multiple rows per track or aggregate the genres into a list/string.

# %% [markdown]
# ### Statistical Breakdown (Spotify)

# %%
spotify_df.describe()

# %% [markdown]
# **Insights**:
# 1. The `Unnamed: 0` column is just the old DataFrame index saved to CSV. It ranges exactly from 0 to 113999. **Action**: We should drop this column.
# 2. Variables like `popularity` range from 0 to 100.
# 3. Audio features (`danceability`, `energy`, `valence`, etc.) are correctly bounded between 0 and 1, as expected from Spotify's API.
# 4. `duration_ms` is in milliseconds, we might want to convert this to minutes for better readability later.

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
# ### Investigating the Missing 'artist': Can we Impute?
# Let's look at rows where `artist` is missing, but other text columns (`nominee`, `workers`, `category`) are present.

# %%
missing_artists = grammys_df[grammys_df['artist'].isna()]
missing_artists[['category', 'nominee', 'workers']].head(10)

# %% [markdown]
# **Key Insights on Imputation**:
# 1. **Best New Artist**: The `artist` is actually stored inside the `nominee` column! (e.g., nominee: "Billie Eilish", artist: NaN).
# 2. **Song/Record of the Year**: The `nominee` is the title of the song (e.g., "Bad Guy"), and the `artist` column is NaN. However, the `workers` column contains the artist's name, often in parentheses or right before the word `songwriter` (e.g., "Billie Eilish O'Connell & Finneas O'Connell, songwriters (Billie Eilish)").
#
# **Action**: We will need a very surgical data cleaning step:
# - For some categories, map `nominee` to `artist`.
# - For others, parse strings in `workers` using Regex to extract the artist inside parentheses.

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

