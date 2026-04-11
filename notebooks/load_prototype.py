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
# # Load Prototype: Star Schema & Google Drive Upload
# This notebook takes the processed flat CSV from `transform_prototype`, splits it
# into a **denormalized Star Schema** (4 dimensions + 1 fact table), loads it into
# PostgreSQL, and uploads the flat CSV to Google Drive via the API.
#
# ## Star Schema Design
# | Table | Type | Description |
# |---|---|---|
# | `dim_track` | Dimension | Track identification (name, album, duration, genre) |
# | `dim_artist` | Dimension | Unique artist names with surrogate keys |
# | `dim_profile` | Junk Dimension | Categorical profile (macro_genre, emotion, key, mode) |
# | `dim_grammy` | Dimension | Grammy nominations + dummy row (id=0) for non-Grammy tracks |
# | `fact_track_metrics` | Fact | FKs to all dimensions + numerical audio measures |
#
# **Grain**: One row per **Track × Artist × Grammy** combination.

# %%
import os
import sys
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Enforce UTF-8 for Windows console printing
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

load_dotenv('../.env')

# %% [markdown]
# ---
# ## Part 1: Read Processed Data

# %%
df = pd.read_csv('../data/processed/spotify_final.csv')
df_grammy_clean = pd.read_csv('../data/processed/grammy_clean.csv')

# Fix boolean columns that pandas may read as strings from CSV
bool_cols = ['is_loud', 'is_live', 'has_grammy', 'is_nominated', 'explicit']
for col in bool_cols:
    if col in df.columns and df[col].dtype == 'object':
        df[col] = df[col].map({'True': True, 'False': False})

if 'is_nominated' in df_grammy_clean.columns and df_grammy_clean['is_nominated'].dtype == 'object':
    df_grammy_clean['is_nominated'] = df_grammy_clean['is_nominated'].map({'True': True, 'False': False})

print(f"Loaded spotify_final: {df.shape}")
print(f"Unique tracks: {df['track_id'].nunique()}")
print(f"Sample columns: {list(df.columns[:5])}...")

print(f"\nLoaded grammy_clean: {df_grammy_clean.shape}")

# %% [markdown]
# ---
# ## Part 2: Prepare the Grain
# The grain of our fact table is: **One row per Track–Artist–Grammy combination**.
#
# We explode the `artists` column (semicolon-separated) so each artist gets their own row.
# This is necessary so the BI tool can filter/group by individual artist.

# %%
# Explode artists: "Sam Smith;Kim Petras" → two rows
df['_artist_split'] = df['artists'].str.split(';')
df_grain = df.explode('_artist_split')
df_grain['join_artist'] = df_grain['_artist_split'].str.strip().str.lower()
df_grain = df_grain.drop(columns=['_artist_split'])

print(f"After exploding artists: {df_grain.shape}")
print(f"Unique tracks: {df_grain['track_id'].nunique()}")
print(f"Unique artists: {df_grain['join_artist'].nunique()}")

# %% [markdown]
# ---
# ## Part 3: Build Dimension Tables

# %% [markdown]
# ### 3.1 dim_track
# Natural key: Spotify's original `track_id` (string).
# Contains track identification and descriptive attributes.

# %%
dim_track = df_grain[[
    'track_id', 'track_name', 'album_name', 'duration_min', 'explicit_str', 'track_genre'
]].drop_duplicates(subset='track_id').reset_index(drop=True)

print(f"dim_track: {dim_track.shape}")
dim_track.head()

# %% [markdown]
# ### 3.2 dim_artist
# Surrogate key: auto-incremented `artist_id`.
# One row per unique lowercased artist name.

# %%
dim_artist = df_grain[['join_artist']].drop_duplicates().reset_index(drop=True)
dim_artist.insert(0, 'artist_id', range(1, len(dim_artist) + 1))

print(f"dim_artist: {dim_artist.shape}")
dim_artist.head()

# %% [markdown]
# ### 3.3 dim_profile (Junk Dimension)
# Combines low-cardinality categorical attributes into a single dimension.
# Surrogate key: auto-incremented `profile_id`.
#
# This lets the BI tool filter by "all sad minor-key tracks in Pop" without
# needing a separate dimension for each attribute.

# %%
profile_cols = ['macro_genre', 'emotion', 'key_name', 'mode_name', 'is_loud', 'is_live']
dim_profile = df_grain[profile_cols].drop_duplicates().reset_index(drop=True)
dim_profile.insert(0, 'profile_id', range(1, len(dim_profile) + 1))

print(f"dim_profile: {dim_profile.shape} unique profile combinations")
dim_profile.head()

# %% [markdown]
# ### 3.4 dim_grammy
# Surrogate key: auto-incremented `grammy_id`.
# Built from the FULL `grammy_clean` dataset to preserve historical (pre-2000) Grammys.
# Includes a **dummy row** at `grammy_id = 0` for the ~80K tracks that have no Grammy.
# This avoids NULL foreign keys in the fact table — the BI tool can simply filter
# `grammy_id != 0` to show only Grammy-associated tracks.

# %%
grammy_source = df_grammy_clean[
    ['year', 'category', 'nominee', 'award_level', 'is_nominated']
].copy()
grammy_source['year'] = grammy_source['year'].astype(int)

dim_grammy = grammy_source.drop_duplicates().reset_index(drop=True)
dim_grammy.insert(0, 'grammy_id', range(1, len(dim_grammy) + 1))

# Insert dummy row for non-Grammy tracks
dummy_row = pd.DataFrame({
    'grammy_id': [0],
    'year': [0],
    'category': ['No Grammy'],
    'nominee': ['N/A'],
    'award_level': ['none'],
    'is_nominated': [False]
})
dim_grammy = pd.concat([dummy_row, dim_grammy], ignore_index=True)

print(f"dim_grammy: {dim_grammy.shape} ({dim_grammy.shape[0] - 1} real + 1 dummy)")
dim_grammy.head()

# %% [markdown]
# ---
# ## Part 4: Build the Fact Table
# Map each row to its dimension surrogate keys, then select only the FK columns
# and numerical measures.

# %%
# --- Step 1: Map artist_id ---
df_fact = df_grain.merge(dim_artist, on='join_artist', how='left')
print(f"After artist mapping: {df_fact.shape}")

# --- Step 2: Map profile_id ---
df_fact = df_fact.merge(dim_profile, on=profile_cols, how='left')
print(f"After profile mapping: {df_fact.shape}")

# --- Step 3: Map grammy_id ---
# Grammy tracks: merge on Grammy attributes to get their grammy_id
# Non-Grammy tracks: assign grammy_id = 0
grammy_key_cols = ['year', 'category', 'nominee', 'award_level', 'is_nominated']

mask_grammy = df_fact['has_grammy'] == True
df_grammy_part = df_fact[mask_grammy].copy()
df_no_grammy_part = df_fact[~mask_grammy].copy()

# Prepare Grammy lookup (exclude dummy row)
grammy_lookup = dim_grammy[dim_grammy['grammy_id'] != 0].copy()

# Match Grammy rows to their grammy_id
df_grammy_part['year'] = df_grammy_part['year'].astype(int)
df_grammy_part = df_grammy_part.merge(grammy_lookup, on=grammy_key_cols, how='left')

# Assign dummy grammy_id to non-Grammy rows
df_no_grammy_part['grammy_id'] = 0

# Recombine
df_fact = pd.concat([df_grammy_part, df_no_grammy_part], ignore_index=True)
print(f"After grammy mapping: {df_fact.shape}")

# %%
# --- Step 4: Select fact columns ---
fk_cols = ['track_id', 'artist_id', 'profile_id', 'grammy_id']
measure_cols = [
    'popularity', 'danceability', 'energy', 'valence', 'tempo',
    'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness'
]

fact_track_metrics = df_fact[fk_cols + measure_cols].copy()

# Ensure FK types are clean integers
fact_track_metrics['artist_id'] = fact_track_metrics['artist_id'].astype(int)
fact_track_metrics['profile_id'] = fact_track_metrics['profile_id'].astype(int)
fact_track_metrics['grammy_id'] = fact_track_metrics['grammy_id'].astype(int)

print(f"\nfact_track_metrics: {fact_track_metrics.shape}")
print(f"  Grammy rows (grammy_id > 0): {(fact_track_metrics['grammy_id'] > 0).sum()}")
print(f"  Non-Grammy rows (grammy_id = 0): {(fact_track_metrics['grammy_id'] == 0).sum()}")
print(f"  Null FKs: artist_id={fact_track_metrics['artist_id'].isna().sum()}, "
      f"profile_id={fact_track_metrics['profile_id'].isna().sum()}, "
      f"grammy_id={fact_track_metrics['grammy_id'].isna().sum()}")

fact_track_metrics.head()

# %% [markdown]
# ---
# ## Part 5: Verify the Star Schema (Quick Sanity Checks)

# %%
print("=== STAR SCHEMA SUMMARY ===")
print(f"{'Table':<25} {'Rows':>8}  {'Columns':>8}")
print("-" * 45)
for name, table in [
    ('dim_track', dim_track),
    ('dim_artist', dim_artist),
    ('dim_profile', dim_profile),
    ('dim_grammy', dim_grammy),
    ('fact_track_metrics', fact_track_metrics)
]:
    print(f"{name:<25} {table.shape[0]:>8,}  {table.shape[1]:>8}")

# FK integrity check: every FK in fact should exist in its dimension
print("\n=== FK INTEGRITY CHECKS ===")
orphan_tracks = set(fact_track_metrics['track_id']) - set(dim_track['track_id'])
orphan_artists = set(fact_track_metrics['artist_id']) - set(dim_artist['artist_id'])
orphan_profiles = set(fact_track_metrics['profile_id']) - set(dim_profile['profile_id'])
orphan_grammys = set(fact_track_metrics['grammy_id']) - set(dim_grammy['grammy_id'])

print(f"Orphan track_ids:   {len(orphan_tracks)} {'✓' if len(orphan_tracks) == 0 else '✗ BROKEN'}")
print(f"Orphan artist_ids:  {len(orphan_artists)} {'✓' if len(orphan_artists) == 0 else '✗ BROKEN'}")
print(f"Orphan profile_ids: {len(orphan_profiles)} {'✓' if len(orphan_profiles) == 0 else '✗ BROKEN'}")
print(f"Orphan grammy_ids:  {len(orphan_grammys)} {'✓' if len(orphan_grammys) == 0 else '✗ BROKEN'}")

# %% [markdown]
# ---
# ## Part 6: Load Star Schema into PostgreSQL
# We create a `data_warehouse` schema and load all tables using SQLAlchemy's `.to_sql()`.
# Dimensions are loaded first (no FK dependencies), then the fact table.

# %%
# Build connection string from .env
USER = os.getenv("POSTGRES_USER")
PASSWORD = os.getenv("POSTGRES_PASSWORD")
HOST = os.getenv("POSTGRES_HOST")
PORT = os.getenv("POSTGRES_PORT")
DB = os.getenv("POSTGRES_DB")
DATABASE_URL = f"postgresql+psycopg2://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}"

try:
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        # Drop the entire schema with CASCADE to remove all tables and their strict Foreign Key 
        # constraints. This prevents the "DependentObjectsStillExist" error when Pandas tries 
        # to drop and replace dimension tables that the fact table depends on.
        conn.execute(text("DROP SCHEMA IF EXISTS data_warehouse CASCADE"))
        conn.execute(text("CREATE SCHEMA data_warehouse"))
        conn.commit()
    print(f"Connected to PostgreSQL at {HOST}:{PORT}/{DB}")
    print("Schema 'data_warehouse' ready (freshly recreated).")
except Exception as e:
    print(f"Could not connect to PostgreSQL: {e}")
    print("Make sure your Docker containers are running: docker-compose up -d")
    engine = None

# %%
if engine is not None:
    schema = 'data_warehouse'

    # Load dimensions first (order doesn't matter since we don't enforce FKs in .to_sql)
    tables_to_load = [
        ('dim_track', dim_track),
        ('dim_artist', dim_artist),
        ('dim_profile', dim_profile),
        ('dim_grammy', dim_grammy),
        ('fact_track_metrics', fact_track_metrics),
    ]

    for table_name, table_df in tables_to_load:
        table_df.to_sql(
            table_name,
            engine,
            schema=schema,
            if_exists='replace',  # Overwrite on re-run (prototype behavior)
            index=False
        )
        print(f"  Loaded {table_name}: {table_df.shape[0]:,} rows")

    print(f"\nAll tables loaded into schema '{schema}'.")
    
    # --- Step 6.2: Add Primary & Foreign Key Constraints ---
    # Since .to_sql() with 'replace' drops tables, we must re-apply constraints manually.
    print("\nApplying database constraints (PKs and FKs)...")
    with engine.connect() as conn:
        # Add Primary Keys
        conn.execute(text(f"ALTER TABLE {schema}.dim_track ADD PRIMARY KEY (track_id)"))
        conn.execute(text(f"ALTER TABLE {schema}.dim_artist ADD PRIMARY KEY (artist_id)"))
        conn.execute(text(f"ALTER TABLE {schema}.dim_profile ADD PRIMARY KEY (profile_id)"))
        conn.execute(text(f"ALTER TABLE {schema}.dim_grammy ADD PRIMARY KEY (grammy_id)"))
        
        # Add Foreign Keys
        conn.execute(text(f"""
            ALTER TABLE {schema}.fact_track_metrics 
            ADD CONSTRAINT fk_track FOREIGN KEY (track_id) REFERENCES {schema}.dim_track (track_id),
            ADD CONSTRAINT fk_artist FOREIGN KEY (artist_id) REFERENCES {schema}.dim_artist (artist_id),
            ADD CONSTRAINT fk_profile FOREIGN KEY (profile_id) REFERENCES {schema}.dim_profile (profile_id),
            ADD CONSTRAINT fk_grammy FOREIGN KEY (grammy_id) REFERENCES {schema}.dim_grammy (grammy_id)
        """))
        conn.commit()
    print("  Constraints successfully applied.")
else:
    print("Skipping PostgreSQL load (no connection).")

# %% [markdown]
# ### Verify the Load

# %%
if engine is not None:
    print("=== POSTGRESQL VERIFICATION ===")
    with engine.connect() as conn:
        for table_name, _ in tables_to_load:
            result = conn.execute(text(f"SELECT COUNT(*) FROM data_warehouse.{table_name}"))
            count = result.scalar()
            print(f"  {table_name}: {count:,} rows in PostgreSQL")

        # Quick join test: get a Grammy-nominated track with its artist and category
        query = text("""
            SELECT f.track_id, t.track_name, a.join_artist, g.category, g.year,
                   f.popularity, f.danceability
            FROM data_warehouse.fact_track_metrics f
            JOIN data_warehouse.dim_track t ON f.track_id = t.track_id
            JOIN data_warehouse.dim_artist a ON f.artist_id = a.artist_id
            JOIN data_warehouse.dim_grammy g ON f.grammy_id = g.grammy_id
            WHERE g.grammy_id != 0
            LIMIT 5
        """)
        result = conn.execute(query)
        sample = pd.DataFrame(result.fetchall(), columns=result.keys())
        print("\nSample JOIN query (Grammy tracks with artist and category):")
        print(sample.to_string(index=False))
else:
    print("Skipping verification (no connection).")

# %% [markdown]
# ---
# ## Part 7: Upload Flat CSV to Google Drive
# We upload the flat `spotify_final.csv` to Google Drive using a Service Account.
#
# ### Prerequisites (one-time setup to bypass Workspace Storage Quotas):
# 1. Go to [Google Cloud Console](https://console.cloud.google.com/) → Create/select a project.
# 2. Enable the **Google Drive API** (APIs & Services → Library → "Google Drive API" → Enable).
# 3. Create a **Service Account** (IAM & Admin → Service Accounts → Create).
# 4. Download the **JSON key** (Service Account → Keys → Add Key → JSON).
# 5. Save it as `credentials.json` in the project root (`workshop02/credentials.json`).
# 6. Add `credentials.json` to `.gitignore` (**never commit credentials!**).
# 7. Upload a blank CSV file to your Google Drive and **share it** with the service account email
#    (found in `credentials.json` under `client_email`) — give it **Editor** access. This allows the 
#    service account to update your file, bypassing the 0-byte quota restriction for Service Accounts.
# 8. Copy the **File ID** from the file's URL: `drive.google.com/file/d/XXXXXXXXX/view`
# 9. Add to `.env`: `GOOGLE_DRIVE_FILE_ID=XXXXXXXXX`

# %%
CREDENTIALS_FILE = '../credentials.json'
CSV_PATH = '../data/processed/spotify_final.csv'
FILE_ID = os.getenv('GOOGLE_DRIVE_FILE_ID')

if os.path.exists(CREDENTIALS_FILE) and FILE_ID:
    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    # Authenticate with service account
    SCOPES = ['https://www.googleapis.com/auth/drive']
    creds = service_account.Credentials.from_service_account_file(
        CREDENTIALS_FILE, scopes=SCOPES
    )
    service = build('drive', 'v3', credentials=creds)

    # Upload the CSV
    media = MediaFileUpload(CSV_PATH, mimetype='text/csv')

    # To bypass Google Workspace Service Account quota limits, we UPDATE an existing file 
    # that is owned by the user, rather than creating a new file owned by the Service Account.
    print(f"Updating file {FILE_ID} on Google Drive...")
    
    try:
        updated = service.files().update(
            fileId=FILE_ID,
            media_body=media
        ).execute()
        print(f"Successfully updated file on Google Drive (ID: {FILE_ID})")
        print(f"File size: {os.path.getsize(CSV_PATH) / (1024*1024):.1f} MB")
        print("Check your Google Drive to confirm the upload.")
    except Exception as e:
        print(f"Error updating file to Google Drive: {e}")
        print("Ensure that the Service Account email has Editor access to this specific file.")

elif not os.path.exists(CREDENTIALS_FILE):
    print("Google Drive upload skipped: credentials.json not found.")
    print("Follow the setup guide above to create a service account and download the key.")
    print(f"Expected path: {os.path.abspath(CREDENTIALS_FILE)}")
else:
    print("Google Drive upload skipped: GOOGLE_DRIVE_FILE_ID not set in .env")
    print("Add this line to your .env file:")
    print("  GOOGLE_DRIVE_FILE_ID=your_file_id_here")

