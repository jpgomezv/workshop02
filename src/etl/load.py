import os
import logging
import pandas as pd
from sqlalchemy import text
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from src.database.connection import get_engine
from src.etl.config import get_credentials_path

logger = logging.getLogger(__name__)

def load_to_postgres(spotify_final_path: str, grammy_clean_path: str):
    """
    Creates the DDM (Star Schema), drops/creates the schema, and loads the data into PostgreSQL.
    """
    logger.info("Starting PostgreSQL load process (Building Star Schema)...")
    df = pd.read_csv(spotify_final_path)
    df_grammy_clean = pd.read_csv(grammy_clean_path)
    
    # ...
    
    bool_cols = ['is_loud', 'is_live', 'has_grammy', 'is_nominated', 'explicit_str']
    if 'explicit' in df.columns:
        df['explicit'] = df['explicit'].map({'Yes': True, 'No': False, True: True, False: False, 'True': True, 'False': False})
    
    for col in bool_cols:
        if col in df.columns and df[col].dtype == 'object':
            df[col] = df[col].map({'True': True, 'False': False, 'Yes': True, 'No': False})
            
    if 'is_nominated' in df_grammy_clean.columns and df_grammy_clean['is_nominated'].dtype == 'object':
        df_grammy_clean['is_nominated'] = df_grammy_clean['is_nominated'].map({'True': True, 'False': False})
        
    logger.info("Exploding primary artists for normalized grain...")
    df['_artist_split'] = df['artists'].astype(str).str.split(';')
    df_grain = df.explode('_artist_split')
    df_grain['join_artist'] = df_grain['_artist_split'].str.strip().str.lower()
    df_grain = df_grain.drop(columns=['_artist_split'])
    
    dim_track = df_grain[['track_id', 'track_name', 'album_name', 'duration_min', 'explicit_str', 'track_genre']].drop_duplicates(subset='track_id').reset_index(drop=True)
    
    dim_artist = df_grain[['join_artist']].drop_duplicates().reset_index(drop=True)
    dim_artist.insert(0, 'artist_id', range(1, len(dim_artist) + 1))
    
    profile_cols = ['macro_genre', 'emotion', 'key_name', 'mode_name', 'is_loud', 'is_live']
    dim_profile = df_grain[profile_cols].drop_duplicates().reset_index(drop=True)
    dim_profile.insert(0, 'profile_id', range(1, len(dim_profile) + 1))
    
    grammy_source = df_grammy_clean[['year', 'category', 'nominee', 'award_level', 'is_nominated']].copy()
    grammy_source['year'] = grammy_source['year'].astype(int)
    dim_grammy = grammy_source.drop_duplicates().reset_index(drop=True)
    dim_grammy.insert(0, 'grammy_id', range(1, len(dim_grammy) + 1))
    
    dummy_row = pd.DataFrame({
        'grammy_id': [0], 'year': [0], 'category': ['No Grammy'], 'nominee': ['N/A'],
        'award_level': ['none'], 'is_nominated': [False]
    })
    dim_grammy = pd.concat([dummy_row, dim_grammy], ignore_index=True)
    
    logger.info("Mapping dimension surrogate keys to fact table...")
    df_fact = df_grain.merge(dim_artist, on='join_artist', how='left')
    df_fact = df_fact.merge(dim_profile, on=profile_cols, how='left')
    
    grammy_key_cols = ['year', 'category', 'nominee', 'award_level', 'is_nominated']
    mask_grammy = df_fact['has_grammy'] == True
    df_grammy_part = df_fact[mask_grammy].copy()
    df_no_grammy_part = df_fact[~mask_grammy].copy()
    
    grammy_lookup = dim_grammy[dim_grammy['grammy_id'] != 0].copy()
    df_grammy_part['year'] = df_grammy_part['year'].astype(int)
    df_grammy_part = df_grammy_part.merge(grammy_lookup, on=grammy_key_cols, how='left')
    df_no_grammy_part['grammy_id'] = 0
    df_fact = pd.concat([df_grammy_part, df_no_grammy_part], ignore_index=True)
    
    fk_cols = ['track_id', 'artist_id', 'profile_id', 'grammy_id']
    measure_cols = ['popularity', 'danceability', 'energy', 'valence', 'tempo', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness']
    fact_track_metrics = df_fact[fk_cols + measure_cols].copy()
    
    fact_track_metrics['artist_id'] = fact_track_metrics['artist_id'].fillna(0).astype(int)
    fact_track_metrics['profile_id'] = fact_track_metrics['profile_id'].fillna(0).astype(int)
    fact_track_metrics['grammy_id'] = fact_track_metrics['grammy_id'].fillna(0).astype(int)
    
    logger.info(f"dim_track shape: {dim_track.shape}")
    logger.info(f"dim_artist shape: {dim_artist.shape}")
    logger.info(f"dim_profile shape: {dim_profile.shape}")
    logger.info(f"dim_grammy shape: {dim_grammy.shape}")
    logger.info(f"fact_track_metrics shape: {fact_track_metrics.shape}")
    
    engine = get_engine()
    schema = 'data_warehouse'
    with engine.connect() as conn:
        logger.info(f"Recreating schema '{schema}'...")
        conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
        conn.execute(text(f"CREATE SCHEMA {schema}"))
        conn.commit()
        
    tables_to_load = [
        ('dim_track', dim_track),
        ('dim_artist', dim_artist),
        ('dim_profile', dim_profile),
        ('dim_grammy', dim_grammy),
        ('fact_track_metrics', fact_track_metrics),
    ]
    for table_name, table_df in tables_to_load:
        logger.info(f"Loading {table_df.shape[0]} rows into {schema}.{table_name}...")
        table_df.to_sql(table_name, engine, schema=schema, if_exists='replace', index=False)
        
    logger.info("Applying Foreign Key and Primary Key constraints to the schema...")
    with engine.connect() as conn:
        conn.execute(text(f"ALTER TABLE {schema}.dim_track ADD PRIMARY KEY (track_id)"))
        conn.execute(text(f"ALTER TABLE {schema}.dim_artist ADD PRIMARY KEY (artist_id)"))
        conn.execute(text(f"ALTER TABLE {schema}.dim_profile ADD PRIMARY KEY (profile_id)"))
        conn.execute(text(f"ALTER TABLE {schema}.dim_grammy ADD PRIMARY KEY (grammy_id)"))
        conn.execute(text(f'''
            ALTER TABLE {schema}.fact_track_metrics 
            ADD CONSTRAINT fk_track FOREIGN KEY (track_id) REFERENCES {schema}.dim_track (track_id),
            ADD CONSTRAINT fk_artist FOREIGN KEY (artist_id) REFERENCES {schema}.dim_artist (artist_id),
            ADD CONSTRAINT fk_profile FOREIGN KEY (profile_id) REFERENCES {schema}.dim_profile (profile_id),
            ADD CONSTRAINT fk_grammy FOREIGN KEY (grammy_id) REFERENCES {schema}.dim_grammy (grammy_id)
        '''))
        conn.commit()
    logger.info("Data Warehouse successfully loaded and constrained!")


def upload_to_drive(spotify_final_path: str):
    """
    Uploads the final flat CSV to Google Drive via the service account API.
    """
    logger.info("Starting Google Drive upload process...")
    credentials_file = get_credentials_path()
    file_id = os.getenv('GOOGLE_DRIVE_FILE_ID')
    
    if not os.path.exists(credentials_file):
        logger.warning(f"Skipping Google Drive upload. credentials.json not found at {credentials_file}")
        return
        
    if not file_id:
        logger.warning("Skipping Google Drive upload. GOOGLE_DRIVE_FILE_ID not set in environment.")
        return
        
    scopes = ['https://www.googleapis.com/auth/drive']
    creds = service_account.Credentials.from_service_account_file(credentials_file, scopes=scopes)
    service = build('drive', 'v3', credentials=creds)
    
    logger.info(f"Uploading updated file data to Drive File ID: {file_id}")
    media = MediaFileUpload(spotify_final_path, mimetype='text/csv')
    service.files().update(fileId=file_id, media_body=media).execute()
    logger.info(f"Successfully updated Google Drive file {file_id}!")
