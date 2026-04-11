import os
import re
import ast
import difflib
import logging
import pandas as pd
from typing import Tuple
from src.etl.config import INTERMEDIATE_DIR, PROCESSED_DIR

logger = logging.getLogger(__name__)

def transform_spotify(spotify_path: str) -> str:
    """
    Cleans the raw Spotify dataset and writes the intermediate result to CSV.
    """
    logger.info(f"Starting Spotify transformations on {spotify_path}...")
    spotify_clean = pd.read_csv(spotify_path)
    initial_shape = spotify_clean.shape
    
    spotify_clean = spotify_clean.drop(columns=['Unnamed: 0'], errors='ignore').dropna().drop_duplicates()
    
    non_musical_genres = ['german', 'french', 'iranian', 'spanish', 'swedish', 'turkish', 'indian', 'brazil', 'world-music', 'comedy']
    valid_tracks = spotify_clean[~spotify_clean['track_genre'].isin(non_musical_genres)]['track_id'].unique()
    spotify_filtered = spotify_clean[
        (~spotify_clean['track_genre'].isin(non_musical_genres)) | 
        (~spotify_clean['track_id'].isin(valid_tracks))
    ].copy()
    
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
    inv_map = {v: k for k, values in genre_macro_map.items() for v in values}
    spotify_filtered['macro_genre'] = spotify_filtered['track_genre'].map(lambda x: inv_map.get(x, 'other'))
    
    agg_funcs = { col: 'first' for col in spotify_filtered.columns if col not in ['track_genre', 'macro_genre', 'popularity', 'track_id'] }
    agg_funcs['track_genre'] = lambda x: list(set(x))
    agg_funcs['macro_genre'] = lambda x: list(set(x))
    agg_funcs['popularity'] = 'max'
    
    spotify_grouped = spotify_filtered.groupby('track_id', as_index=False).agg(agg_funcs)
    spotify_dedup = spotify_grouped.sort_values('popularity', ascending=False).drop_duplicates(subset=['track_name', 'artists'], keep='first')
    
    spotify_dedup['primary_artist'] = spotify_dedup['artists'].str.split(';').str[0].str.strip()
    # We delay 'artist_list' split until merge phase to avoid JSON serialization issues through CSV
    
    spotify_dedup['duration_min'] = round(spotify_dedup['duration_ms'] / 60000, 2)
    bins = [-1, 33, 66, 100]
    labels = ['low', 'medium', 'high']
    spotify_dedup['popularity_cat'] = pd.cut(spotify_dedup['popularity'], bins=bins, labels=labels)
    spotify_dedup['is_loud'] = spotify_dedup['loudness'] > -5.0
    spotify_dedup['is_live'] = spotify_dedup['liveness'] > 0.8
    
    def categorize_emotion(valence):
        if valence < 0.33: return 'Sad/Melancholy'
        elif valence < 0.66: return 'Neutral'
        else: return 'Happy/Cheerful'
    
    spotify_dedup['emotion'] = spotify_dedup['valence'].apply(categorize_emotion)
    spotify_dedup['mode_name'] = spotify_dedup['mode'].map({0: 'Minor', 1: 'Major'})
    pitch_map = {-1: 'No Key', 0: 'C', 1: 'C♯/D♭', 2: 'D', 3: 'D♯/E♭', 4: 'E', 5: 'F', 6: 'F♯/G♭', 7: 'G', 8: 'G♯/A♭', 9: 'A', 10: 'A♯/B♭', 11: 'B'}
    spotify_dedup['key_name'] = spotify_dedup['key'].map(pitch_map)
    spotify_dedup['explicit_str'] = spotify_dedup['explicit'].map({True: 'Yes', False: 'No'})
    
    final_shape = spotify_dedup.shape
    logger.info(f"Spotify transformed: {initial_shape} -> {final_shape}")
    
    output_path = os.path.join(INTERMEDIATE_DIR, 'spotify_dedup.csv')
    spotify_dedup.to_csv(output_path, index=False)
    logger.info(f"Saved cleaned Spotify data to {output_path}")
    return output_path

def transform_grammys(grammy_path: str) -> str:
    """
    Cleans the raw Grammy dataset and writes the intermediate result to CSV.
    """
    logger.info(f"Starting Grammy transformations on {grammy_path}...")
    grammy_raw = pd.read_csv(grammy_path)
    initial_shape = grammy_raw.shape
    
    grammy_raw = grammy_raw.drop(columns=['published_at', 'updated_at', 'img'], errors='ignore')
    grammy_raw = grammy_raw.dropna(subset=['nominee'])
    grammy_raw = grammy_raw.rename(columns={'winner': 'is_nominated'})
    if 'artist' in grammy_raw.columns:
        grammy_raw['artist'] = grammy_raw['artist'].replace('(Various Artists)', 'Various Artists')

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
        big_four = ['Album Of The Year', 'Record Of The Year', 'Song Of The Year', 'Best New Artist']
        for bf in big_four:
            if bf.lower() in cat.lower():
                return bf
                
        matches = difflib.get_close_matches(cat, official_core_categories, n=1, cutoff=0.90)
        if matches:
            return matches[0]
        return cat

    grammy_raw['mapped_category'] = grammy_raw['category'].apply(normalize_category)

    def extract_clean_artist(row):
        category = row['mapped_category'] if pd.notna(row['mapped_category']) else ""
        category_lower = category.lower()
        imply_nominee_is_artist = ['best new artist', 'producer of the year', 'remixer']
        if any(keyword in category_lower for keyword in imply_nominee_is_artist):
            return row['nominee']
        if pd.notna(row.get('artist')):
            return row['artist']
        if pd.notna(row.get('workers')):
            workers_str = row['workers'].lower()
            ignore_keywords = ['producer', 'engineer', 'mixer']
            keep_keywords = ['soloist', 'conductor', 'artist', 'performer', 'songwriter', 'composer']
            match = re.search(r'\(([^)]+)\)', str(row['workers']))
            if match:
                extracted = match.group(1).strip()
                will_ignore = any(keyword in workers_str for keyword in ignore_keywords)
                will_keep = any(keyword in workers_str for keyword in keep_keywords)
                if will_keep or not will_ignore:
                    return extracted
            parts = str(row['workers']).split(',')
            if len(parts) > 1:
                for role in keep_keywords:
                    if role in parts[1].lower():
                        return parts[0].strip()
        return row['nominee']

    grammy_raw['clean_artist'] = grammy_raw.apply(extract_clean_artist, axis=1)

    def split_grammy_artists(artist_str):
        if pd.isna(artist_str): return []
        s = re.sub(r'(?i)\s+featuring\s+|\s+&\s+|\s+and\s+|,', '|', artist_str)
        return [a.strip() for a in s.split('|') if a.strip()]

    grammy_raw['grammy_artist_list'] = grammy_raw['clean_artist'].apply(split_grammy_artists)
    
    grammy_clean = grammy_raw[['year', 'mapped_category', 'nominee', 'clean_artist', 'grammy_artist_list', 'is_nominated']].copy()
    grammy_clean.rename(columns={'mapped_category': 'category'}, inplace=True)
    
    final_shape = grammy_clean.shape
    logger.info(f"Grammys transformed: {initial_shape} -> {final_shape}")
    
    output_path = os.path.join(INTERMEDIATE_DIR, 'grammys_clean.csv')
    grammy_clean.to_csv(output_path, index=False)
    logger.info(f"Saved cleaned Grammy data to {output_path}")
    return output_path

def execute_merge(spotify_clean_path: str, grammy_clean_path: str) -> Tuple[str, str]:
    """
    Applies the Multi-Level semantic merge, explicitly handles list evaluation, 
    and returns the paths to the final compiled CSVs.
    """
    logger.info("Starting Semantic Merge of Spotify and Grammys datasets...")
    
    spotify_dedup = pd.read_csv(spotify_clean_path)
    grammy_clean = pd.read_csv(grammy_clean_path)
    
    # Safely evaluate/split lists that were serialized to CSV string
    spotify_dedup['artist_list'] = spotify_dedup['artists'].str.split(';')
    grammy_clean['grammy_artist_list'] = grammy_clean['grammy_artist_list'].apply(ast.literal_eval)
    
    def classify_award_level(category):
        cat_lower = str(category).lower()
        if any(kw in cat_lower for kw in ['best new artist', 'producer of the year', 'songwriter of the year', 'remixer']):
            return 'artist_level'
        if any(kw in cat_lower for kw in ['record of the year', 'song of the year', 'performance', 'recording', ' song', 'video', 'remix', 'composition']):
            return 'track_level'
        if 'album' in cat_lower:
            return 'album_level'
        return 'other'

    logger.info("Classifying award levels for merge logic...")
    grammy_clean['award_level'] = grammy_clean['category'].apply(classify_award_level)
    
    def clean_name_for_matching(name):
        if pd.isna(name): return ''
        name = str(name).lower()
        name = re.sub(r'\(.*?\)', '', name)
        name = re.sub(r'\[.*?\]', '', name)
        name = re.sub(r'\s+[-–—]\s+.*$', '', name)
        name = re.sub(r'[^\w\s]', ' ', name)
        name = re.sub(r'\s+', ' ', name).strip()
        return name

    logger.info("Cleaning strings for exact semantic matching...")
    spotify_dedup['clean_track'] = spotify_dedup['track_name'].apply(clean_name_for_matching)
    spotify_dedup['clean_album'] = spotify_dedup['album_name'].apply(clean_name_for_matching)
    grammy_clean['clean_nominee'] = grammy_clean['nominee'].apply(clean_name_for_matching)
    
    # 3.3 Explosion
    logger.info("Exploding artist list matrices...")
    spotify_exp = spotify_dedup.explode('artist_list')
    spotify_exp['join_artist'] = spotify_exp['artist_list'].astype(str).str.strip().str.lower()
    
    grammy_exp = grammy_clean.explode('grammy_artist_list')
    grammy_exp['join_artist'] = grammy_exp['grammy_artist_list'].astype(str).str.lower()
    
    # 3.4 Multi-Level Merge Execution
    logger.info("Performing separate track-level and album-level merges...")
    grammy_tracks = grammy_exp[(grammy_exp['award_level'] == 'track_level') & (grammy_exp['clean_nominee'] != '')]
    spotify_for_tracks = spotify_exp[spotify_exp['clean_track'] != '']
    merge_tracks = pd.merge(
        spotify_for_tracks, grammy_tracks,
        left_on=['join_artist', 'clean_track'],
        right_on=['join_artist', 'clean_nominee'],
        how='inner'
    )
    
    grammy_albums = grammy_exp[(grammy_exp['award_level'] == 'album_level') & (grammy_exp['clean_nominee'] != '')]
    spotify_for_albums = spotify_exp[spotify_exp['clean_album'] != '']
    merge_albums = pd.merge(
        spotify_for_albums, grammy_albums,
        left_on=['join_artist', 'clean_album'],
        right_on=['join_artist', 'clean_nominee'],
        how='inner'
    )
    
    grammy_cols = ['category', 'year', 'nominee', 'is_nominated', 'award_level']
    merge_tracks_slim = merge_tracks[['track_id'] + grammy_cols].drop_duplicates()
    merge_albums_slim = merge_albums[['track_id'] + grammy_cols].drop_duplicates()
    all_grammy_matches = pd.concat([merge_tracks_slim, merge_albums_slim]).drop_duplicates()
    
    spotify_final = spotify_dedup.merge(all_grammy_matches, on='track_id', how='left')
    spotify_final['has_grammy'] = spotify_final['is_nominated'].notna()
    spotify_final['is_nominated'] = spotify_final['is_nominated'].fillna(False).infer_objects(copy=False)
    
    logger.info(f"Merge outcome: {all_grammy_matches.shape[0]} Grammy mappings successfully found!")
    
    # Format list columns cleanly before final export so Data Warehouse ingestion doesn't crash on commas
    def stringify_list_col(x):
        if x is None or (isinstance(x, float) and pd.isna(x)):
             return x
        # If it was saved out to CSV, it's a string representation of a list '["pop", "rock"]'
        if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
            try:
                x = ast.literal_eval(x)
            except:
                pass
        if isinstance(x, list):
            return ', '.join([str(item) for item in set(x)])
        return str(x)

    for col in ['track_genre', 'macro_genre']:
        if col in spotify_final.columns:
            spotify_final[col] = spotify_final[col].apply(stringify_list_col)
            
    for col in ['grammy_artist_list']:
        if col in grammy_clean.columns:
            grammy_clean[col] = grammy_clean[col].apply(stringify_list_col)
            
    drop_cols = ['artist_list', 'clean_track', 'clean_album']
    spotify_final = spotify_final.drop(columns=[c for c in drop_cols if c in spotify_final.columns])
    
    spotify_final_path = os.path.join(PROCESSED_DIR, 'spotify_final.csv')
    grammy_clean_path = os.path.join(PROCESSED_DIR, 'grammy_clean.csv')
    
    spotify_final.to_csv(spotify_final_path, index=False)
    grammy_clean.to_csv(grammy_clean_path, index=False)
    
    logger.info(f"Successfully finalized spotify_final ({spotify_final.shape}) and grammy_clean ({grammy_clean.shape})")
    
    return spotify_final_path, grammy_clean_path
