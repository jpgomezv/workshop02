from airflow.decorators import dag, task
from datetime import datetime
import os
import sys

# Ensure Airflow can import from src/ if needed, though docker-compose mounts it correctly
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.etl.extract import extract_spotify, extract_grammys
from src.etl.transform import transform_spotify, transform_grammys, execute_merge
from src.etl.load import load_to_postgres, upload_to_drive

@dag(
    dag_id="spotify_grammys_etl",
    start_date=datetime(2024, 1, 1),
    schedule="@monthly",
    catchup=False,
    tags=["etl", "spotify", "grammys"],
    max_active_runs=1
)
def spotify_grammys_etl_pipeline():

    @task
    def read_csv() -> str:
        """Extracts Spotify raw data and returns file path."""
        return extract_spotify()

    @task
    def read_db() -> str:
        """Extracts Grammys DB data and returns intermediate file path."""
        return extract_grammys()

    @task
    def transform_csv(spotify_path: str) -> str:
        """Cleans Spotify data and returns intermediate file path."""
        return transform_spotify(spotify_path)

    @task
    def transform_db(grammy_path: str) -> str:
        """Cleans Grammys data and returns intermediate file path."""
        return transform_grammys(grammy_path)

    @task
    def merge(spotify_clean_path: str, grammy_clean_path: str) -> tuple:
        """Merges both datasets and returns tuple of paths (spotify_final, grammy_clean)."""
        return execute_merge(spotify_clean_path, grammy_clean_path)

    @task
    def load(processed_paths: tuple):
        """Builds DDM Star Schema and loads constraints into PostgreSQL."""
        spotify_final_path, grammy_clean_path = processed_paths
        load_to_postgres(spotify_final_path, grammy_clean_path)

    @task
    def store(processed_paths: tuple):
        """Uploads flat spotify_final CSV to Google Drive."""
        spotify_final_path, _ = processed_paths
        upload_to_drive(spotify_final_path)

    # Task Execution Flow
    # 1. Extraction (Parallel)
    spotify_raw_path = read_csv()
    grammys_raw_path = read_db()

    # 2. Transformation (Parallel)
    spotify_clean_path = transform_csv(spotify_raw_path)
    grammys_clean_path = transform_db(grammys_raw_path)

    # 3. Merge
    processed_paths = merge(spotify_clean_path, grammys_clean_path)

    # 4. Loading & Storing (Parallel)
    load(processed_paths)
    store(processed_paths)

pipeline = spotify_grammys_etl_pipeline()
