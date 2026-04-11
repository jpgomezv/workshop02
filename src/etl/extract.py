import os
import logging
import pandas as pd
from src.database.connection import get_engine
from src.etl.config import RAW_DIR, INTERMEDIATE_DIR

logger = logging.getLogger(__name__)

def extract_spotify() -> str:
    """
    Extracts the raw Spotify CSV and returns its path.
    """
    logger.info("Starting Spotify extraction...")
    input_path = os.path.join(RAW_DIR, 'spotify_dataset.csv')
    if not os.path.exists(input_path):
        logger.error(f"Spotify dataset not found at {input_path}")
        raise FileNotFoundError(f"Spotify dataset not found at {input_path}")
    
    # Read to log dimensions
    df = pd.read_csv(input_path)
    logger.info(f"Successfully extracted Spotify dataset. Shape: {df.shape}")
    
    return input_path

def extract_grammys() -> str:
    """
    Extracts the grammys table from PostgreSQL and saves it as an intermediate CSV.
    Returns the path to the intermediate file for XCom passing.
    """
    logger.info("Starting Grammys extraction from PostgreSQL...")
    engine = get_engine()
    df_grammys = pd.read_sql_table("grammys", engine, schema="staging")
    
    logger.info(f"Successfully extracted Grammys dataset. Shape: {df_grammys.shape}")
    
    output_path = os.path.join(INTERMEDIATE_DIR, 'grammys_extracted.csv')
    df_grammys.to_csv(output_path, index=False)
    logger.info(f"Saved intermediate Grammys file to {output_path}")
    
    return output_path
