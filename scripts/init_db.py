import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Database configuration
USER = os.getenv("POSTGRES_USER")
PASSWORD = os.getenv("POSTGRES_PASSWORD")
HOST = os.getenv("POSTGRES_HOST")
PORT = os.getenv("POSTGRES_PORT")
DB = os.getenv("POSTGRES_DB")

DATABASE_URL = f"postgresql+psycopg2://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}"
CSV_PATH = "data/raw/the_grammy_awards.csv"

def init_db():
    try:
        engine = create_engine(DATABASE_URL)
        
        # Create staging schema
        with engine.connect() as conn:
            conn.execute(text("CREATE SCHEMA IF NOT EXISTS staging;"))
            conn.commit()

        # Read and upload data
        df = pd.read_csv(CSV_PATH)
        
        # Ensure column names are database-friendly
        df.columns = [col.lower().replace(" ", "_") for col in df.columns]
        
        df.to_sql(
            "grammys", 
            engine, 
            schema="staging", 
            if_exists="replace", 
            index=False
        )
        
        print("Success: Database initialized and data seeded!")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    init_db()
