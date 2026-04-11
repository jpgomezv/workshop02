import os
from sqlalchemy import create_engine
from dotenv import load_dotenv, find_dotenv

def get_engine():
    """
    Returns a SQLAlchemy engine using credentials from the .env file.
    Works dynamically whether run locally or inside the Airflow Docker container.
    """
    # Find .env automatically by traversing up directories
    dotenv_path = find_dotenv()
    if dotenv_path:
        load_dotenv(dotenv_path)
    else:
        # Fallback for Airflow explicit mount path
        if os.path.exists('/opt/airflow/.env'):
            load_dotenv('/opt/airflow/.env')

    USER = os.getenv("POSTGRES_USER")
    PASSWORD = os.getenv("POSTGRES_PASSWORD")
    HOST = os.getenv("POSTGRES_HOST")
    PORT = os.getenv("POSTGRES_PORT")
    DB = os.getenv("POSTGRES_DB")

    if not all([USER, PASSWORD, HOST, PORT, DB]):
        raise ValueError(f"Missing DB credentials. Read: HOST={HOST}, PORT={PORT}, USER={USER}")

    DATABASE_URL = f"postgresql+psycopg2://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}"
    
    # Optional debug print for Airflow logs
    if os.environ.get('AIRFLOW_HOME'):
         print(f"Connecting to database at {HOST}:{PORT}/{DB}")
         
    return create_engine(DATABASE_URL)
