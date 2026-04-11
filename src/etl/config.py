import os

def get_data_dir():
    """
    Robustly resolves the data directory whether running locally or inside Airflow.
    """
    if os.path.exists('/opt/airflow/data'):
        return '/opt/airflow/data'
    
    # If local, compute relative to this file (src/etl/config.py is 3 dirs deep)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    data_dir = os.path.join(project_root, 'data')
    return data_dir

def get_credentials_path():
    """
    Robustly resolves the credentials file path.
    """
    if os.path.exists('/opt/airflow/credentials.json'):
        return '/opt/airflow/credentials.json'
    
    # If local
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    return os.path.join(project_root, 'credentials.json')

DATA_DIR = get_data_dir()

# Specific paths
RAW_DIR = os.path.join(DATA_DIR, 'raw')
INTERMEDIATE_DIR = os.path.join(DATA_DIR, 'intermediate')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')

# Ensure directories exist
os.makedirs(INTERMEDIATE_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
