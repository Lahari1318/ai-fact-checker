from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # API Settings
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "Vaarta News Classification"
    
    # Model Paths
    TRADITIONAL_MODEL_PATH: str = "models/news_classifier.joblib"
    ROBERTA_MODEL_PATH: str = "models/roberta_model"
    VECTORIZER_PATH: str = "models/vectorizer.joblib"
    
    # Data Paths
    DATA_DIR: str = "data"
    RAW_DATA_DIR: str = "data/raw"
    PROCESSED_DATA_DIR: str = "data/processed"
    
    # Scraping Settings
    MAX_ARTICLES: int = 50
    SCRAPE_INTERVAL: int = 3600  # 1 hour in seconds
    
    class Config:
        case_sensitive = True

settings = Settings() 