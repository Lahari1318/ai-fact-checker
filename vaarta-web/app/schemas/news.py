from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class NewsArticle(BaseModel):
    id: int
    title: str
    content: str
    source: str
    url: str
    published_date: datetime
    label: Optional[int] = None

class ClassificationRequest(BaseModel):
    text: str
    model_type: str = "traditional"  # or "roberta"

class ClassificationResponse(BaseModel):
    prediction: int
    confidence: float
    model_used: str
    processing_time: float 