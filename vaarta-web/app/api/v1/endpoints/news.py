from fastapi import APIRouter, HTTPException
from typing import List
from app.schemas.news import NewsArticle
from datetime import datetime

router = APIRouter()

# Temporary storage for news articles (replace with database in production)
news_articles = [
    NewsArticle(
        id=1,
        title="Sample News Article",
        content="This is a sample news article for testing purposes.",
        source="Test Source",
        url="https://example.com/news/1",
        published_date=datetime.now(),
        label=None
    )
]

@router.get("/", response_model=List[NewsArticle])
async def get_news():
    """Get all news articles."""
    return news_articles

@router.get("/{article_id}", response_model=NewsArticle)
async def get_article(article_id: int):
    """Get a specific news article by ID."""
    article = next((a for a in news_articles if a.id == article_id), None)
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found")
    return article 