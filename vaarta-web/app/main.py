from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.endpoints import news, classification
from app.core.config import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description="API for news classification and verification"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(news.router, prefix="/api/v1/news", tags=["news"])
app.include_router(classification.router, prefix="/api/v1/classification", tags=["classification"])

@app.get("/")
async def root():
    return {
        "message": "Welcome to Vaarta News Classification API",
        "version": "1.0.0",
        "docs_url": "/docs"
    } 