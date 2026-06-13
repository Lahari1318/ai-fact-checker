from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from news_classifier import NewsClassifier
import logging
import traceback

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="News Classifier API",
    description="API for classifying news articles as real or fake",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize classifier
try:
    logger.info("Initializing NewsClassifier...")
    classifier = NewsClassifier()
    logger.info("NewsClassifier initialized successfully")
except Exception as e:
    logger.error(f"Error initializing NewsClassifier: {str(e)}")
    logger.error(traceback.format_exc())
    raise

# Define request models
class TextRequest(BaseModel):
    text: str

class URLRequest(BaseModel):
    url: str

# Root endpoint
@app.get("/")
async def read_root():
    return {"message": "Welcome to the News Classifier API!", "status": "running"}

# Text classification endpoint
@app.post("/analyze/text")
async def analyze_text(request: TextRequest):
    try:
        logger.info(f"Analyzing text: {request.text[:100]}...")
        result = classifier.classify_text(request.text)
        if 'error' in result:
            logger.error(f"Classification error: {result['error']}")
            raise HTTPException(status_code=400, detail=result['error'])
        
        # Convert prediction to boolean
        result['prediction'] = bool(result['prediction'])
        result['label'] = 'True' if result['prediction'] else 'False'
        
        logger.info(f"Classification result: {result}")
        return result
    except Exception as e:
        logger.error(f"Error in analyze_text: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

# URL classification endpoint
@app.post("/analyze/url")
async def analyze_url(request: URLRequest):
    try:
        logger.info(f"Analyzing URL: {request.url}")
        result = classifier.classify_url(request.url)
        if 'error' in result:
            logger.error(f"Classification error: {result['error']}")
            raise HTTPException(status_code=400, detail=result['error'])
        
        # Convert prediction to boolean
        result['prediction'] = bool(result['prediction'])
        result['label'] = 'True' if result['prediction'] else 'False'
        
        logger.info(f"Classification result: {result}")
        return result
    except Exception as e:
        logger.error(f"Error in analyze_url: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="localhost",
        port=3000,
        reload=True,
        log_level="info"
    )
