from fastapi import APIRouter, HTTPException, Depends
from app.schemas.news import ClassificationRequest, ClassificationResponse
from app.services.classifier import NewsClassifier

router = APIRouter()
classifier = NewsClassifier()

@router.post("/classify", response_model=ClassificationResponse)
async def classify_news(request: ClassificationRequest):
    try:
        prediction, confidence, processing_time = classifier.classify(
            request.text,
            request.model_type
        )
        
        return ClassificationResponse(
            prediction=prediction,
            confidence=confidence,
            model_used=request.model_type,
            processing_time=processing_time
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error during classification: {str(e)}"
        )

@router.get("/models")
async def get_available_models():
    return {
        "available_models": ["traditional", "roberta"],
        "default_model": "traditional"
    } 