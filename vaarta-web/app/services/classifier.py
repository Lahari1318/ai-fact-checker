import time
import joblib
from transformers import pipeline
from app.core.config import settings
import os

class NewsClassifier:
    def __init__(self):
        self.traditional_model = None
        self.vectorizer = None
        self.roberta_model = None
        self.load_models()

    def load_models(self):
        try:
            # Load traditional model if available
            if os.path.exists(settings.TRADITIONAL_MODEL_PATH):
                self.traditional_model = joblib.load(settings.TRADITIONAL_MODEL_PATH)
                self.vectorizer = joblib.load(settings.VECTORIZER_PATH)
            else:
                print("Traditional model files not found. Traditional classification will be unavailable.")
            
            # Load RoBERTa model if available
            if os.path.exists(settings.ROBERTA_MODEL_PATH):
                self.roberta_model = pipeline(
                    "text-classification",
                    model=settings.ROBERTA_MODEL_PATH,
                    tokenizer=settings.ROBERTA_MODEL_PATH
                )
            else:
                print("RoBERTa model not found. RoBERTa classification will be unavailable.")
        except Exception as e:
            print(f"Error loading models: {str(e)}")

    def classify_traditional(self, text: str) -> tuple:
        if self.traditional_model is None:
            raise ValueError("Traditional model is not available")
            
        start_time = time.time()
        try:
            # Vectorize the text
            text_vector = self.vectorizer.transform([text])
            
            # Make prediction
            prediction = self.traditional_model.predict(text_vector)[0]
            confidence = self.traditional_model.predict_proba(text_vector)[0][prediction]
            
            processing_time = time.time() - start_time
            return prediction, confidence, processing_time
        except Exception as e:
            print(f"Error in traditional classification: {str(e)}")
            raise

    def classify_roberta(self, text: str) -> tuple:
        if self.roberta_model is None:
            raise ValueError("RoBERTa model is not available")
            
        start_time = time.time()
        try:
            # Make prediction using RoBERTa
            result = self.roberta_model(text)[0]
            prediction = 1 if result['label'] == 'LABEL_1' else 0
            confidence = result['score']
            
            processing_time = time.time() - start_time
            return prediction, confidence, processing_time
        except Exception as e:
            print(f"Error in RoBERTa classification: {str(e)}")
            raise

    def classify(self, text: str, model_type: str = "traditional") -> tuple:
        if model_type == "traditional" and self.traditional_model is not None:
            return self.classify_traditional(text)
        elif model_type == "roberta" and self.roberta_model is not None:
            return self.classify_roberta(text)
        else:
            available_models = []
            if self.traditional_model is not None:
                available_models.append("traditional")
            if self.roberta_model is not None:
                available_models.append("roberta")
                
            if not available_models:
                raise ValueError("No classification models are available")
            else:
                raise ValueError(f"Invalid or unavailable model type: {model_type}. Available models: {', '.join(available_models)}") 