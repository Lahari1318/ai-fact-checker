import joblib
import pandas as pd
import requests
from bs4 import BeautifulSoup
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

class NewsClassifier:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.load_or_train_model()
        
    def preprocess_text(self, text):
        """Preprocess text for better classification"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens if token not in self.stop_words]
        
        return ' '.join(tokens)
        
    def load_or_train_model(self):
        """Load existing model or train a new one if not found"""
        model_path = 'news_classifier.joblib'
        vectorizer_path = 'vectorizer.joblib'
        
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            try:
                self.model = joblib.load(model_path)
                self.vectorizer = joblib.load(vectorizer_path)
                
                # Verify model type
                if not isinstance(self.model, RandomForestClassifier):
                    print("Loaded model is not a RandomForestClassifier. Retraining...")
                    self.train_new_model()
                else:
                    print("Loaded existing model and vectorizer")
            except Exception as e:
                print(f"Error loading model: {e}")
                self.train_new_model()
        else:
            print("Model files not found. Training new model...")
            self.train_new_model()
    
    def train_new_model(self):
        """Train a new model from the dataset"""
        try:
            # Load the dataset
            if not os.path.exists('news_dataset.csv'):
                raise FileNotFoundError("Dataset file not found. Please run the scraper first.")
                
            df = pd.read_csv('news_dataset.csv')
            if len(df) < 10:
                raise ValueError("Not enough data to train the model. Please run the scraper first.")
            
            # Preprocess the text
            print("Preprocessing text...")
            df['processed_text'] = df['text'].apply(self.preprocess_text)
            
            # Prepare the data
            X = df['processed_text']
            y = df['label']
            
            # Split the data with stratification to maintain class balance
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # Create and fit the vectorizer with improved parameters
            print("Vectorizing text...")
            self.vectorizer = TfidfVectorizer(
                max_features=15000,  # Increased features
                ngram_range=(1, 3),
                min_df=3,  # Increased minimum document frequency
                max_df=0.9,  # Reduced maximum document frequency
                stop_words='english'
            )
            X_train_vec = self.vectorizer.fit_transform(X_train)
            X_test_vec = self.vectorizer.transform(X_test)
            
            # Train the model with improved parameters
            print("Training model...")
            self.model = RandomForestClassifier(
                n_estimators=500,  # Increased number of trees
                max_depth=100,  # Increased depth
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight='balanced_subsample',  # Changed to balanced_subsample
                random_state=42,
                n_jobs=-1  # Use all CPU cores
            )
            self.model.fit(X_train_vec, y_train)
            
            # Evaluate the model
            y_pred = self.model.predict(X_test_vec)
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred)
            
            print(f"\nModel Evaluation:")
            print(f"Accuracy: {accuracy:.2%}")
            print("\nClassification Report:")
            print(report)
            
            # Save the model and vectorizer
            joblib.dump(self.model, 'news_classifier.joblib')
            joblib.dump(self.vectorizer, 'vectorizer.joblib')
            
            print("\nSuccessfully trained and saved new model")
            
        except Exception as e:
            print(f"Error training model: {e}")
            raise
    
    def classify_text(self, text):
        """Classify a single text as real (1) or fake (0) news"""
        if self.model is None or self.vectorizer is None:
            return {'error': 'Model not initialized. Please run the scraper first.'}
            
        try:
            # Preprocess the text
            processed_text = self.preprocess_text(text)
            
            # Vectorize the text
            text_vec = self.vectorizer.transform([processed_text])
            
            # Make prediction
            prediction = self.model.predict(text_vec)[0]
            probability = self.model.predict_proba(text_vec)[0]
            
            # Get feature importance for explanation (only for RandomForest)
            top_features = []
            if hasattr(self.model, 'feature_importances_'):
                feature_names = self.vectorizer.get_feature_names_out()
                importance = self.model.feature_importances_
                top_features = [feature[0] for feature in sorted(zip(feature_names, importance), key=lambda x: x[1], reverse=True)[:5]]
            
            return {
                'prediction': int(prediction),
                'probability': float(probability[1]),
                'label': 'Real' if prediction == 1 else 'Fake',
                'confidence': 'High' if max(probability) > 0.8 else 'Medium' if max(probability) > 0.6 else 'Low',
                'top_features': top_features
            }
        except Exception as e:
            return {'error': f'Error during classification: {str(e)}'}
    
    def classify_url(self, url):
        """Classify an article from a URL"""
        if self.model is None or self.vectorizer is None:
            return {'error': 'Model not initialized. Please run the scraper first.'}
            
        try:
            # Scrape the article
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Try to find title and content
            title = soup.find('h1')
            content = soup.find('article') or soup.find('div', class_='content')
            
            if not title or not content:
                return {'error': 'Could not extract article content'}
            
            # Combine title and content
            text = f"{title.text.strip()}\n\n{content.text.strip()}"
            
            # Classify the text
            return self.classify_text(text)
            
        except Exception as e:
            return {'error': str(e)} 