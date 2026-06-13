import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from app.core.config import settings
import os

def train_traditional_model():
    # Create sample data (replace with your actual dataset)
    data = {
        'text': [
            'This is a real news article about important events.',
            'This is fake news created to mislead people.',
            'Breaking news: Major scientific discovery announced.',
            'False claims about health benefits of unproven treatment.'
        ],
        'label': [1, 0, 1, 0]
    }
    df = pd.DataFrame(data)
    
    # Vectorize the text
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['text'])
    y = df['label']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train the model
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Traditional model accuracy: {accuracy:.2f}")
    
    # Save the model and vectorizer
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, settings.TRADITIONAL_MODEL_PATH)
    joblib.dump(vectorizer, settings.VECTORIZER_PATH)
    print("Traditional model saved successfully")

def train_roberta_model():
    # Create sample data (replace with your actual dataset)
    texts = [
        'This is a real news article about important events.',
        'This is fake news created to mislead people.',
        'Breaking news: Major scientific discovery announced.',
        'False claims about health benefits of unproven treatment.'
    ]
    labels = [1, 0, 1, 0]
    
    # Load pre-trained RoBERTa model and tokenizer
    model_name = "roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2
    )
    
    # Tokenize the texts
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    labels = torch.tensor(labels)
    
    # Fine-tune the model (simplified example)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    
    for epoch in range(3):  # Number of epochs
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model.save_pretrained(settings.ROBERTA_MODEL_PATH)
    tokenizer.save_pretrained(settings.ROBERTA_MODEL_PATH)
    print("RoBERTa model saved successfully")

if __name__ == "__main__":
    print("Training traditional model...")
    train_traditional_model()
    
    print("\nTraining RoBERTa model...")
    train_roberta_model()
    
    print("\nAll models trained and saved successfully!") 