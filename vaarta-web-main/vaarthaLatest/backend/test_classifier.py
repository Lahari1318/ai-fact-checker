from news_classifier import NewsClassifier

def test_classifier():
    # Initialize the classifier
    classifier = NewsClassifier()
    
    # Example 1: Classify text
    text = """
    Scientists have discovered a new species of dinosaur in Argentina. 
    The fossilized remains were found in the Patagonia region and date back 90 million years.
    """
    result = classifier.classify_text(text)
    print("\nExample 1 - Text Classification:")
    print(f"Text: {text[:100]}...")
    print(f"Prediction: {result['label']}")
    print(f"Probability: {result['probability']:.2%}")
    
    # Example 2: Classify URL
    url = "https://www.reuters.com/world/europe/ukraine-says-it-shot-down-3-russian-su-34-jets-southern-front-2024-02-17/"
    result = classifier.classify_url(url)
    print("\nExample 2 - URL Classification:")
    print(f"URL: {url}")
    print(f"Prediction: {result['label']}")
    print(f"Probability: {result['probability']:.2%}")

if __name__ == "__main__":
    test_classifier() 