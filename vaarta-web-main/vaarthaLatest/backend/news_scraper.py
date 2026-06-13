import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
from datetime import datetime
import logging
from typing import List, Dict, Optional
import json
import os
from urllib.parse import urljoin
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class NewsScraper:
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Connection': 'keep-alive',
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
    def _make_request(self, url: str, max_retries: int = 3, timeout: int = 30) -> Optional[requests.Response]:
        """Make a request with retry logic and rate limiting"""
        for attempt in range(max_retries):
            try:
                response = self.session.get(url, timeout=timeout)
                response.raise_for_status()
                time.sleep(random.uniform(2, 5))  # Increased rate limiting
                return response
            except requests.RequestException as e:
                logger.warning(f"Attempt {attempt + 1} failed for {url}: {str(e)}")
                if attempt == max_retries - 1:
                    logger.error(f"Failed to fetch {url} after {max_retries} attempts")
                    return None
                time.sleep(random.uniform(5, 10))  # Increased back off between retries
        return None

    def _extract_text(self, element) -> str:
        """Extract text from a BeautifulSoup element, handling nested elements"""
        if element is None:
            return ""
        return " ".join(element.stripped_strings)

    def scrape_guardian(self, num_articles: int = 50) -> List[Dict]:
        """Scrape news from The Guardian"""
        logger.info("Scraping The Guardian...")
        articles = []
        base_url = "https://www.theguardian.com/world"
        
        response = self._make_request(base_url)
        if not response:
            return articles
            
        soup = BeautifulSoup(response.text, 'html.parser')
        article_links = soup.select('a[data-link-name="article"]')
        
        for link in article_links[:num_articles]:
            article_url = urljoin(base_url, link.get('href', ''))
            if not article_url or '/world/' not in article_url:
                continue
                
            article_response = self._make_request(article_url)
            if not article_response:
                continue
                
            article_soup = BeautifulSoup(article_response.text, 'html.parser')
            
            title = self._extract_text(article_soup.select_one('h1'))
            content = self._extract_text(article_soup.select_one('div[class*="article-body"]'))
            author = self._extract_text(article_soup.select_one('a[rel="author"]'))
            date = article_soup.select_one('details time')
            published_date = date.get('datetime') if date else datetime.now().isoformat()
            
            if title and content:
                articles.append({
                    'text': f"{title}\n\n{content}",
                    'title': title,
                    'content': content,
                    'author': author,
                    'source': 'guardian',
                    'url': article_url,
                    'published_date': published_date,
                    'label': 1,
                    'language': 'en'
                })
                logger.info(f"Scraped article: {title[:50]}...")
                
        return articles

    def scrape_aljazeera(self, num_articles: int = 50) -> List[Dict]:
        """Scrape news from Al Jazeera"""
        logger.info("Scraping Al Jazeera...")
        articles = []
        base_url = "https://www.aljazeera.com/news/"
        
        response = self._make_request(base_url)
        if not response:
            return articles
            
        soup = BeautifulSoup(response.text, 'html.parser')
        article_links = soup.select('a[href*="/news/"]')
        
        for link in article_links[:num_articles]:
            article_url = urljoin(base_url, link.get('href', ''))
            if not article_url or '/news/' not in article_url:
                continue
                
            article_response = self._make_request(article_url)
            if not article_response:
                continue
                
            article_soup = BeautifulSoup(article_response.text, 'html.parser')
            
            title = self._extract_text(article_soup.select_one('h1'))
            content = self._extract_text(article_soup.select_one('div[class*="article-body"]'))
            author = self._extract_text(article_soup.select_one('div[class*="author"]'))
            date = article_soup.select_one('time')
            published_date = date.get('datetime') if date else datetime.now().isoformat()
            
            if title and content:
                articles.append({
                    'text': f"{title}\n\n{content}",
                    'title': title,
                    'content': content,
                    'author': author,
                    'source': 'aljazeera',
                    'url': article_url,
                    'published_date': published_date,
                    'label': 1,
                    'language': 'en'
                })
                logger.info(f"Scraped article: {title[:50]}...")
                
        return articles

    def scrape_snopes(self, num_articles: int = 50) -> List[Dict]:
        """Scrape fact-checked articles from Snopes with improved metadata"""
        logger.info("Scraping Snopes for fact-checked news...")
        articles = []
        base_url = "https://www.snopes.com/fact-check/"
        
        response = self._make_request(base_url)
        if not response:
            return articles
            
        soup = BeautifulSoup(response.text, 'html.parser')
        article_links = soup.select('a[href*="/fact-check/"]')
        
        for link in article_links[:num_articles]:
            article_url = urljoin(base_url, link.get('href', ''))
            if not article_url or '/fact-check/' not in article_url:
                continue
                
            article_response = self._make_request(article_url)
            if not article_response:
                continue
                
            article_soup = BeautifulSoup(article_response.text, 'html.parser')
            
            title = self._extract_text(article_soup.select_one('h1'))
            content = self._extract_text(article_soup.select_one('div[class*="content"]'))
            rating = article_soup.select_one('div[class*="rating"]')
            date = article_soup.select_one('time')
            published_date = date.get('datetime') if date else datetime.now().isoformat()
            
            if title and content and rating:
                rating_text = rating.text.lower()
                label = 0 if any(word in rating_text for word in ['false', 'misleading', 'incorrect', 'unproven']) else 1
                
                articles.append({
                    'text': f"{title}\n\n{content}",
                    'title': title,
                    'content': content,
                    'source': 'snopes',
                    'url': article_url,
                    'published_date': published_date,
                    'label': label,
                    'rating': rating.text.strip(),
                    'language': 'en'
                })
                logger.info(f"Scraped article: {title[:50]}...")
                
        return articles

    def save_to_csv(self, articles: List[Dict], filename: str):
        """Save scraped articles to CSV with improved error handling"""
        if not articles:
            logger.warning(f"No articles to save to {filename}")
            return
            
        try:
            df = pd.DataFrame(articles)
            df.to_csv(filename, index=False)
            logger.info(f"Saved {len(articles)} articles to {filename}")
        except Exception as e:
            logger.error(f"Error saving articles to {filename}: {str(e)}")

    def save_to_json(self, articles: List[Dict], filename: str):
        """Save scraped articles to JSON with improved error handling"""
        if not articles:
            logger.warning(f"No articles to save to {filename}")
            return
            
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(articles, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved {len(articles)} articles to {filename}")
        except Exception as e:
            logger.error(f"Error saving articles to {filename}: {str(e)}")

    def run_scraping(self):
        """Run the complete scraping process with improved error handling"""
        logger.info("Starting web scraping...")
        
        try:
            # Create data directory if it doesn't exist
            os.makedirs('data', exist_ok=True)
            
            # Scrape from different sources
            guardian_articles = self.scrape_guardian(50)
            aljazeera_articles = self.scrape_aljazeera(50)
            snopes_articles = self.scrape_snopes(50)
            
            # Save individual source data
            self.save_to_csv(guardian_articles, 'data/guardian_news.csv')
            self.save_to_csv(aljazeera_articles, 'data/aljazeera_news.csv')
            self.save_to_csv(snopes_articles, 'data/snopes_news.csv')
            
            # Combine all articles
            all_articles = guardian_articles + aljazeera_articles + snopes_articles
            
            # Save combined data in both CSV and JSON formats
            self.save_to_csv(all_articles, 'data/news_dataset.csv')
            self.save_to_json(all_articles, 'data/news_dataset.json')
            
            logger.info("\nScraping completed!")
            logger.info(f"Total articles collected: {len(all_articles)}")
            logger.info(f"Guardian articles: {len(guardian_articles)}")
            logger.info(f"Al Jazeera articles: {len(aljazeera_articles)}")
            logger.info(f"Snopes articles: {len(snopes_articles)}")
            
        except Exception as e:
            logger.error(f"Error during scraping process: {str(e)}")
            raise

if __name__ == "__main__":
    scraper = NewsScraper()
    scraper.run_scraping() 