"""
Web scraping module for extracting content from websites.
"""
import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse, robots
from urllib.robotparser import RobotFileParser
from dataclasses import dataclass
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException

from ..utils.config import Config

logger = logging.getLogger(__name__)


@dataclass
class ScrapedContent:
    """Represents scraped content from a web page."""
    url: str
    title: str
    content: str
    metadata: Dict[str, Any]
    links: List[str] = None
    
    def __post_init__(self):
        if self.links is None:
            self.links = []


class RobotChecker:
    """Helper class to check robots.txt compliance."""
    
    def __init__(self):
        self._cache = {}
    
    def can_fetch(self, url: str, user_agent: str = "*") -> bool:
        """Check if URL can be fetched according to robots.txt."""
        try:
            parsed = urlparse(url)
            base_url = f"{parsed.scheme}://{parsed.netloc}"
            robots_url = urljoin(base_url, "/robots.txt")
            
            if robots_url not in self._cache:
                rp = RobotFileParser()
                rp.set_url(robots_url)
                try:
                    rp.read()
                    self._cache[robots_url] = rp
                except:
                    # If can't read robots.txt, assume allowed
                    return True
            
            return self._cache[robots_url].can_fetch(user_agent, url)
        except:
            # If anything goes wrong, assume allowed
            return True


class WebScraper:
    """Web scraper for extracting content from websites."""
    
    def __init__(self, config: Config):
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': config.web_scraping.user_agent
        })
        
        self.robot_checker = RobotChecker() if config.web_scraping.respect_robots_txt else None
        self.visited_urls: Set[str] = set()
        
        # Chrome options for Selenium
        self.chrome_options = Options()
        self.chrome_options.add_argument("--headless")
        self.chrome_options.add_argument("--no-sandbox")
        self.chrome_options.add_argument("--disable-dev-shm-usage")
        self.chrome_options.add_argument("--disable-gpu")
        self.chrome_options.add_argument("--window-size=1920,1080")
        self.chrome_options.add_argument(f"--user-agent={config.web_scraping.user_agent}")
    
    def scrape_url(self, url: str, use_selenium: bool = False) -> Optional[ScrapedContent]:
        """
        Scrape content from a single URL.
        
        Args:
            url: URL to scrape
            use_selenium: Whether to use Selenium for dynamic content
            
        Returns:
            ScrapedContent object or None if scraping failed
        """
        if url in self.visited_urls:
            logger.info(f"URL already visited: {url}")
            return None
        
        if self.robot_checker and not self.robot_checker.can_fetch(url, self.config.web_scraping.user_agent):
            logger.info(f"Robots.txt disallows scraping: {url}")
            return None
        
        try:
            if use_selenium:
                content = self._scrape_with_selenium(url)
            else:
                content = self._scrape_with_requests(url)
            
            if content:
                self.visited_urls.add(url)
                # Add delay between requests
                time.sleep(self.config.web_scraping.delay_between_requests)
            
            return content
            
        except Exception as e:
            logger.error(f"Failed to scrape {url}: {e}")
            return None
    
    def _scrape_with_requests(self, url: str) -> Optional[ScrapedContent]:
        """Scrape URL using requests library."""
        try:
            response = self.session.get(
                url,
                timeout=self.config.web_scraping.timeout,
                allow_redirects=True
            )
            response.raise_for_status()
            
            return self._parse_html_content(url, response.text, response.headers)
            
        except requests.RequestException as e:
            logger.error(f"Request failed for {url}: {e}")
            return None
    
    def _scrape_with_selenium(self, url: str) -> Optional[ScrapedContent]:
        """Scrape URL using Selenium for dynamic content."""
        driver = None
        try:
            driver = webdriver.Chrome(options=self.chrome_options)
            driver.set_page_load_timeout(self.config.web_scraping.timeout)
            
            driver.get(url)
            
            # Wait for page to load
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            
            # Get page source after JavaScript execution
            html_content = driver.page_source
            
            return self._parse_html_content(url, html_content)
            
        except (TimeoutException, WebDriverException) as e:
            logger.error(f"Selenium scraping failed for {url}: {e}")
            return None
        finally:
            if driver:
                driver.quit()
    
    def _parse_html_content(self, url: str, html_content: str, headers: Dict = None) -> Optional[ScrapedContent]:
        """Parse HTML content and extract relevant information."""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Extract title
            title = ""
            title_tag = soup.find('title')
            if title_tag:
                title = title_tag.get_text().strip()
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "header", "footer"]):
                script.decompose()
            
            # Extract main content
            content_text = ""
            
            # Try to find main content areas
            main_content = soup.find('main') or soup.find('article') or soup.find('div', class_='content')
            if main_content:
                content_text = main_content.get_text()
            else:
                # Fallback to body content
                body = soup.find('body')
                if body:
                    content_text = body.get_text()
            
            # Clean up the text
            content_text = self._clean_text(content_text)
            
            if not content_text.strip():
                logger.warning(f"No content extracted from {url}")
                return None
            
            # Extract links
            links = []
            for link in soup.find_all('a', href=True):
                absolute_url = urljoin(url, link['href'])
                if self._is_valid_url(absolute_url):
                    links.append(absolute_url)
            
            # Extract metadata
            metadata = {
                'url': url,
                'title': title,
                'content_length': len(content_text),
                'num_links': len(links),
                'scraped_at': time.time(),
                'domain': urlparse(url).netloc,
            }
            
            # Add meta tags
            meta_description = soup.find('meta', attrs={'name': 'description'})
            if meta_description:
                metadata['description'] = meta_description.get('content', '')
            
            meta_keywords = soup.find('meta', attrs={'name': 'keywords'})
            if meta_keywords:
                metadata['keywords'] = meta_keywords.get('content', '')
            
            # Add headers info if available
            if headers:
                metadata['content_type'] = headers.get('content-type', '')
                metadata['content_length_header'] = headers.get('content-length', '')
            
            return ScrapedContent(
                url=url,
                title=title,
                content=content_text,
                metadata=metadata,
                links=links
            )
            
        except Exception as e:
            logger.error(f"Failed to parse HTML content from {url}: {e}")
            return None
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        import re
        
        # Replace multiple whitespace with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that might interfere
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)
        
        return text.strip()
    
    def _is_valid_url(self, url: str) -> bool:
        """Check if URL is valid and should be scraped."""
        try:
            parsed = urlparse(url)
            
            # Must have scheme and netloc
            if not parsed.scheme or not parsed.netloc:
                return False
            
            # Only HTTP/HTTPS
            if parsed.scheme not in ['http', 'https']:
                return False
            
            # Skip common file extensions that aren't web pages
            skip_extensions = {
                '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
                '.zip', '.tar', '.gz', '.rar', '.7z',
                '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.svg',
                '.mp4', '.avi', '.mov', '.wmv', '.flv',
                '.mp3', '.wav', '.ogg', '.flac',
                '.css', '.js', '.xml', '.json'
            }
            
            path = parsed.path.lower()
            if any(path.endswith(ext) for ext in skip_extensions):
                return False
            
            return True
            
        except:
            return False
    
    def scrape_website(self, start_url: str, max_depth: int = None, max_pages: int = None) -> List[ScrapedContent]:
        """
        Scrape an entire website starting from a URL.
        
        Args:
            start_url: Starting URL to scrape
            max_depth: Maximum depth to crawl (None for config default)
            max_pages: Maximum number of pages to scrape (None for config default)
            
        Returns:
            List of ScrapedContent objects
        """
        if max_depth is None:
            max_depth = self.config.web_scraping.max_depth
        if max_pages is None:
            max_pages = self.config.web_scraping.max_pages_per_domain
        
        scraped_content = []
        urls_to_visit = [(start_url, 0)]  # (url, depth)
        start_domain = urlparse(start_url).netloc
        
        logger.info(f"Starting website scrape from {start_url} (max_depth={max_depth}, max_pages={max_pages})")
        
        while urls_to_visit and len(scraped_content) < max_pages:
            current_url, depth = urls_to_visit.pop(0)
            
            if depth > max_depth:
                continue
            
            if current_url in self.visited_urls:
                continue
            
            # Only stay within the same domain
            if urlparse(current_url).netloc != start_domain:
                continue
            
            logger.info(f"Scraping {current_url} (depth {depth})")
            
            content = self.scrape_url(current_url)
            if content:
                scraped_content.append(content)
                
                # Add found links to the queue for next depth level
                if depth < max_depth:
                    for link in content.links:
                        if link not in self.visited_urls and urlparse(link).netloc == start_domain:
                            urls_to_visit.append((link, depth + 1))
            
            # Respect the delay between requests
            if len(scraped_content) < max_pages and urls_to_visit:
                time.sleep(self.config.web_scraping.delay_between_requests)
        
        logger.info(f"Scraped {len(scraped_content)} pages from {start_domain}")
        return scraped_content
    
    def scrape_urls(self, urls: List[str], use_selenium: bool = False) -> List[ScrapedContent]:
        """
        Scrape content from a list of URLs.
        
        Args:
            urls: List of URLs to scrape
            use_selenium: Whether to use Selenium for all URLs
            
        Returns:
            List of ScrapedContent objects
        """
        scraped_content = []
        
        for url in urls:
            logger.info(f"Scraping {url}")
            content = self.scrape_url(url, use_selenium=use_selenium)
            if content:
                scraped_content.append(content)
        
        return scraped_content
    
    def reset_visited_urls(self):
        """Reset the set of visited URLs."""
        self.visited_urls.clear()


class WebScraperFactory:
    """Factory class for creating web scrapers."""
    
    @staticmethod
    def create_scraper(config: Config) -> WebScraper:
        """Create a web scraper instance."""
        return WebScraper(config)
    
    @staticmethod
    def scrape_single_url(url: str, config: Config, use_selenium: bool = False) -> Optional[ScrapedContent]:
        """
        Convenience method to scrape a single URL.
        
        Args:
            url: URL to scrape
            config: Configuration object
            use_selenium: Whether to use Selenium
            
        Returns:
            ScrapedContent object or None
        """
        scraper = WebScraper(config)
        return scraper.scrape_url(url, use_selenium=use_selenium)


# Example usage
if __name__ == "__main__":
    from ..utils.config import load_config
    
    config = load_config()
    scraper = WebScraper(config)
    
    # Test scraping a single URL
    content = scraper.scrape_url("https://example.com")
    if content:
        print(f"Title: {content.title}")
        print(f"Content length: {len(content.content)}")
        print(f"Number of links: {len(content.links)}")
    else:
        print("Failed to scrape content")
