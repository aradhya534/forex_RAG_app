
import requests
from bs4 import BeautifulSoup
import json
import re


HEADERS = {
    "User-Agent": "Mozilla/5.0"
}


def clean_text(element):
    for tag in element.select(
        "script, style, nav, footer, header, "
        "button, form, aside"
    ):
        tag.decompose()

    paragraphs = element.find_all(["p", "li"])

    lines = []
    for p in paragraphs:
        line = p.get_text(" ", strip=True)
        if line.startswith("The President of the ECB will comment"):
            break      # everything after this is footer
        if not line or line.startswith(("Share", "PRESS RELEASE",
                                        "For release at", "Implementation Note")):
            continue   # skip just this line
        lines.append(line)

    text = "\n".join(lines)
    text = text.replace("\xa0", " ")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()

from datetime import datetime

def normalise_date(value):
    for fmt in ("%B %d, %Y", "%d %B %Y"):
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass   # try the next format
    raise ValueError(f"Unknown date: {value}")


def scrape_federal_reserve(url):
    response = requests.get(
        url, headers=HEADERS, timeout=20
    )
    response.raise_for_status()
    response.encoding = "utf-8"

    soup = BeautifulSoup(response.text, "lxml")

    title = soup.select_one("div#article h3")
    article = soup.select_one("div#article")

    if not title or not article:
        raise ValueError("Article not found")

    date = article.find(string=re.compile(
        r"(January|February|March|April|May|June|"
        r"July|August|September|October|November|December)"
    ))

    return {
        "title": title.get_text(strip=True),
        "date": normalise_date(date.strip()) if date else None,
        "bank": "Federal Reserve",
        "text": clean_text(article),
        "url": url
    }


def scrape_ecb(url):
    response = requests.get(
        url, headers=HEADERS, timeout=20
    )
    response.raise_for_status()
    response.encoding = "utf-8"

    soup = BeautifulSoup(response.text, "lxml")

    title = soup.select_one("main h1") or soup.select_one("h1")
    article = soup.select_one("main") or soup.select_one("article")

    if not title or not article:
        raise ValueError("Article not found")

    date = None

    for element in article.find_all(["p", "time"]):
        value = element.get_text(" ", strip=True)

        if re.search(
            r"\d{1,2}\s+(January|February|March|April|May|"
            r"June|July|August|September|October|November|December)"
            r"\s+\d{4}",
            value
        ):
            date = value
            break

    return {
        "title": title.get_text(strip=True),
        "date": normalise_date(date) if date else None,
        "bank": "European Central Bank",
        "text": clean_text(article),
        "url": url
    }


def scrape_url(url):
    if "federalreserve.gov" in url:
        return scrape_federal_reserve(url)

    elif "ecb.europa.eu" in url:
        return scrape_ecb(url)

    else:
        raise ValueError("Unknown bank website")


# Read URLs from file
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Read URLs
URLS_FILE = BASE_DIR / "data" / "urls.txt"

with open(URLS_FILE, "r", encoding="utf-8") as file:
    urls = [
        line.strip()
        for line in file
        if line.strip() and not line.strip().startswith("#")
    ]

results = []

for index, url in enumerate(urls, start=1):
    try:
        data = scrape_url(url)
        results.append(data)
        print(f"[{index}/{len(urls)}] SUCCESS: {url}")

    except Exception as error:
        print(f"[{index}/{len(urls)}] FAILED: {url}")
        print(error)


# Save results
OUTPUT_FILE = BASE_DIR / "data" / "raw_data.json"

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print(f"\nCompleted: {len(results)}/{len(urls)} URLs scraped.")
