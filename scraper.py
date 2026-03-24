"""
Scrape cypher.izysync.com (Magento 2) for all product images + SKUs.

Steps:
1. Fetch sitemap.xml → extract product URLs
2. For each product page → parse x-magento-init JSON → extract SKU + image URLs
3. Save results to products.json
"""

import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://cypher.izysync.com"
OUTPUT_FILE = Path("data/products.json")
SITEMAP_URL = f"{BASE_URL}/sitemap.xml"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
}
DELAY = 0.5  # seconds between requests


def fetch(url: str, timeout: int = 15) -> Optional[requests.Response]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        return r
    except Exception as e:
        print(f"  [WARN] Failed {url}: {e}")
        return None


def get_product_urls_from_sitemap() -> list[str]:
    """Parse sitemap.xml (and nested sitemaps) for product URLs."""
    print(f"Fetching sitemap: {SITEMAP_URL}")
    r = fetch(SITEMAP_URL)
    if not r:
        return []

    urls = []
    try:
        root = ET.fromstring(r.text)
        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}

        # Check if this is a sitemap index (links to other sitemaps)
        nested = root.findall(".//sm:sitemap/sm:loc", ns)
        if nested:
            for loc in nested:
                sub_url = loc.text.strip()
                print(f"  Fetching sub-sitemap: {sub_url}")
                sub_r = fetch(sub_url)
                if not sub_r:
                    continue
                sub_root = ET.fromstring(sub_r.text)
                for url_loc in sub_root.findall(".//sm:url/sm:loc", ns):
                    urls.append(url_loc.text.strip())
                time.sleep(DELAY)
        else:
            # Flat sitemap
            for url_loc in root.findall(".//sm:url/sm:loc", ns):
                urls.append(url_loc.text.strip())
    except ET.ParseError as e:
        print(f"  [WARN] XML parse error: {e}")

    # Filter to product pages (typically .html pages, not category/cms pages)
    product_urls = [u for u in urls if u.endswith(".html") and "/catalog/product" not in u]
    print(f"Found {len(product_urls)} product URLs from sitemap")
    return product_urls


def get_product_urls_from_categories() -> list[str]:
    """Fallback: crawl category pages to collect product links."""
    print("Crawling category pages for product URLs...")

    # Start from homepage to find nav categories
    r = fetch(BASE_URL)
    if not r:
        return []

    soup = BeautifulSoup(r.text, "html.parser")

    # Find category links from nav
    category_urls = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith(BASE_URL) and not href.endswith(".html"):
            if any(cat in href for cat in ["/women", "/men", "/gear", "/training", "/collections"]):
                category_urls.add(href)
        elif href.startswith("/") and not href.endswith(".html"):
            full = urljoin(BASE_URL, href)
            if any(cat in full for cat in ["/women", "/men", "/gear", "/training"]):
                category_urls.add(full)

    print(f"  Found {len(category_urls)} category URLs")

    product_urls = set()
    for cat_url in list(category_urls)[:20]:  # limit for safety
        page = 1
        while True:
            url = f"{cat_url}?p={page}" if page > 1 else cat_url
            r = fetch(url)
            if not r:
                break

            soup = BeautifulSoup(r.text, "html.parser")

            # Product links on category pages
            found = 0
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.endswith(".html") and BASE_URL in href:
                    product_urls.add(href)
                    found += 1

            if found == 0 or page > 10:
                break

            # Check if there's a next page
            next_page = soup.find("a", class_=re.compile(r"next"))
            if not next_page:
                break
            page += 1
            time.sleep(DELAY)

    print(f"  Found {len(product_urls)} product URLs from categories")
    return list(product_urls)


def parse_magento_init(html: str) -> dict:
    """Extract x-magento-init data from page HTML."""
    soup = BeautifulSoup(html, "html.parser")

    result = {"sku": None, "images": [], "name": None, "url": None, "price": None}

    for script in soup.find_all("script", type="text/x-magento-init"):
        try:
            data = json.loads(script.string)
        except (json.JSONDecodeError, TypeError):
            continue

        # SKU from catalogAddToCart
        for selector, components in data.items():
            for component, config in components.items():
                if isinstance(config, dict):
                    # Extract SKU
                    if "productId" in config or "sku" in config:
                        if not result["sku"] and "sku" in config:
                            result["sku"] = config["sku"]

                    # Extract images from gallery
                    if "mage/gallery/gallery" in component or "gallery" in component.lower():
                        images_data = config.get("data", [])
                        if isinstance(images_data, list):
                            for img in images_data:
                                if isinstance(img, dict):
                                    # Prefer full > img > thumb
                                    img_url = img.get("full") or img.get("img") or img.get("thumb")
                                    if img_url and img_url not in result["images"]:
                                        result["images"].append(img_url)

                    # Also check productId block for sku
                    if "catalogAddToCart" in component:
                        pid = config.get("productId")
                        if pid and not result["sku"]:
                            result["sku"] = str(pid)

    # Also try JSON-LD for product info
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            ld = json.loads(script.string)
            if isinstance(ld, dict) and ld.get("@type") == "Product":
                if not result["name"]:
                    result["name"] = ld.get("name")
                if not result["sku"]:
                    result["sku"] = ld.get("sku")
                if not result["price"]:
                    offers = ld.get("offers", {})
                    if isinstance(offers, dict):
                        result["price"] = offers.get("price")
                # Images from LD+JSON
                ld_images = ld.get("image", [])
                if isinstance(ld_images, str):
                    ld_images = [ld_images]
                for img in ld_images:
                    if img and img not in result["images"]:
                        result["images"].append(img)
        except (json.JSONDecodeError, TypeError):
            continue

    # Fallback: product name from title/h1
    if not result["name"]:
        h1 = soup.find("h1", class_=re.compile(r"product.?title|page.?title", re.I))
        if h1:
            result["name"] = h1.get_text(strip=True)
        else:
            title = soup.find("title")
            if title:
                result["name"] = title.get_text(strip=True).split(" - ")[0]

    return result


def scrape_product(url: str) -> Optional[dict]:
    """Scrape a single product page."""
    r = fetch(url)
    if not r:
        return None

    data = parse_magento_init(r.text)
    data["url"] = url
    data["product_url"] = url

    if not data["images"]:
        print(f"  [WARN] No images found: {url}")

    return data if (data["images"] or data["sku"]) else None


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Load existing data to resume
    existing = {}
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE) as f:
            for item in json.load(f):
                existing[item["url"]] = item
        print(f"Loaded {len(existing)} existing products")

    # Get product URLs
    product_urls = get_product_urls_from_sitemap()
    if not product_urls:
        product_urls = get_product_urls_from_categories()

    if not product_urls:
        print("No product URLs found. Exiting.")
        return

    print(f"\nScraping {len(product_urls)} product pages...")

    products = list(existing.values())
    scraped_count = 0
    skipped_count = 0

    for i, url in enumerate(product_urls):
        if url in existing:
            skipped_count += 1
            continue

        print(f"[{i+1}/{len(product_urls)}] {url}")
        product = scrape_product(url)

        if product:
            products.append(product)
            scraped_count += 1
            print(f"  SKU: {product['sku']}, Images: {len(product['images'])}, Name: {product['name']}")

        # Save incrementally every 10 products
        if scraped_count % 10 == 0 and scraped_count > 0:
            with open(OUTPUT_FILE, "w") as f:
                json.dump(products, f, indent=2, ensure_ascii=False)
            print(f"  [Saved {len(products)} products]")

        time.sleep(DELAY)

    # Final save
    with open(OUTPUT_FILE, "w") as f:
        json.dump(products, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Total: {len(products)} products ({scraped_count} new, {skipped_count} skipped)")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
