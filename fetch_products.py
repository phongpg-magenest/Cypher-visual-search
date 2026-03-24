"""
Fetch all products + images from cypher.izysync.com via Magento 2 REST API (OAuth1).
Saves to data/products.json
"""

import json
import time
from pathlib import Path

import requests
from requests_oauthlib import OAuth1

# OAuth credentials (from Magento Admin → System → Integrations)
CONSUMER_KEY = "yjp88wp9ueypyhh7eubw7p7chv3x3lye"
CONSUMER_SECRET = "a8qfsdvasfsj2rxcstnelufp490c2ojc"
ACCESS_TOKEN = "t0a3h89jntpmjardfhb9skg79dkuqu8f"
ACCESS_TOKEN_SECRET = "v4mu2dmgw0dlp4yrdjnqhbx8825869mj"

BASE_URL = "https://cypher.izysync.com"
MEDIA_BASE = f"{BASE_URL}/media/catalog/product"
OUTPUT_FILE = Path("data/products.json")
PAGE_SIZE = 100


def make_auth():
    return OAuth1(
        CONSUMER_KEY, CONSUMER_SECRET,
        ACCESS_TOKEN, ACCESS_TOKEN_SECRET,
        signature_method="HMAC-SHA256",
    )


def fetch_page(page: int) -> dict:
    url = (
        f"{BASE_URL}/rest/V1/products"
        f"?searchCriteria[pageSize]={PAGE_SIZE}"
        f"&searchCriteria[currentPage]={page}"
        f"&fields=total_count,items[sku,name,price,status,custom_attributes,media_gallery_entries]"
    )
    r = requests.get(url, auth=make_auth(), timeout=30)
    r.raise_for_status()
    return r.json()


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Get total count
    first = fetch_page(1)
    total = first["total_count"]
    total_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
    print(f"Total products: {total} ({total_pages} pages)")

    products = []

    for page in range(1, total_pages + 1):
        data = first if page == 1 else fetch_page(page)
        items = data.get("items", [])

        for item in items:
            images = []
            for entry in item.get("media_gallery_entries", []):
                if entry.get("media_type") == "image" and not entry.get("disabled"):
                    file_path = entry["file"]
                    img_url = f"{MEDIA_BASE}{file_path}"
                    images.append({
                        "url": img_url,
                        "position": entry.get("position", 0),
                        "types": entry.get("types", []),
                    })

            # Sort by position, main image first
            images.sort(key=lambda x: x["position"])

            # Extract url_key from custom_attributes
            url_key = None
            for attr in item.get("custom_attributes", []):
                if attr.get("attribute_code") == "url_key":
                    url_key = attr.get("value")
                    break
            product_url = f"{BASE_URL}/{url_key}.html" if url_key else None

            products.append({
                "sku": item.get("sku"),
                "name": item.get("name"),
                "price": item.get("price"),
                "status": item.get("status"),  # 1=enabled, 2=disabled
                "product_url": product_url,
                "images": [img["url"] for img in images],
                "main_image": images[0]["url"] if images else None,
            })

        print(f"  Page {page}/{total_pages}: {len(items)} products (total so far: {len(products)})")

        if page < total_pages:
            time.sleep(0.2)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(products, f, ensure_ascii=False, indent=2)

    with_images = sum(1 for p in products if p["images"])
    total_images = sum(len(p["images"]) for p in products)
    print(f"\nDone! {len(products)} products, {with_images} with images, {total_images} total images")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
