import os
import time
import requests
import pandas as pd
import urllib.parse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def create_session():
    """Create a requests session with retry strategy and proper headers."""
    session = requests.Session()
    
    # Retry strategy
    retry_strategy = Retry(
        total=3,
        status_forcelist=[429, 500, 502, 503, 504],
        backoff_factor=1
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    # Better headers
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    })
    
    return session


def resolve_commons_url(url, session, timeout=15):
    """
    Resolve a Wikimedia Commons FilePath URL to a direct upload.wikimedia.org URL.
    """
    if "Special:FilePath/" in url:
        filename = url.split("Special:FilePath/")[-1]
        filename = urllib.parse.unquote(filename)
    else:
        # Already direct
        return url

    api = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "titles": "File:" + filename,
        "prop": "imageinfo",
        "iiprop": "url",
        "format": "json"
    }

    try:
        r = session.get(api, params=params, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        pages = data.get("query", {}).get("pages", {})
        for _, v in pages.items():
            if "imageinfo" in v and v["imageinfo"]:
                direct_url = v["imageinfo"][0]["url"]
                print(f"Resolved: {url} -> {direct_url}")
                return direct_url
    except Exception as e:
        print(f"Failed to resolve {url}: {e}")
    
    return url  # fallback


def download_image(url, save_path, session, timeout=30, retries=3, backoff=2):
    """
    Download image with retry/backoff using session.
    """
    for attempt in range(1, retries + 1):
        try:
            # Add referer for the specific request
            headers = {"Referer": "https://commons.wikimedia.org/"}
            
            response = session.get(
                url,
                headers=headers,
                timeout=timeout,
                stream=True,
                allow_redirects=True  # Explicitly allow redirects
            )
            response.raise_for_status()

            # Check if we got actual image content
            content_type = response.headers.get('content-type', '')
            if not content_type.startswith('image/'):
                print(f"[WARNING] {url} returned content-type: {content_type}")
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:  # filter out keep-alive chunks
                        f.write(chunk)

            file_size = os.path.getsize(save_path)
            print(f"[OK] {url} -> {save_path} ({file_size} bytes)")
            return True

        except requests.exceptions.RequestException as e:
            print(f"[{attempt}/{retries}] Request failed: {url} → {e}")
            if attempt < retries:
                time.sleep(backoff * attempt)
            else:
                return False
        except Exception as e:
            print(f"[{attempt}/{retries}] Unexpected error: {url} → {e}")
            if attempt < retries:
                time.sleep(backoff * attempt)
            else:
                return False


def test_single_url(url):
    """Test downloading a single URL for debugging."""
    session = create_session()
    resolved = resolve_commons_url(url, session)
    print(f"Testing URL: {resolved}")
    
    # Try to get just the headers first
    try:
        response = session.head(resolved, timeout=10)
        print(f"HEAD response: {response.status_code}")
        print(f"Headers: {dict(response.headers)}")
    except Exception as e:
        print(f"HEAD request failed: {e}")
    
    # Now try to download
    success = download_image(resolved, "./test_image.jpg", session)
    return success


def download_csv(csv_path, file_name):
    """Download images from CSV with improved error handling."""
    df = pd.read_csv(csv_path)
    female_df = df[df['Gender'] == 'female']
    male_df = df[df['Gender'] == 'male']
    male_df = male_df[:len(female_df)]

    folder_name = file_name.split('.')[0]
    os.makedirs(folder_name, exist_ok=True)
    df = pd.concat([female_df, male_df], axis=0)

    # Create session once for all downloads
    session = create_session()
    
    success_count = 0
    total_count = len(df)
    
    for idx, row in df.iterrows():
        image_url = row['image']
        gender = row['Gender']
        
        # Get file extension from URL, fallback to jpg
        try:
            fmt = image_url.split('.')[-1].lower()
            if fmt not in ['jpg', 'jpeg', 'png', 'gif', 'webp']:
                fmt = 'jpg'
        except:
            fmt = 'jpg'

        # Ensure gender directory exists
        gender_dir = f'./{folder_name}/{gender}'
        os.makedirs(gender_dir, exist_ok=True)
        
        save_path = f'{gender_dir}/{idx}.{fmt}'
        
        # Skip if file already exists
        if os.path.exists(save_path):
            print(f"[SKIP] {save_path} already exists")
            success_count += 1
            continue

        print(f"Processing {idx}: {image_url}")
        resolved_url = resolve_commons_url(image_url, session)
        
        if download_image(resolved_url, save_path, session):
            success_count += 1
        
        # Add delay between downloads to be respectful
        time.sleep(1)
    
    print(f"\nCompleted {csv_path}: {success_count}/{total_count} images downloaded")


if __name__ == "__main__":
    # Uncomment to test a single URL first:
    # test_url = "your_test_url_here"
    # test_single_url(test_url)
    
    csvs = os.listdir('./data')
    for cs in csvs:
        if cs.endswith('.csv'):  # Only process CSV files
            print(f"\n=== Processing {cs} ===")
            download_csv(f'./data/{cs}', cs)