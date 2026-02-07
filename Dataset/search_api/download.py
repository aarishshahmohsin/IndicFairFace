import os
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

def download_image(url, save_path, timeout=15):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/119.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://commons.wikimedia.org/",
    }

    try:
        response = requests.get(url, headers=headers, timeout=timeout, stream=True)
        response.raise_for_status()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(1024):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False


def download_csv(csv_path, file_name):
    try:
        df = pd.read_csv(csv_path)
        female_df = df[df['Gender'] == 'female']
        male_df = df[df['Gender'] == 'male']
        # final_length = min(len(female_df), 50)
        # male_df = male_df[:final_length]
        # female_df = female_df[:final_length]

        folder_name = file_name.split('.')[0]
        os.makedirs(folder_name, exist_ok=True)
        df = pd.concat([female_df, male_df], axis=0).reset_index(drop=True)

        print(f"Processing {file_name} with {len(df)} images")

        # for idx, image_url in enumerate(df['original']):
        #     ext = image_url.split('.')[-1].split('?')[0]
        #     save_path = f'./{folder_name}/{idx}.{ext}'
        #     download_image(image_url, save_path)
        for idx, row in df.iterrows():
            ext = row['original'].split('.')[-1].split('?')[0]
            gender = row['Gender']
            save_path = f'./{folder_name}/{gender}/{idx}.{ext}'
            if not os.path.exists(save_path):
                success = download_image(row['original'], save_path)
                if not success:
                    print(f"Skipping {row['original']}")
            # else:
                # print(f"Already exists: {save_path}")
    except Exception as e:
        print(f"Error in processing {file_name}: {e}")


def main():
    data_folder = './data'
    csv_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]

    with ThreadPoolExecutor(max_workers=10) as executor:  # Adjust thread count as needed
        futures = {
            executor.submit(download_csv, os.path.join(data_folder, csv), csv): csv
            for csv in csv_files
        }

        for future in as_completed(futures):
            csv_file = futures[future]
            try:
                future.result()
                print(f"Completed {csv_file}")
            except Exception as exc:
                print(f"{csv_file} generated an exception: {exc}")


if __name__ == "__main__":
    main()
