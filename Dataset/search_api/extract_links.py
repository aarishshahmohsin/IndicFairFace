import os
import pandas as pd
from dotenv import load_dotenv
from serpapi import search

load_dotenv()
API_KEY = os.getenv("API_KEY")

# Mapping file base names to official state / UT names
STATE_UT_NAMES = {
    "andhra_pradesh": "Andhra Pradesh",
    "arunachal_pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chhattisgarh": "Chhattisgarh",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal_pradesh": "Himachal Pradesh",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "madhya_pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizoram": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil_nadu": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttar_pradesh": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "west_bengal": "West Bengal",
    # Union Territories
    "andaman_nicobar": "Andaman and Nicobar Islands",
    "chandigarh": "Chandigarh",
    "dadra_nagar_haveli_daman_diu": "Dadra and Nagar Haveli and Daman and Diu",
    "delhi": "Delhi",
    "jammu_kashmir": "Jammu and Kashmir",
    "ladakh": "Ladakh",
    "lakshadweep": "Lakshadweep",
    "puducherry": "Puducherry"
}

def serpapi_download(query, num=50):
    """Search Google Images via SerpAPI with pagination."""
    all_results = []
    for start_index in range(0, num, 50):  # paginate in steps of 100
        params = {
            "engine": "google_images",
            "q": query,
            "tbs": "il:cl",  # labeled for reuse
            "device": "desktop",
            "api_key": API_KEY,
            "num": 50,
            "start": start_index
        }
        try:
            results = search(params)
            images = results.data.get('images_results', [])
            if not images:
                break  # stop if no more results
            all_results.extend(images)
        except Exception as e:
            print(f"Error fetching images at start={start_index} for '{query}': {e}")
            break
    return all_results

def process_state(state_name):
    try:
        print(f"Searching images for: {state_name}")

        # Female search
        female_results = serpapi_download(f"{state_name} Woman Face")
        for item in female_results:
            item['Gender'] = 'female'
            item['State/UT'] = state_name

        # Male search
        male_results = serpapi_download(f"{state_name} Man Face")
        for item in male_results:
            item['Gender'] = 'male'
            item['State/UT'] = state_name

        combined_results = female_results + male_results
        if combined_results:
            combined_results = pd.DataFrame(combined_results)
            combined_results = combined_results[['original', 'Gender', 'State/UT']]
            out_csv = f"./data/{state_name.replace(' ', '_').lower()}_images.csv"
            combined_results.to_csv(out_csv, index=False)
            print(f"Saved {len(combined_results)} results to {out_csv}")
        else:
            print(f"No results found for {state_name}")

    except Exception as e:
        print(f"Error processing {state_name}: {e}")

def main():
    for _, state_name in STATE_UT_NAMES.items():
        process_state(state_name)

if __name__ == "__main__":
    main()
