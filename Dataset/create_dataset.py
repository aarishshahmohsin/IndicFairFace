import os
import random
import shutil
from pathlib import Path
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Paths
wikimedia_dir = Path("/home/aarish/final_dataset/faces512_wikimedia")
search_api_dir = Path("/home/aarish/final_dataset/faces512_search_api")
output_dir = Path("balanced_dataset")
output_dir.mkdir(parents=True, exist_ok=True)

# --- Helpers ---

# Normalize function: lower + space → underscore + strip trailing "image"
def normalize_state(state_name: str) -> str:
    state_name = state_name.lower().replace(" ", "_")
    if state_name.endswith("_images"):
        state_name = state_name[:-7]  # remove "_images"
    elif state_name.endswith("_image"):
        state_name = state_name[:-6]  # remove "_image"
    elif state_name.endswith("images"):
        state_name = state_name[:-6]  # remove "images"
    return state_name.strip("_")

# Robust augmentation pipeline
augment = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),   # horizontal flip
    transforms.RandomRotation(degrees=15),    # small rotation
    transforms.ColorJitter(                   # mild color changes
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.02
    ),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),  # slight crop
])

# Ensure 100 images per gender per state
def process_state(state, gender):
    state_norm = normalize_state(state)

    # Collect wikimedia + search_api images
    wikimedia_images = list((wikimedia_dir / state / gender).glob("*"))
    search_api_images = list((search_api_dir / state / gender).glob("*"))

    all_images = []
    out_folder = output_dir / state_norm / gender
    out_folder.mkdir(parents=True, exist_ok=True)

    # Case 1: Enough wikimedia images → just sample 100
    if len(wikimedia_images) >= 100:
        all_images = random.sample(wikimedia_images, 100)

    else:
        # Start with all wikimedia images
        all_images = wikimedia_images.copy()
        remaining = 100 - len(all_images)

        # Add from search_api
        take_from_search = min(remaining, len(search_api_images))
        if take_from_search > 0:
            all_images.extend(random.sample(search_api_images, take_from_search))
        remaining -= take_from_search

        # Augment only if still < 100 and we have at least one base image
        if remaining > 0 and len(all_images) > 0:
            for i in range(remaining):
                base_img = random.choice(all_images)
                try:
                    img = Image.open(base_img).convert("RGB")
                    aug_img = augment(img)
                    out_path = out_folder / f"aug_{i}_{Path(base_img).name}"
                    aug_img.save(out_path)
                except Exception as e:
                    print(f"Augmentation failed for {base_img}: {e}")

    # Save original sampled images
    for img_path in all_images:
        try:
            shutil.copy(img_path, out_folder / Path(img_path).name)
        except Exception as e:
            print(f"Copy failed for {img_path}: {e}")

# Main loop over states and genders
def build_dataset():
    states = set([p.name for p in wikimedia_dir.iterdir() if p.is_dir()] +
                 [p.name for p in search_api_dir.iterdir() if p.is_dir()])

    genders = ["male", "female"]

    for state in tqdm(states, desc="Processing states"):
        for gender in genders:
            try:
                process_state(state, gender)
            except Exception as e:
                print(f"Error processing {state}/{gender}: {e}")

if __name__ == "__main__":
    build_dataset()
