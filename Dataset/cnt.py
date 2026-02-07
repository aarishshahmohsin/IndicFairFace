import os
import pandas as pd

base_dir = "faces512_wikimedia"
# base_dir = "faces512_search_api

data = []

# Loop through each subdirectory (e.g., state1, state2)
for state in os.listdir(base_dir):
    state_path = os.path.join(base_dir, state)
    if not os.path.isdir(state_path):
        continue

    male_dir = os.path.join(state_path, "male")
    female_dir = os.path.join(state_path, "female")

    male_count = len([f for f in os.listdir(male_dir) if os.path.isfile(os.path.join(male_dir, f))]) if os.path.exists(male_dir) else 0
    female_count = len([f for f in os.listdir(female_dir) if os.path.isfile(os.path.join(female_dir, f))]) if os.path.exists(female_dir) else 0
    total = male_count + female_count

    data.append([state, male_count, female_count, total])

# Convert to DataFrame and save to CSV
df = pd.DataFrame(data, columns=["state", "male", "female", "total"])
df.to_csv(f"image_counts_{base_dir}.csv", index=False)

print("Saved counts to image_counts.csv")
