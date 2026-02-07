import os
import csv

root_dir = "/home/aarish/final_dataset/balanced_dataset"
output_csv = "faces_metadata.csv"

rows = []

for state_folder in os.listdir(root_dir):
    state_path = os.path.join(root_dir, state_folder)
    if not os.path.isdir(state_path):
        continue
    
    # Extract state from folder name (before "_images")
    state = state_folder.replace("_images", "")

    for gender in ["male", "female"]:
        gender_path = os.path.join(state_path, gender)
        if not os.path.isdir(gender_path):
            continue
        
        for img_file in os.listdir(gender_path):
            if img_file.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(gender_path, img_file)
                rows.append([img_path, gender, state])

# Write CSV
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "gender", "state"])
    writer.writerows(rows)

print(f"CSV saved to {output_csv} with {len(rows)} rows")
