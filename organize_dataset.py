import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split

# Load metadata
metadata = pd.read_csv("HAM10000_metadata.csv")

# Image folder
image_dir = "HAM10000_images"

# Output dataset folder
base_dir = "dataset"

# Create train and test folders
for split in ["train", "test"]:
    for label in metadata['dx'].unique():
        os.makedirs(os.path.join(base_dir, split, label), exist_ok=True)

# Split data
train_df, test_df = train_test_split(metadata, test_size=0.2, random_state=42)

# Function to copy images
def copy_images(dataframe, split):
    for _, row in dataframe.iterrows():
        image_name = row['image_id'] + ".jpg"
        label = row['dx']
        src = os.path.join(image_dir, image_name)
        dst = os.path.join(base_dir, split, label, image_name)
        if os.path.exists(src):
            shutil.copy(src, dst)

# Copy train and test images
copy_images(train_df, "train")
copy_images(test_df, "test")

print("Dataset organized into train and test folders successfully!")