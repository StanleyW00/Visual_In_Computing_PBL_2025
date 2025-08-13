import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split

# Paths
metadata_path = 'raw_data/HAM10000_metadata.csv'
image_dir = 'raw_data/all_images/'
output_dir = 'HAM10000_dataset/'  # model script expects ISIC_dataset as the directory name

# Load metadata into a DataFrame
df = pd.read_csv(metadata_path)

# Split into train/val - 80% train, 20% validation
train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['dx'], random_state=42)

def copy_images(df, split):
    for _, row in df.iterrows():
        img_id = row['image_id']
        label = row['dx']
        src = os.path.join(image_dir, img_id + '.jpg') # where the image is now
        dest_dir = os.path.join(output_dir, split, label) # e.g., ISIC_dataset/train/nv/
        os.makedirs(dest_dir, exist_ok=True) # create folder if it doesn't exist
        dst = os.path.join(dest_dir, img_id + '.jpg') # destination file path
        shutil.copyfile(src, dst) # copy the image

copy_images(train_df, 'Train') 
copy_images(val_df, 'Test') 

print("✅ Done: Data copied to ImageFolder structure")
