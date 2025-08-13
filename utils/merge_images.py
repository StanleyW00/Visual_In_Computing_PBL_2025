import os
import shutil

# Define input and output directories
part1 = 'raw_data/HAM10000_images_part_1'
part2 = 'raw_data/HAM10000_images_part_2'
output = 'raw_data/all_images'

# Ensure the output directory exists
os.makedirs(output, exist_ok=True)

def copy_images(folder):
    for filename in os.listdir(folder):
        if filename.endswith('.jpg'):
            src = os.path.join(folder, filename)
            dst = os.path.join(output, filename)
            if not os.path.exists(dst):  # avoid duplicate copy
                shutil.copyfile(src, dst)

copy_images(part1)
copy_images(part2)

print("✅ All images copied to:", output)
