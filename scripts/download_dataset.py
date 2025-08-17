import os
import subprocess
import sys

def download_polyvore_dataset():
    """Download Polyvore Outfits dataset"""
    raw_dir = "data/raw"
    os.makedirs(raw_dir, exist_ok=True)
    
    print("Downloading Polyvore Outfits dataset...")
    
    # Download dataset files
    files = [
        {
            "name": "polyvore_outfits.zip",
            "id": "1ox8GFHG8iMs64iiwITQhJ47dkQ0Q7SBu",
            "description": "Polyvore Outfits dataset"
        }
    ]
    
    for file_info in files:
        file_path = os.path.join(raw_dir, file_info["name"])
        if not os.path.exists(file_path):
            print(f"Downloading {file_info['description']}...")
            subprocess.run([
                "gdown",
                "--id", file_info["id"],
                "-O", file_path
            ], check=True)
        else:
            print(f"{file_info['description']} already exists, skipping download.")
    
    # Extract dataset
    print("Extracting dataset...")
    zip_path = os.path.join(raw_dir, "polyvore_outfits.zip")
    if os.path.exists(zip_path):
        subprocess.run(["unzip", "-o", zip_path, "-d", raw_dir], check=True)
        print("Dataset extracted successfully!")
    else:
        print("Error: Dataset zip file not found!")
        sys.exit(1)

if __name__ == "__main__":
    download_polyvore_dataset() 