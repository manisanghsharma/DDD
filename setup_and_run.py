#!/usr/bin/env python3
"""
Setup script for Driver Drowsiness Detection
This script helps download and prepare the dataset
"""

import os
import subprocess
import sys
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError:
        print("❌ Failed to install requirements. Please install manually:")
        print("pip install -r requirements.txt")
        return False
    return True

def setup_kaggle():
    """Setup Kaggle API"""
    print("\n📋 Kaggle API Setup Instructions:")
    print("1. Go to https://www.kaggle.com/account")
    print("2. Click 'Create New API Token' to download kaggle.json")
    print("3. Place kaggle.json in ~/.kaggle/ directory")
    print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
    
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_file = kaggle_dir / "kaggle.json"
    
    if kaggle_file.exists():
        print("✅ Kaggle credentials found!")
        return True
    else:
        print("❌ Kaggle credentials not found. Please set them up first.")
        return False

def download_dataset():
    """Download the drowsiness dataset"""
    print("\n📥 Downloading dataset...")
    try:
        # Create dataset directory
        os.makedirs("drowsiness_dataset", exist_ok=True)
        
        # Download using kaggle API
        subprocess.check_call([
            "kaggle", "datasets", "download", 
            "-d", "ismailnasri20/driver-drowsiness-dataset-ddd",
            "-p", "drowsiness_dataset"
        ])
        
        # Extract the dataset
        import zipfile
        zip_files = list(Path("drowsiness_dataset").glob("*.zip"))
        if zip_files:
            with zipfile.ZipFile(zip_files[0], 'r') as zip_ref:
                zip_ref.extractall("drowsiness_dataset")
            # Remove zip file
            zip_files[0].unlink()
            print("✅ Dataset downloaded and extracted!")
            return True
        else:
            print("❌ No zip file found after download")
            return False
            
    except subprocess.CalledProcessError:
        print("❌ Failed to download dataset using Kaggle API")
        print("Please download manually from:")
        print("https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd")
        return False

def check_dataset_structure():
    """Check if dataset has correct structure"""
    dataset_path = Path("drowsiness_dataset")
    expected_folders = ["alert", "drowsy", "sleepy", "yawn"]
    
    if not dataset_path.exists():
        return False
    
    # Look for class folders in any subdirectory
    found_folders = []
    for folder in dataset_path.rglob("*"):
        if folder.is_dir() and folder.name.lower() in [f.lower() for f in expected_folders]:
            found_folders.append(folder.name.lower())
    
    if len(set(found_folders)) >= 2:  # At least 2 classes found
        print(f"✅ Dataset structure looks good! Found classes: {set(found_folders)}")
        return True
    else:
        print("❌ Dataset structure not as expected.")
        print("Expected folders: alert, drowsy, sleepy, yawn")
        print("Please organize your dataset accordingly.")
        return False

def main():
    """Main setup function"""
    print("🚗 Driver Drowsiness Detection Setup")
    print("=" * 40)
    
    # Install requirements
    if not install_requirements():
        return
    
    # Setup Kaggle
    kaggle_setup = setup_kaggle()
    
    # Download dataset if Kaggle is set up
    if kaggle_setup:
        download_success = download_dataset()
    else:
        print("\n📁 Manual Dataset Setup:")
        print("1. Download from: https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd")
        print("2. Extract to 'drowsiness_dataset' folder")
        download_success = False
    
    # Check dataset structure
    if check_dataset_structure():
        print("\n🎉 Setup complete! You can now run:")
        print("python driver_drowsiness_detection.py")
    else:
        print("\n⚠️  Please fix dataset structure before running the main script.")

if __name__ == "__main__":
    main()