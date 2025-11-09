import os
import glob
import shutil

def rename_images(folder_path, start_number=0, prefix='b'):
    """
    Rename all .bmp files in folder to sequential numbering starting from given number
    
    Args:
        folder_path: Path to folder containing images
        start_number: Starting number for renaming (default 0)
        prefix: Prefix for filenames (default 'b')
    """
    # Get all .bmp files sorted by name
    files = sorted(glob.glob(os.path.join(folder_path, '*.bmp')))
    if not files:
        print(f"No .bmp files found in {folder_path}")
        return

    print(f"Found {len(files)} images to rename in {folder_path}")

    # Create temporary directory for safe renaming
    temp_dir = os.path.join(folder_path, 'temp_rename')
    os.makedirs(temp_dir, exist_ok=True)

    try:
        # Copy all files to temporary directory first
        print("Creating safe copies in temporary directory...")
        for file in files:
            shutil.copy2(file, temp_dir)
        
        # Remove original files (now that we have safe copies)
        for file in files:
            try:
                os.remove(file)
            except Exception as e:
                print(f"Error removing {file}: {e}")

        # Rename files sequentially
        print("Starting renaming process...")
        for idx, old_filename in enumerate(sorted(glob.glob(os.path.join(temp_dir, '*.bmp')))):
            new_name = f"{prefix}{(idx + start_number):05d}.bmp"
            old_path = os.path.join(temp_dir, os.path.basename(old_filename))
            new_path = os.path.join(folder_path, new_name)
            
            try:
                shutil.move(old_path, new_path)
                print(f"Renamed {os.path.basename(old_filename)} -> {new_name}")
            except Exception as e:
                print(f"Error renaming {old_filename} to {new_name}: {e}")

    finally:
        # Clean up temporary directory
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                print("Cleaned up temporary directory")
            except Exception as e:
                print(f"Error cleaning up temporary directory: {e}")

if __name__ == '__main__':
    # Path to your folder
    target_dir = './WavingTrees/test'
    
    # Verify directory exists
    if not os.path.exists(target_dir):
        print(f"Error: Directory {target_dir} does not exist")
        exit(1)

    print(f"Starting to rename images in {target_dir}...")
    rename_images(target_dir, start_number=260)
    print("\nAll files renamed successfully!")
