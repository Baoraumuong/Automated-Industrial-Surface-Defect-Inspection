import os
from pathlib import Path
import kagglehub

# Resolve path relative to your project root (C:\Users\Admin\Desktop\DL\project)
target_dir = Path("dataset/raw")
target_dir.mkdir(parents=True, exist_ok=True)

dataset_path = kagglehub.dataset_download(
    "kaustubhdikshit/neu-surface-defect-database",
    output_dir=str(target_dir),
)

print("Dataset saved to:", dataset_path)
print("Contents:", os.listdir(dataset_path))