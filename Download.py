from huggingface_hub import snapshot_download
import os

# Create custom dir if needed
local_dir = r"D:\Models\llama-3.1-8b-instruct"
os.makedirs(local_dir, exist_ok=True)

# Download (or resume if partial)
snapshot_download(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    local_dir=local_dir,
    local_dir_use_symlinks=False,  # Full copy, no links
    resume_download=True  # Resumes if interrupted
)
print(f"Model downloaded to {local_dir}")