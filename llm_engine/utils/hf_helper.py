
import os
import json
import requests
from pathlib import Path


def download_from_huggingface(repo_id, filename, dest_path, revision="main"):
    base_url = "https://huggingface.co"
    url = f"{base_url}/{repo_id}/resolve/{revision}/{filename}"
    Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    
    if os.path.exists(dest_path):
        print(f"File already exists: {dest_path}")
    else:
        print(f"Downloading {url} to {dest_path}...")
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    return dest_path


def read_weights_file(repo_dir):
    from safetensors.torch import load_file  
    weights_dict = {}
    if os.path.exists(repo_dir):
        weights_dict = load_file(repo_dir)
    return weights_dict

def download_from_huggingface_from_snapshots(repo_id, local_dir):
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors.torch import load_file  # or your preferred loader

    if not os.path.exists(local_dir):
        repo_dir = snapshot_download(repo_id=repo_id, local_dir=local_dir)
    else:
        repo_dir = local_dir

    index_path = os.path.join(repo_dir, "model.safetensors.index.json")
    single_file_path = os.path.join(repo_dir, "model.safetensors")

    if os.path.exists(index_path):
        # Multi-shard model
        with open(index_path, "r") as f:
            index = json.load(f)

        weights_dict = {}
        for filename in set(index["weight_map"].values()):
            shard_path = os.path.join(repo_dir, filename)
            shard = load_file(shard_path)
            weights_dict.update(shard)
    elif os.path.exists(single_file_path):
        # Single-shard model
        weights_file = hf_hub_download(
            repo_id=repo_id,
            filename="model.safetensors",
            local_dir=local_dir,
        )
        weights_dict = load_file(weights_file)
    else:
        raise FileNotFoundError("No model.safetensors or model.safetensors.index.json found.")

    return weights_dict


def from_hf_pretrained(model_cls, model_config, repo_id):
    # replace / with _ in repo_id for local dir naming
    repo_id_sanitized = repo_id.replace("/", "_") 

    # Download HF safetensors and map into our architecture.
    weights = download_from_huggingface_from_snapshots(
        repo_id=repo_id,
        local_dir=f"checkpoints/{repo_id_sanitized}",
    )
    model = model_cls.from_local(repo_id, model_config, weights)
    return model
