"""Download the base model into models/base."""

from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "base"
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=MODEL_ID, local_dir=str(DEST))
    print(f"saved {MODEL_ID} to {DEST}")


if __name__ == "__main__":
    main()
