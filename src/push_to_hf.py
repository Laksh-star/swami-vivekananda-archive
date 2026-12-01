"""Upload packaged Parquet dataset (or LoRA model adapter) to Hugging Face Hub cleanly with version tags."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push dataset or model folder to Hugging Face Hub.")
    parser.add_argument("--repo-name", type=str, default="vivekananda-complete-works-verified", help="Short repo name or owner/repo.")
    parser.add_argument("--repo-type", type=str, default="dataset", choices=["dataset", "model"])
    parser.add_argument("--folder", type=str, default=str(ROOT / "data" / "final"))
    parser.add_argument("--commit-message", type=str, default="Release v1.0: 9-volume canonical corpus, 2,526 verbatim-verified SFT rows, 1,172 DPO pairs, and Vivekananda-Bench (500)")
    parser.add_argument("--tag", type=str, default=None, help="Optional git tag (e.g., v1.0, v2.0).")
    parser.add_argument("--private", action="store_true", help="Create repo as private instead of public.")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not found in .env or environment. Add HF_TOKEN=hf_... to .env and retry.")

    api = HfApi(token=token)
    who = api.whoami()
    username = who["name"]
    repo_id = args.repo_name if "/" in args.repo_name else f"{username}/{args.repo_name}"

    print(f"Authenticated as: {username}")
    print(f"Target {args.repo_type} repo: {repo_id} (private={args.private})")

    api.create_repo(repo_id=repo_id, repo_type=args.repo_type, private=args.private, exist_ok=True)
    commit = api.upload_folder(
        folder_path=args.folder,
        repo_id=repo_id,
        repo_type=args.repo_type,
        commit_message=args.commit_message,
    )
    print(f"Uploaded cleanly! Commit: {commit.commit_url}")

    if args.tag:
        try:
            api.create_tag(repo_id=repo_id, tag=args.tag, repo_type=args.repo_type, tag_message=args.commit_message)
            print(f"Created git tag: {args.tag}")
        except Exception as exc:
            print(f"Note: could not create tag {args.tag} (may already exist): {exc}")

    prefix = "datasets/" if args.repo_type == "dataset" else ""
    print(f"Live URL: https://huggingface.co/{prefix}{repo_id}")


if __name__ == "__main__":
    main()
