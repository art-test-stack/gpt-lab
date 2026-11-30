"""Run single-node GPU training on Hugging Face Jobs."""

import argparse
import os
import subprocess

from _launch import parse_launch, worker_command


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--flavor", required=True, help="Hugging Face Jobs GPU flavor")
    parser.add_argument("--timeout", help="job time limit, e.g. 4h")
    args, sha, train_args = parse_launch(parser)

    bucket = os.environ.get("GPTLAB_CACHE_BUCKET") or os.environ.get("HF_JOB_BUCKET")
    if not bucket:
        parser.error("set GPTLAB_CACHE_BUCKET to the cache bucket in .env")

    cache = "/cache/gpt_lab"
    command = [
        "hf", "jobs", "run", "--flavor", args.flavor,
        "--volume", f"hf://buckets/{bucket}:{cache}",
        "--env", f"GPTLAB_CACHE_DIR={cache}",
    ]
    if args.timeout:
        command.extend(["--timeout", args.timeout])
    if namespace := os.environ.get("HF_JOB_NAMESPACE"):
        command.extend(["--namespace", namespace])
    for name in ("HF_TOKEN", "WANDB_API_KEY"):
        if os.environ.get(name):
            command.extend(["--secrets", name])

    worker = "unset GPTLAB_CACHE_BUCKET; python -m pip install --quiet uv && " + worker_command(
        sha, args.gpus, train_args, extras=args.extra,
    )
    return subprocess.call([*command, "python:3.12-bookworm", "sh", "-c", worker])


if __name__ == "__main__":
    raise SystemExit(main())
