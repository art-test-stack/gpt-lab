"""Run single-node GPU training on Modal."""

import argparse
import os

from _launch import cache_environment, parse_launch, run_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gpu-type", required=True, help="Modal GPU type, e.g. H100")
    parser.add_argument("--volume", required=True, help="existing Modal Volume with training data")
    args, sha, train_args = parse_launch(parser)

    import modal

    cache = "/gpt-lab-cache"
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "build-essential")
        .pip_install("uv")
        .env({"GPTLAB_CACHE_DIR": cache})
        .add_local_python_source("_launch")
    )
    app = modal.App("gpt-lab-train", include_source=False)
    worker_env = cache_environment()
    if wandb_key := os.environ.get("WANDB_API_KEY"):
        worker_env["WANDB_API_KEY"] = wandb_key
    train = app.function(
        image=image,
        gpu=f"{args.gpu_type}:{args.gpus}",
        volumes={cache: modal.Volume.from_name(args.volume)},
        secrets=[modal.Secret.from_dict(worker_env)] if worker_env else [],
        timeout=24 * 60 * 60,
    )(run_worker)
    with modal.enable_output(), app.run():
        return train.remote(sha, args.gpus, train_args, args.extra)


if __name__ == "__main__":
    raise SystemExit(main())
