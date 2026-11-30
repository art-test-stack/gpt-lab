"""Resolve a revision on the submitter and run it on a single worker."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tempfile


REPOSITORY = "https://github.com/art-test-stack/gpt-lab.git"
COMMIT_SHA = re.compile(r"[0-9a-fA-F]{40}")
CACHE_INPUTS = ("data", "models", "tokenizers")
CACHE_OUTPUTS = ("models", "tokenizers", "output", "runs")


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def parse_launch(parser):
    parser.usage = "%(prog)s [provider options] [--pr NUMBER | --commit SHA] -- [train arguments ...]"
    parser.add_argument("--gpus", type=positive_int, default=1, help="GPUs on one node (default: 1)")
    revision = parser.add_mutually_exclusive_group()
    revision.add_argument("--pr", type=positive_int, metavar="NUMBER", help="GitHub PR head")
    revision.add_argument("--commit", metavar="SHA", help="full Git commit SHA (default: remote master)")

    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:separator])
    if separator == len(argv):
        parser.error("use -- before the training arguments")

    if args.commit is not None:
        if not COMMIT_SHA.fullmatch(args.commit):
            parser.error(f"expected a full 40-character commit SHA, got {args.commit!r}")
        sha = args.commit.lower()
    else:
        ref = f"refs/pull/{args.pr}/head" if args.pr is not None else "refs/heads/master"
        try:
            sha, resolved_ref = subprocess.check_output(
                ["git", "ls-remote", "--exit-code", REPOSITORY, ref], text=True,
            ).strip().split()
        except (OSError, subprocess.CalledProcessError, ValueError):
            parser.error(f"could not resolve {ref} from {REPOSITORY}")
        if resolved_ref != ref or not COMMIT_SHA.fullmatch(sha):
            parser.error(f"invalid response for {ref} from {REPOSITORY}")

    print(f"gpt-lab commit: {sha}", flush=True)
    return args, sha, argv[separator + 1:]


def cache_environment():
    if bucket := os.environ.get("GPTLAB_CACHE_BUCKET"):
        env = {"GPTLAB_CACHE_BUCKET": bucket}
        if token := os.environ.get("HF_TOKEN"):
            env["HF_TOKEN"] = token
        return env
    return {}


def cache_files(cache):
    files = {}
    for directory in CACHE_OUTPUTS:
        folder = cache / directory
        if folder.is_symlink():
            continue
        for path in folder.rglob("*"):
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                files[path] = (info.st_mtime_ns, info.st_size)
    return files


def run_with_bucket(uv, command, checkout, env, bucket, cache):
    sync = [*uv, "hf", "buckets", "sync", f"hf://buckets/{bucket}", str(cache), "--no-delete"]
    for directory in CACHE_INPUTS:
        sync.extend(["--include", f"{directory}/*"])
    if status := subprocess.call(sync, cwd=checkout, env=env):
        print("Could not sync Hugging Face cache inputs", file=sys.stderr)
        return status

    before = cache_files(cache)
    status = subprocess.call(command, cwd=checkout, env=env)
    changed = [
        (str(path), path.relative_to(cache).as_posix())
        for path, info in cache_files(cache).items()
        if before.get(path) != info
    ]
    if not changed:
        return status

    upload = "import json, sys; from huggingface_hub import batch_bucket_files\n"
    upload += "batch_bucket_files(bucket_id=sys.argv[1], add=json.load(sys.stdin))"
    result = subprocess.run(
        [*uv, "python", "-c", upload, bucket], cwd=checkout, env=env,
        input=json.dumps(changed), text=True,
    )
    if result.returncode:
        print("Could not publish Hugging Face cache outputs", file=sys.stderr)
    return status or result.returncode


def run_worker(sha, gpus, train_args):
    with tempfile.TemporaryDirectory(prefix="gpt-lab-") as checkout:
        git = ["git", "-C", checkout]
        try:
            subprocess.run([*git, "init", "--quiet"], check=True)
            subprocess.run(
                [*git, "fetch", "--quiet", "--no-tags", "--depth=1", REPOSITORY, sha], check=True,
            )
            subprocess.run([*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
            actual = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            print(f"Could not obtain gpt-lab commit {sha} from {REPOSITORY}", file=sys.stderr)
            return 1
        if actual != sha:
            print(f"Expected gpt-lab commit {sha}, checked out {actual}", file=sys.stderr)
            return 1
        print(f"Running gpt-lab commit: {sha}", flush=True)

        uv = ["uv", "run", "--locked", "--extra", "gpu"]
        command = uv.copy()
        if gpus > 1:
            command.extend(["torchrun", "--standalone", f"--nproc-per-node={gpus}", "--no-python"])
        env = os.environ | {"UV_PROJECT_ENVIRONMENT": ".venv"}
        env.pop("PYTHONPATH", None)
        command.extend(["gpt-lab", "train", *train_args])
        if bucket := env.get("GPTLAB_CACHE_BUCKET"):
            import fcntl

            cache = Path(env.get("GPTLAB_CACHE_DIR", "~/.cache/gpt_lab")).expanduser().resolve()
            cache.mkdir(parents=True, exist_ok=True)
            env["GPTLAB_CACHE_DIR"] = str(cache)
            with (cache / ".gpt-lab-cache.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print("This worker cache is in use. Set a separate GPTLAB_CACHE_DIR.", file=sys.stderr)
                    return 1
                return run_with_bucket(uv, command, checkout, env, bucket, cache)
        return subprocess.call(command, cwd=checkout, env=env)


def worker_command(sha, gpus, train_args, *, cache_from_stdin=False):
    # Slurm and SSH pass one shell command to the worker.
    source = Path(__file__).read_text(encoding="utf-8")
    return shlex.join(["exec", "python3", "-c", source, sha, str(gpus), str(int(cache_from_stdin)), *train_args])


if __name__ == "__main__":
    if sys.argv[3] == "1":
        os.environ.update(json.load(sys.stdin))
    raise SystemExit(run_worker(sys.argv[1], int(sys.argv[2]), sys.argv[4:]))
