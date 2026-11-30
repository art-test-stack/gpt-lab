"""Resolve a revision on the submitter and run it on a single worker."""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile


REPOSITORY = "https://github.com/art-test-stack/gpt-lab.git"
COMMIT_SHA = re.compile(r"[0-9a-fA-F]{40}")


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

        command = ["uv", "run", "--locked", "--extra", "gpu"]
        if gpus > 1:
            command.extend(["torchrun", "--standalone", f"--nproc-per-node={gpus}", "--no-python"])
        env = os.environ | {"UV_PROJECT_ENVIRONMENT": ".venv"}
        env.pop("PYTHONPATH", None)
        return subprocess.call([*command, "gpt-lab", "train", *train_args], cwd=checkout, env=env)


def worker_command(sha, gpus, train_args):
    # Slurm and SSH pass one shell command to the worker.
    source = Path(__file__).read_text(encoding="utf-8")
    return shlex.join(["exec", "python3", "-c", source, sha, str(gpus), *train_args])


if __name__ == "__main__":
    raise SystemExit(run_worker(sys.argv[1], int(sys.argv[2]), sys.argv[3:]))
