"""Submit single-node GPU training through Slurm."""

import argparse
import subprocess

from _launch import parse_launch, worker_command


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--partition", help="Slurm partition")
    parser.add_argument("--account", help="Slurm account")
    parser.add_argument("--time", help="Slurm time limit")
    args, sha, train_args = parse_launch(parser)

    command = ["sbatch", "--nodes=1", "--ntasks=1", f"--gres=gpu:{args.gpus}"]
    for name in ("partition", "account", "time"):
        value = getattr(args, name)
        if value is not None:
            command.append(f"--{name}={value}")
    return subprocess.call([*command, "--wrap", worker_command(sha, args.gpus, train_args, extras=args.extra)])


if __name__ == "__main__":
    raise SystemExit(main())
