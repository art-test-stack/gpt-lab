"""Run single-node GPU training over SSH on an existing Nebius machine."""

import argparse
import subprocess

from _launch import parse_launch, worker_command


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--host", required=True, help="SSH alias or user@host for an existing GPU machine")
    args, sha, train_args = parse_launch(parser)
    return subprocess.call(["ssh", "-T", "--", args.host, worker_command(sha, args.gpus, train_args)])


if __name__ == "__main__":
    raise SystemExit(main())
