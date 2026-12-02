"""Resolve a revision on the submitter and run it on a single worker."""

import argparse
import hashlib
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
RECONCILE_DATASET = """
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from gpt_lab.cli.parser import build_parser
from huggingface_hub import download_bucket_files, list_bucket_tree
from huggingface_hub.errors import RemoteEntryNotFoundError

try:
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        args = build_parser().parse_args(['train', *sys.argv[3:]])
except SystemExit:
    # The training command still handles help and argument errors.
    raise SystemExit(0)

name = Path(args.ds_name)
if name.is_absolute():
    raise SystemExit(0)
if not name.parts or '..' in name.parts:
    raise SystemExit('Expected a dataset path within the worker data cache')
prefix = Path('data') / name
dataset = Path(sys.argv[2]) / prefix
if dataset.resolve() != dataset:
    raise SystemExit('Cannot reconcile a symlinked dataset directory')

shards = set()
remote_metadata = None
try:
    for item in list_bucket_tree(sys.argv[1], prefix=prefix.as_posix(), recursive=False):
        path = Path(item.path)
        if item.type != 'file' or path.parent != prefix:
            continue
        if path.name == 'meta.json':
            remote_metadata = item
        elif path.suffix == '.parquet':
            shards.add(path.name)
except RemoteEntryNotFoundError:
    raise SystemExit(f'Selected dataset has no Parquet shards in the bucket: {prefix}') from None

if not shards:
    raise SystemExit(f'Selected dataset has no Parquet shards in the bucket: {prefix}')
if any(not (dataset / shard).is_file() for shard in shards):
    raise SystemExit(f'Selected dataset is missing bucket shards after sync: {prefix}')

metadata_path = dataset / 'meta.json'
if remote_metadata is None:
    metadata_path.unlink(missing_ok=True)
else:
    with TemporaryDirectory(prefix='.gpt-lab-metadata-', dir=dataset) as folder:
        downloaded = Path(folder) / 'meta.json'
        download_bucket_files(sys.argv[1], files=[(remote_metadata, downloaded)], raise_on_missing_files=True)
        try:
            max_shards = json.loads(downloaded.read_text(encoding='utf-8')).get('max_shards')
        except (AttributeError, ValueError):
            raise SystemExit(f'Invalid bucket dataset metadata: {prefix}/meta.json') from None
        if type(max_shards) is not int or max_shards != len(shards) - 1:
            raise SystemExit(f'Bucket metadata max_shards disagrees with the Parquet manifest: {prefix}')
        downloaded.replace(metadata_path)

for path in dataset.glob('*.parquet'):
    if path.name not in shards:
        path.unlink()
"""
RECOVER_OUTPUTS = """
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from safetensors import SafetensorError, safe_open

cache = Path(sys.argv[1])
recovering = sys.argv[2] == 'recover'
changed, created = (map(set, json.load(sys.stdin)) if recovering else (set(), set()))

def readable(path):
    if path.resolve() != path or not path.is_file():
        return False
    try:
        if path.suffix == '.json':
            json.loads(path.read_text(encoding='utf-8'))
        elif path.suffix == '.safetensors':
            with safe_open(path, framework='np'):
                pass
    except (OSError, ValueError, SafetensorError):
        return False
    return True

def complete(step):
    directory = cache / step
    metadata_path = directory / 'checkpoint_meta.json'
    required = ['model.safetensors']
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            layout = metadata.get('optimizer_state_layout', metadata.get('mode'))
            layout = {'ddp': 'full', 'shard': 'sharded'}.get(layout, layout)
            world_size = metadata.get('world_size')
            legacy = not recovering and 'optimizer_state_layout' not in metadata
        except (OSError, ValueError, TypeError, AttributeError):
            return False
        required.append('checkpoint_meta.json')
    elif recovering:
        return False
    else:
        # Older checkpoints predate the metadata file and use the worker layout.
        world_size = int(sys.argv[3])
        layout = 'sharded' if world_size > 1 else 'full'
        legacy = True

    def state_path(name):
        path = step / name
        if legacy and path.suffix == '.safetensors' and not (cache / path).exists():
            for suffix in ('.pt', '.pth', '.pkl'):
                candidate = path.with_suffix(suffix)
                if (cache / candidate).exists():
                    return candidate
        return path

    if not legacy or (cache / state_path('checkpoint_state.safetensors')).exists():
        required.append('checkpoint_state.safetensors')
    if (cache / state_path('scaler.safetensors')).exists():
        required.append('scaler.safetensors')
    if not legacy or layout == 'full':
        required.extend(('trainer_state.json', 'rng_state.safetensors'))
    if layout == 'full':
        required.append('optim.safetensors')
    elif layout == 'sharded' and type(world_size) is int and 0 < world_size <= len(list(directory.iterdir())):
        for rank in range(world_size):
            trainer, rng = f'trainer_state_rank{rank}.json', f'rng_state_rank{rank}.safetensors'
            if legacy:
                if not (directory / trainer).exists():
                    trainer = 'trainer_state.json'
                if not (cache / state_path(rng)).exists():
                    rng = 'rng_state.safetensors'
            required.extend((f'optim_rank{rank}.safetensors', trainer, rng))
    else:
        return False
    return all((not recovering or path.as_posix() in changed) and readable(cache / path)
               for path in map(state_path, required))

def is_checkpoint_step(path):
    return (len(path.parts) >= 5 and path.parts[0] == 'models' and path.parent.name == 'base'
            and path.name.startswith('checkpoint_step_'))

def checkpoint_step(path):
    return next((parent for parent in path.parents if is_checkpoint_step(parent)), None)

def selected_steps():
    try:
        from gpt_lab.cli.commands.base import resolve_checkpoint
        from gpt_lab.cli.parser import build_parser
        from gpt_lab.model.checkpoint import _solve_run_name

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            args = resolve_checkpoint(build_parser().parse_args(['train', *sys.argv[4:]]))
            model = (Path(args.model_dir or cache / 'models') / args.model_name).absolute()
            if model.resolve() != model or not model.is_relative_to(cache / 'models'):
                return set()
            source = model / _solve_run_name(model, args.run_name) / 'base'
    except (ImportError, SystemExit, FileNotFoundError, ValueError, IndexError):
        # Leave missing or invalid selections to the trainer.
        return set()
    if source.resolve() != source:
        return set()
    return {path.relative_to(cache) for path in source.glob('checkpoint_step_*') if path.is_dir()}

if recovering:
    created = {Path(key) for key in created}
    steps = created | {step for key in changed if (step := checkpoint_step(Path(key))) is not None}
else:
    steps = selected_steps()
rejected = {step for step in steps if not complete(step)}
to_quarantine = rejected & created if recovering else rejected
if to_quarantine:
    quarantine = cache / '.gpt-lab-incomplete'
    if quarantine.resolve() != quarantine:
        raise SystemExit('Checkpoint quarantine must be inside the worker cache')
    quarantine.mkdir(exist_ok=True)
    batch = Path(mkdtemp(prefix='checkpoint-', dir=quarantine))
    for step in sorted(to_quarantine):
        source = cache / step
        if source.resolve() != source:
            raise SystemExit(f'Cannot move a symlinked checkpoint directory: {step}')
        destination = batch / step
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        print(f'Quarantined incomplete checkpoint: {destination}', file=sys.stderr)

if recovering:
    recovered = [key for key in sorted(changed)
                 if checkpoint_step(Path(key)) not in rejected and readable(cache / key)]
    print(json.dumps(recovered))
"""


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def parse_launch(parser):
    parser.usage = "%(prog)s [provider options] [--pr NUMBER | --commit SHA] -- [train arguments ...]"
    parser.add_argument("--gpus", type=positive_int, default=1, help="GPUs on one node (default: 1)")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME",
                        help="additional locked dependency extra (repeatable; gpu is always enabled)")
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


def cache_snapshot(cache):
    files = {}
    steps = []
    for directory in CACHE_OUTPUTS:
        folder = cache / directory
        if folder.is_symlink():
            continue
        for path in folder.rglob("*"):
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            relative = path.relative_to(cache)
            if stat.S_ISREG(info.st_mode):
                files[relative.as_posix()] = [info.st_mtime_ns, info.st_ctime_ns, info.st_size]
            elif (directory == "models" and stat.S_ISDIR(info.st_mode) and len(relative.parts) >= 5
                    and path.parent.name == "base" and path.name.startswith("checkpoint_step_")):
                steps.append(relative.as_posix())
    return {"files": files, "steps": steps}


def publish_pending(uv, checkout, env, bucket, cache, pending, keys):
    changed = []
    try:
        for key in keys:
            relative = Path(key)
            path = cache / relative
            if (not relative.parts or relative.parts[0] not in CACHE_OUTPUTS
                    or path.resolve() != path or not path.is_file()):
                print(f"Pending Hugging Face cache output is unavailable: {key}", file=sys.stderr)
                return 1
            changed.append((str(path), key))
    except (OSError, ValueError, TypeError):
        print(f"Invalid pending Hugging Face cache outputs: {pending}", file=sys.stderr)
        return 1

    upload = "import json, sys; from huggingface_hub import batch_bucket_files\n"
    upload += "batch_bucket_files(bucket_id=sys.argv[1], add=json.load(sys.stdin))"
    result = subprocess.run(
        [*uv, "python", "-c", upload, bucket], cwd=checkout, env=env,
        input=json.dumps(changed), text=True,
    )
    if result.returncode:
        print("Could not publish Hugging Face cache outputs. The next run will retry.", file=sys.stderr)
    else:
        pending.unlink()
    return result.returncode


def record_cache_state(pending, state):
    staged = pending.with_suffix(".tmp")
    staged.write_text(json.dumps(state), encoding="utf-8")
    staged.replace(pending)


def finish_cache_run(uv, checkout, env, bucket, cache, pending, before, *, recover, quarantine=True):
    after = cache_snapshot(cache)
    before_files = before.get("files", before)
    changed = [key for key, info in after["files"].items() if before_files.get(key) != info]
    if recover:
        # Older snapshots tracked files only, so they cannot prove when a directory was created.
        created = sorted(set(after["steps"]) - set(before["steps"])) if quarantine and "steps" in before else []
        checked = subprocess.run(
            [*uv, "python", "-c", RECOVER_OUTPUTS, str(cache), "recover"], cwd=checkout, env=env,
            input=json.dumps([changed, created]), text=True, stdout=subprocess.PIPE,
        )
        if checked.returncode:
            return checked.returncode
        changed = json.loads(checked.stdout)
    if not changed:
        pending.unlink()
        return 0

    record_cache_state(pending, changed)
    return publish_pending(uv, checkout, env, bucket, cache, pending, changed)


def run_with_bucket(uv, command, checkout, env, bucket, cache, train_args, *, gpus=1):
    pending = cache / ".gpt-lab-pending.json"
    resuming = train_args[:1] == ["resume"]
    if pending.exists():
        try:
            state = json.loads(pending.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"Could not read pending Hugging Face cache outputs: {pending}", file=sys.stderr)
            return 1
        if isinstance(state, dict):
            # Resume resolves its run after syncing inputs.
            status = finish_cache_run(
                uv, checkout, env, bucket, cache, pending, state, recover=True, quarantine=not resuming,
            )
        elif isinstance(state, list):
            status = publish_pending(uv, checkout, env, bucket, cache, pending, state)
        else:
            print(f"Invalid pending Hugging Face cache outputs: {pending}", file=sys.stderr)
            return 1
        if status:
            return status

    sync = [*uv, "hf", "buckets", "sync", f"hf://buckets/{bucket}", str(cache), "--no-delete"]
    for directory in CACHE_INPUTS:
        sync.extend(["--include", f"{directory}/*"])
    sync.extend(["--exclude", "data/*/meta.json"])
    if status := subprocess.call(sync, cwd=checkout, env=env):
        print("Could not sync Hugging Face cache inputs", file=sys.stderr)
        return status
    reconcile = [*uv, "python", "-c", RECONCILE_DATASET, bucket, str(cache), *train_args]
    if status := subprocess.call(reconcile, cwd=checkout, env=env):
        return status
    if resuming:
        validate = [*uv, "python", "-c", RECOVER_OUTPUTS, str(cache), "resume", str(gpus), *train_args]
        if status := subprocess.call(validate, cwd=checkout, env=env):
            return status

    before = cache_snapshot(cache)
    record_cache_state(pending, before)
    status = subprocess.call(command, cwd=checkout, env=env)
    published = finish_cache_run(uv, checkout, env, bucket, cache, pending, before, recover=status != 0)
    return status or published


def run_worker(sha, gpus, train_args, extras=()):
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

        uv = ["uv", "run", "--locked"]
        for extra in dict.fromkeys(("gpu", *extras)):
            uv.extend(["--extra", extra])
        command = uv.copy()
        if gpus > 1:
            command.extend(["torchrun", "--standalone", f"--nproc-per-node={gpus}", "--no-python"])
        env = os.environ | {"UV_PROJECT_ENVIRONMENT": ".venv"}
        env.pop("PYTHONPATH", None)
        command.extend(["gpt-lab", "train", *train_args])
        if bucket := env.get("GPTLAB_CACHE_BUCKET"):
            import fcntl

            cache_root = Path(env.get("GPTLAB_CACHE_DIR", "~/.cache/gpt_lab")).expanduser().resolve()
            bucket_key = hashlib.sha256(bucket.encode()).hexdigest()
            if (cache_root / f".gpt-lab-pending-{bucket_key}.json").exists():
                print("An older shared-cache upload needs manual recovery. Verify its checkpoint belongs to this bucket.",
                      file=sys.stderr)
            cache = cache_root / ".gpt-lab-buckets" / bucket_key
            if cache.resolve() != cache:
                print("The bucket cache must not use symlinked directories below GPTLAB_CACHE_DIR.", file=sys.stderr)
                return 1
            cache.mkdir(parents=True, exist_ok=True)
            env["GPTLAB_CACHE_DIR"] = str(cache)
            with (cache / ".gpt-lab-cache.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print("This worker cache is in use. Set a separate GPTLAB_CACHE_DIR.", file=sys.stderr)
                    return 1
                return run_with_bucket(uv, command, checkout, env, bucket, cache, train_args, gpus=gpus)
        return subprocess.call(command, cwd=checkout, env=env)


def worker_command(sha, gpus, train_args, *, extras=(), environment_from_stdin=False):
    # Slurm and SSH pass one shell command to the worker.
    source = Path(__file__).read_text(encoding="utf-8")
    return shlex.join([
        "exec", "python3", "-c", source, sha, str(gpus), str(int(environment_from_stdin)), json.dumps(extras), *train_args,
    ])


if __name__ == "__main__":
    sha, gpu_count, load_environment, extra_json, *train_args = sys.argv[1:]
    if load_environment == "1":
        os.environ.update(json.load(sys.stdin))
    raise SystemExit(run_worker(sha, int(gpu_count), train_args, json.loads(extra_json)))
