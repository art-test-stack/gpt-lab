# Single-node GPU launchers

Run these commands from the repository root. Set the Slurm partition and Modal Volume to match your setup.

```bash
uv run --no-project --env-file .env python launchers/slurm_train.py --partition gpu --gpus 2 --pr 64 -- \
  --model-name ic1 --run-name "launcher example" --depth 4 --board dummy --stop-after-step 5

uv run --no-project --env-file .env python launchers/modal_train.py --gpu-type H100 --gpus 2 --volume gpt-lab --commit 710c8f98a6a5e5ee940df9d4f0eaa2c52d65099f -- \
  --model-name ic1 --run-name "launcher example" --depth 4 --board dummy --stop-after-step 5

uv run --no-project --env-file .env python launchers/nebius_train.py --gpus 2 -- \
  --model-name ic1 --run-name "launcher example" --depth 4 --board dummy --stop-after-step 5

uv run --no-project --env-file .env python launchers/hf_job_train.py --flavor h200x2 --gpus 2 --timeout 4h -- \
  --model-name ic1 --run-name "launcher example" --depth 4 --board dummy --stop-after-step 5
```

`--pr NUMBER` resolves the GitHub PR head at submission, including fork PRs. `--commit SHA` takes a full commit SHA. Omitting both resolves remote `master`. Each launcher prints the pinned SHA before submitting. The worker needs access to GitHub and the package indexes. It fetches and verifies that SHA, then runs `uv run --locked --extra gpu` in a disposable checkout. Use `--gpus 1` for a direct `gpt-lab train` run or a higher count for single-node `torchrun`. Everything after `--` goes to the trainer unchanged, including a leading `resume`.

| Provider | Worker data and outputs |
| --- | --- |
| Slurm | Run from a submit host with `sbatch`. The compute node needs `python3`, `git`, and `uv` on `PATH`. Put data and outputs on worker-visible storage, using the default cache `~/.cache/gpt_lab` or an exported absolute `GPTLAB_CACHE_DIR`. Slurm writes `slurm-<jobid>.out` by default in the submission directory. |
| Modal | Run with the authenticated Modal Python SDK. The existing `--volume` mounts at `/gpt-lab-cache`, which is the worker cache, and persists data and outputs. Logs stream to the caller. |
| Nebius | The VM needs `python3`, `git`, and `uv` on its remote `PATH`. Put the default `~/.cache/gpt_lab` or the remote `GPTLAB_CACHE_DIR` on persistent storage. Logs stream over SSH. |
| Hugging Face Jobs | The job mounts one writable Hub Storage Bucket at `/cache/gpt_lab` for data, checkpoints, and other cached artifacts. Logs stream through the `hf` CLI. |

Under the worker cache, place prepared Parquet shards in `data/climbmix-base` for these examples. Checkpoints go to `models/` by default. Use absolute worker paths for any inputs or outputs outside the cache or checkout.

### Shared cache bucket

Set `GPTLAB_CACHE_BUCKET` to `namespace/bucket` in your ignored `.env` and set `HF_TOKEN` with read and write access. Hugging Face Jobs mounts the bucket directly. Slurm, Modal, and Nebius download updates under `data/`, `models/`, and `tokenizers/` into their worker caches before training, so `resume` can find checkpoints from another provider. After training exits, they publish new and modified files under `models/`, `tokenizers/`, `output/`, and `runs/`. Files outside the worker cache stay wherever the trainer writes them.

Use distinct output paths and separate worker caches for concurrent jobs. The first sync on an empty cache downloads the selected directories. Workers keep their local artifacts if publishing fails. Slurm, Modal, and Nebius also support provider-local storage when `GPTLAB_CACHE_BUCKET` is unset.

### Nebius setup

Use an authenticated Nebius CLI and set `NEBIUS_INSTANCE_ID` in your local `.env`. Set `NEBIUS_SSH_TARGET` to the VM's SSH alias or `user@host`, or set `NEBIUS_SSH_USER` to discover the VM's public address after startup. With discovery, register the VM's SSH host key under its instance ID in `known_hosts`. SSH authentication must work without prompting.

The launcher starts a stopped VM and reuses a running one. It attempts to stop the VM after training, failed startup or SSH, and Ctrl-C or termination. Use a VM dedicated to this run because shutdown also applies to a VM that was already running.

### Hugging Face Jobs setup

Use the `hf` CLI and set `GPTLAB_CACHE_BUCKET` in `.env`. The launcher also accepts the older `HF_JOB_BUCKET` setting for Hugging Face Jobs. Set `HF_JOB_NAMESPACE` if submitting under an organization and `WANDB_API_KEY` if using W&B. The launcher passes configured tokens to the worker as Hugging Face Jobs secrets by name. Pick a `--gpus` count that matches the `--flavor`.
