# Single-node GPU launchers

Run from the repository root with your settings in the ignored `.env`. Adjust the Slurm partition and Modal Volume for your setup.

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

At submission, `--pr NUMBER` pins the current PR head, including fork PRs, and `--commit SHA` pins a full SHA. The default is remote `master`. Workers fetch and verify the logged SHA, then use `uv run --locked --extra gpu` in a disposable checkout. Everything after `--` passes unchanged to `gpt-lab train`, including `resume`. Multiple GPUs use single-node `torchrun`.

Add `--extra fp8` before `--` for FP8 training or to resume an FP8 checkpoint. Repeat `--extra NAME` for additional locked extras.

## Provider setup

- **Slurm** uses `sbatch` and writes `slurm-<jobid>.out` in the submission directory by default.
- **Modal** needs an authenticated Python SDK. The existing `--volume` provides the persistent cache at `/gpt-lab-cache`. Set `WANDB_API_KEY` in `.env` for W&B authentication.
- **Nebius** needs an authenticated CLI and non-interactive SSH. Set `NEBIUS_INSTANCE_ID` and either `NEBIUS_SSH_TARGET` (alias or `user@host`) or `NEBIUS_SSH_USER` for public IP discovery. Register the VM's host key under its instance ID in `known_hosts`. The launcher checks VM metadata before forwarding training commands or `WANDB_API_KEY`. It stops a verified VM or one its start request brought up, rechecking state if the start result is uncertain. Use a dedicated VM.
- **Hugging Face Jobs** needs the `hf` CLI and a `--gpus` count matching `--flavor`. It mounts the bucket at `/cache/gpt_lab`. `HF_JOB_NAMESPACE` selects an organization, `WANDB_API_KEY` enables W&B authentication, and `HF_JOB_BUCKET` is a fallback for the shared bucket setting. Configured tokens are passed by name as job secrets.

Slurm and Nebius workers need `python3`, `git`, and `uv` on `PATH`, and a persistent cache at `~/.cache/gpt_lab` or an absolute `GPTLAB_CACHE_DIR`. Modal, Nebius, and Hugging Face Jobs stream logs to the caller.

## Cache and checkpoints

Set `GPTLAB_CACHE_BUCKET=namespace/bucket` and give `HF_TOKEN` read and write access. Hugging Face Jobs uses a writable mount. Slurm, Modal, and Nebius sync `data/`, `models/`, and `tokenizers/` before training, then publish changed files under `models/`, `tokenizers/`, `output/`, and `runs/`. They use provider-local storage when the bucket is unset. Failed uploads stay pending in the worker cache and retry before its next sync to that bucket.

Each synced bucket has its own directory under `.gpt-lab-buckets/` in the worker cache. The first run in that directory syncs a fresh copy. Older shared-cache files and upload lists stay at the cache root for manual recovery. Recovery publishes complete checkpoint uploads and moves incomplete steps created by the interrupted run to `.gpt-lab-incomplete/`. Before resume, the launcher checks only the selected run in the synced cache. Use `--checkpoint-step N` to select an earlier complete checkpoint after an interrupted save.

For these examples, place prepared shards under `data/climbmix-base`. With bucket sync, workers remove stale Parquet shards from the selected dataset and validate the bucket's `meta.json` against the shard count. If the bucket has no metadata, the trainer derives it from the synced shards. Checkpoints default to `models/`. Use separate caches and output paths for concurrent jobs, and absolute worker paths for files outside the cache or checkout.
