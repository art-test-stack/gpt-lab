# Single-node GPU launchers

Run these commands from the repository root. Set the Slurm partition, Modal Volume, or SSH alias to match your setup.

```bash
python3 launchers/slurm_train.py --partition gpu --gpus 2 --pr 64 -- \
  --model-name ic1 --run-name "launcher example" --depth 4 --board dummy --stop-after-step 5

python3 launchers/modal_train.py --gpu-type H100 --gpus 2 --volume gpt-lab --commit 710c8f98a6a5e5ee940df9d4f0eaa2c52d65099f -- \
  --model-name ic1 --run-name "launcher example" --depth 4 --board dummy --stop-after-step 5

python3 launchers/nebius_train.py --host nebius-gpu --gpus 2 -- \
  --model-name ic1 --run-name "launcher example" --depth 4 --board dummy --stop-after-step 5
```

`--pr NUMBER` resolves the GitHub PR head at submission, including fork PRs. `--commit SHA` takes a full commit SHA. Omitting both resolves remote `master`. Each launcher prints the pinned SHA before submitting. The worker needs access to GitHub and the package indexes. It fetches and verifies that SHA, then runs `uv run --locked --extra gpu` in a disposable checkout. Use `--gpus 1` for a direct `gpt-lab train` run or a higher count for single-node `torchrun`. Everything after `--` goes to the trainer unchanged, including a leading `resume`.

| Provider | Worker data and outputs |
| --- | --- |
| Slurm | Run from a submit host with `sbatch`. The compute node needs `python3`, `git`, and `uv` on `PATH`. Put data and outputs on worker-visible storage, using the default cache `~/.cache/gpt_lab` or an exported absolute `GPTLAB_CACHE_DIR`. Slurm writes `slurm-<jobid>.out` by default in the submission directory. |
| Modal | Run with the authenticated Modal Python SDK. The existing `--volume` mounts at `/gpt-lab-cache`, which is the worker cache, and persists data and outputs. Logs stream to the caller. |
| Nebius | The SSH target needs `python3`, `git`, and `uv` on its remote `PATH`. The cache lives on that machine at `~/.cache/gpt_lab` or the absolute `GPTLAB_CACHE_DIR` set in the remote environment. Logs stream over SSH. |

Under the worker cache, place prepared Parquet shards in `data/climbmix-base` for these examples. Checkpoints go to `models/` by default. Use absolute worker paths for any inputs or outputs outside the cache or checkout.
