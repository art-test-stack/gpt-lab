from argparse import ArgumentParser, Namespace, SUPPRESS

from gpt_lab.cli.options import attention_impl, boolean, cache_dir, checkpoint_step, positive_int
from gpt_lab.rust_tools.dataloader import DATALOADER_BACKENDS, PACKING_STRATEGIES


def add_common_arguments(parser: ArgumentParser) -> None:
    parser.add_argument('--model-name', type=str, default='ic1', help='Model name')
    parser.add_argument('--run-name', type=str, default=None, help='Run name for checkpointing and logging. Auto generates a name when omitted; resume selects the latest run. Resume also accepts latest, best, or -N.')
    parser.add_argument('--model-dir', type=str, default=str(cache_dir() / 'models'), help='Cache directory to save model checkpoints and logs.')
    parser.add_argument('--random-seed', type=int, default=42, help='Random seed for model initialization')
    parser.add_argument('--optim-config-path', type=str, default=None, help='YAML overrides for the bundled base optimizer profile; values are scaled automatically.')
    parser.add_argument('--device', type=str, default='auto', help="Device to train on. If 'auto', will detect best device available. Recommended to keep as 'auto' unless you have specific needs.")
    parser.add_argument('--board', default='wandb', type=str, choices=('tensorboard', 'wandb', 'dummy'), help="Board log directory (options: 'tensorboard', 'wandb', 'dummy').")
    parser.add_argument('--board-dir', type=str, default=None, help='Directory to save board logs. If not set, will use default cache directory.')
    parser.add_argument('--ds-config-path', type=str, default='configs/data.yaml', help='Legacy config path, retained but unused; training reads local shards under --ds-name.')
    parser.add_argument('--ds-name', type=str, default='climbmix-base', help='Dataset directory name under the data cache; requires prepared local shards.')
    parser.add_argument('--save-on-best', action='store_true', help="Save checkpoints independently when BPB or CORE improves.")
    parser.add_argument('--eval-bpb-every', type=int, default=250, help='Evaluate val bpb after every N completed updates and the final update (-1 = final only, 0 = disable).')
    parser.add_argument('--n-bpb-tokens', type=int, default=80 * 524288, help='Number of tokens to evaluate val loss on.')
    parser.add_argument('--eval-core-every', type=int, default=2000, help='Evaluate CORE metric after every N completed updates and the final update (-1 = final only, 0 = disable).')
    parser.add_argument('--n-core-tokens', type=int, default=500, help='Examples per task for CORE metric')
    parser.add_argument('--sample-every', type=int, default=0, help='Sample from model after every N completed updates and the final update (-1 = final only, 0 = disable).')
    parser.add_argument('--save-every', type=int, default=-1, help='Save every N completed updates; the final checkpoint is always saved (N <= 0 disables periodic saves).')
    parser.add_argument('--log-every', type=int, default=250, help='Log metrics every N zero-based update indices (-1 = final only, 0 = disable).')
    parser.add_argument('--monitor-grad-norms', action='store_true', help='Whether to monitor gradient norms during training. If set, will log the norm of the gradients of each parameter to the board at each training step.')
    parser.add_argument('--device-batch-size', type=int, default=32, help='Batch size for each device during training. Batch size define further effective batch size as device_batch_size * max_seq_len * n_acc_steps.')
    parser.add_argument('--use-nanochat-dataloader', action='store_true', help='Whether to use the nanochat dataloader instead of the default dataloader.')
    parser.add_argument('--tokenizer-batch-size', type=positive_int, default=None, help='Documents per tokenizer call for train and validation. Unset uses the selected dataloader backend default.')
    parser.add_argument('--dataloader-backend', choices=DATALOADER_BACKENDS, default='auto', help='Train and validation backend. Auto prefers full Rust for cached text with the gpt-lab tiktoken tokenizer and uses Python for other inputs.')
    parser.add_argument('--packing-strategy', choices=PACKING_STRATEGIES, default='rolling-16', help='Training packing strategy for Python and full Rust. Validation uses rolling-16.')
    parser.add_argument('--stop-after-step', type=int, default=None, help='Absolute cap on completed optimizer steps, including before resume; >=0. Leaves the scheduling horizon unchanged. Unset retains the saved cap on resume.')
    parser.add_argument('--cuda-graph-mode', choices=('disabled', 'forward_backward'), default=None, help='Opt-in fixed-shape compiled forward/backward CUDA capture (FP32/BF16). Unset retains the saved mode on resume.')


def add_auto_arguments(parser: ArgumentParser) -> None:
    parser.add_argument('--muon-qkv', choices=('joint', 'projection', 'head'), default=None, help='Override transformer.muon_qkv in the loaded Muon/NorMuon optimizer profile; attention execution is unchanged.')
    parser.add_argument('--architecture-config', type=str, default=None, help='Architecture defaults from a YAML file; explicit options override the file before scaling.')
    parser.add_argument('--disable-value-embeds', type=boolean, nargs='?', const=True, default=SUPPRESS, help='Disable value tables and gates. Bare flag means true; false overrides a preset. Remove value_embs from --tie-embeddings when disabled.')
    parser.add_argument('--freeze-res-connections', type=boolean, nargs='?', const=True, default=SUPPRESS, help='Freeze residual mixing parameters. Bare flag means true; false overrides a preset.')
    parser.add_argument('--res-h', type=float, default=SUPPRESS, help='Initial hidden-state residual multiplier for every layer; omitted uses the preset or the existing per-layer schedule.')
    parser.add_argument('--res-x0', type=float, default=SUPPRESS, help='Initial input-embedding residual multiplier for every layer; omitted uses the preset or the existing per-layer schedule.')
    parser.add_argument('--max-seq-len', type=int, default=SUPPRESS, help='Maximum sequence length for training.')
    parser.add_argument('--tokenizer-model', type=str, default=None, help='Tokenizer model to use for auto-configured models. If not set, will use vocab size scaling law to determine tokenizer config.')
    parser.add_argument('--vocab-size', type=int, default=-1, help='Vocabulary size for auto-configured models. If not set, will be determined by vocab size scaling law based on model depth.')
    parser.add_argument('--pat-str', type=str, default=None, help="Split pattern for pre-tokenization if training a new-tokenizer. Options are 'gpt2, 'gpt4', 'cl100k_base', 'o200k_base', or directly the pattern string. If not set, will default to 'gpt2' pattern.")
    parser.add_argument('--train-tokenizer', action='store_true', help='Whether to train a new tokenizer from scratch.')
    parser.add_argument('--truncate-tokenizer', action='store_true', help='Legacy flag, retained but unused by the training pipeline.')
    parser.add_argument('--depth', type=int, default=SUPPRESS, help='Number of model layers.')
    parser.add_argument('--act-func', choices=('swiglu', 'relu_squared', 'relu_squarred'), default=SUPPRESS, help='FFN architecture; squared ReLU by default. The decoder applies residual additions. Saved checkpoints with missing activation load as SwiGLU.')
    parser.add_argument('--aspect-ratio', type=float, default=SUPPRESS, help='Aspect ratio for auto-configured models.')
    parser.add_argument('--d-head', type=int, default=SUPPRESS, help='Dimension of each attention head for auto-configured models. If not set, will be determined by aspect ratio and model depth.')
    parser.add_argument('--n-kv-heads', '--d-kv-head', dest='n_kv_heads', type=int, default=SUPPRESS, help='Number of key/value heads for GQA; None uses the query head count. --d-kv-head is a deprecated alias.')
    parser.add_argument('--tie-embeddings', type=str, default=SUPPRESS, help='Use commas to share parameters and semicolons to separate groups. Valid examples: embs;value_embs;head (separate), embs,value_embs;head (share input/value tables; widths must match), embs;value_embs:;head (share value tables only). Input/head, value/head, and full sharing are also supported; shared table widths must match. Quote this value in the shell.')
    parser.add_argument('--window-pattern', type=str, default=SUPPRESS, help="Window pattern for sliding attention window. String of 'S' and 'L'. If 'None', will be later set as 'SSSL'.")
    parser.add_argument('--window-size', type=str, default=SUPPRESS, help='Window size for pattern smalls (S).')
    parser.add_argument('--softcap', type=float, default=SUPPRESS, help='Soft cap for model logits to prevent overflow.')
    parser.add_argument('--attn-softcap', type=float, default=SUPPRESS, help='Soft cap for attention scores to prevent overflow.')
    parser.add_argument('--attn-impl', type=attention_impl, default=SUPPRESS, help="Attention: sdpa, fa2, fa3 (community FA3 v2), or owner/kernel (Hub main revision, FlashAttention-compatible API). Explicit kernels fail if unavailable. Separate-input attention is the default.")
    parser.add_argument('--use-packed-attn-kernel', action='store_true', default=SUPPRESS, help='Opt into packed attention during training when supported by the selected kernel and layout. FA3 also supports packed GQA. Saved in the model config for resume.')
    parser.add_argument('--num-steps', type=int, default=-1, help='Complete scheduling horizon; -1 infers it. Use --stop-after-step to limit execution without shortening schedules.')
    parser.add_argument('--target-flops', type=float, default=-1.0, help='Target FLOPS for auto-configured models.')
    parser.add_argument('--target-param-data-ratio', type=float, default=11.0, help='Target parameter-to-data ratio for auto-configured models.')
    parser.add_argument('--target-time', type=float, default=-1.0, help='Target training time in seconds for auto-configured models. This parameter overrides num-steps. ')
    parser.add_argument('--fp8', action='store_true', help='Legacy experimental flag, retained but unused by the training pipeline.')
    parser.add_argument('--fp8-ffn-forward', action='store_true', help='Opt-in torchao FP8 SwiGLU or ReLU-squared FFN forward GEMMs on H100/H200; BF16 backward. Requires the fp8 extra and aligned dimensions. Default training precision is unchanged.')
    parser.add_argument('--n-acc-steps', type=int, default=-1, help='Number of acc_step iterations (gradient accumulation) per optimizer step (-1 automatically sets; 0 disables). Recommended: -1.')
    parser.add_argument('--total-batch-size', type=int, default=-1, help='Override the total tokens per optimizer step across devices; -1 uses the scaling law. With automatic accumulation, must be divisible by device_batch_size * max_seq_len * world_size.')
    parser.add_argument('--warmup-steps', type=int, default=40, help='Number of warmup steps for learning rate scheduler.')
    parser.add_argument('--warmdown-ratio', type=float, default=0.65, help='Ratio of training steps to warm down the learning rate at the end of training for auto-configured models.')
    parser.add_argument('--final-lr-frac', type=float, default=0.05, help='Final learning rate as a fraction of the initial learning rate for auto-configured models.')


def add_resume_arguments(parser: ArgumentParser) -> None:
    parser.add_argument('--checkpoint-step', type=checkpoint_step, default=None, help='Step of checkpoint to resume from. If not set, will try to resume from the latest checkpoint in checkpoint directory. Otherwise, with -1, -2, etc., will try to resume from the last, second to last, etc. checkpoint in checkpoint directory.')
    parser.add_argument('--checkpoint-dir', type=str, default=None, help='Explicit run directory (with meta.json), base directory, or checkpoint_step_N directory. Overrides model-dir/model-name/run-name; a step directory selects that exact step.')


def register(parser: ArgumentParser) -> ArgumentParser:
    modes = parser.add_subparsers(dest='model_init', required=True, title='initialization modes')
    auto = modes.add_parser('auto', help='Train from scratch with depth-based scaling laws.',
                            prog=parser.prog,
                            description='Train from scratch by default. -1 selects automatic scaling for supported horizon/batch options. May load or train a tokenizer and contact the selected metrics board.',
                            epilog='Resume: gpt-lab train resume --help. Distributed: torchrun --standalone --nproc_per_node=8 -m gpt_lab.cli train ...')
    add_common_arguments(auto)
    add_auto_arguments(auto)
    auto.set_defaults(_handler='gpt_lab.cli.commands.base:run')
    resume = modes.add_parser('resume', help='Restore a run, optimizer, and dataloader checkpoint.',
                              description='Resume expensive training. The latest run and latest checkpoint are discovered automatically. Saved model/trainer configuration takes precedence over common training defaults.')
    add_common_arguments(resume)
    add_resume_arguments(resume)
    resume.set_defaults(_handler='gpt_lab.cli.commands.base:run')
    return auto


def resolve_checkpoint(args: Namespace) -> Namespace:
    """Compatibility adapter for checkpoint path resolution."""
    if not getattr(args, "checkpoint_dir", None):
        return Namespace(**vars(args))
    from gpt_lab.workflows.train_base import resolve_checkpoint as resolve_path
    return Namespace(**(vars(args) | resolve_path(args.checkpoint_dir, args.checkpoint_step)))


def run(args: Namespace, *, configure_optimizer=None, trainer_factory=None) -> None:
    from gpt_lab.utils.schemas import OptimizerConfig
    from gpt_lab.workflows.train_base import train_base

    ignored = {"_handler", "optim_config_path", "muon_qkv", "ds_config_path", "truncate_tokenizer", "fp8"}
    parameters = {key: value for key, value in vars(args).items() if key not in ignored}
    profile = None
    if args.model_init == "auto" or args.optim_config_path is not None:
        profile = OptimizerConfig.from_file(args.optim_config_path)
    if getattr(args, "muon_qkv", None) is not None:
        profile.groups["transformer"]["muon_qkv"] = args.muon_qkv
        profile = OptimizerConfig.model_validate(profile.model_dump())
    if configure_optimizer is not None:
        parameters["configure_optimizer"] = configure_optimizer
    if trainer_factory is not None:
        parameters["trainer_factory"] = trainer_factory
    train_base(optim_config=profile, **parameters)
