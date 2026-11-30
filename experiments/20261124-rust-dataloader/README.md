# Rust dataloader experiment

Python tokenization and packing limited CPU input throughput. The integrated loader uses end-to-end Rust for supported cached Parquet text and shares the Python loader’s packing and checkpoint semantics. Python fallback and packing-only Rust remain available through the existing loader and training CLI. See the [project README](../../README.md#dataloader-backends).

## Apple M2 training benchmark

The installed package compared batched Python and full Rust on the same cached ClimbMix shard `01061`, using GPT-2, batch size 16, 64-document tokenization chunks, four tokenizer threads, and one CPU rank. Each pair used four fresh processes per backend in alternating order and the same number of complete batches before the first epoch transition. Inputs, targets, and serialized checkpoint state matched in every pair.

Median throughput in millions of emitted non-BOS source tokens per second.

| Context | Rolling-16 Python | Rolling-16 Rust | Block-best-fit Python | Block-best-fit Rust |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 2.604 | 6.019 | 4.408 | 9.684 |
| 1,024 | 4.270 | 8.821 | 4.473 | 9.975 |
| 2,048 | 3.969 | 8.823 | 4.837 | 9.477 |
| 4,096 | 5.113 | 10.327 | 5.351 | 10.577 |
| 8,192 | 5.609 | 11.623 | 5.509 | 11.247 |

Full Rust delivered **1.96–2.31×** the median throughput of batched Python. The context-512 timings overlapped the final local install and test checks. All four repetitions are included.

## Archive

- [Exact benchmark runner](https://github.com/art-test-stack/gpt-lab/blob/b2862e67f6ff7458acc67ef02402a695f79072d1/experiments/20261124-rust-dataloader/benchmark.py)
- [80 timed observations, configuration, shard hash, and parity digests](https://github.com/art-test-stack/gpt-lab/blob/b2862e67f6ff7458acc67ef02402a695f79072d1/experiments/20261124-rust-dataloader/benchmark_paired_m2.json)
- [Run ranges, reproduction commands, and historical comparisons](https://github.com/art-test-stack/gpt-lab/blob/b2862e67f6ff7458acc67ef02402a695f79072d1/experiments/20261124-rust-dataloader/README.md)
