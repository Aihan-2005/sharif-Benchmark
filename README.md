# Sign-language translation benchmarks

This repository brings together two research codebases for pose-based sign-language understanding. Choose the system that matches your input and evaluation goal, then work inside that directory. Each has its own dependency pins, data preparation steps and checkpoint requirements.

| System | Use it for | Start here |
| --- | --- | --- |
| **StreamSLST** | Find signed sentence boundaries in a continuous pose stream and translate each localized segment. | [Architecture, datasets and training](StreamSLST/README.md) |
| **Uni-Sign** | Run the accompanying sign-language understanding models, including pose extraction and online inference. | [Model setup, checkpoints and citation](uni-sing/README.md) · [Demo instructions](uni-sing/demo/README.md) |

## Working with StreamSLST

The [configuration](StreamSLST/config.py) accepts `BOBSL`, `PHOENIX`, `CSL` or `H2S` through `DATASET`. Use `SLT_DATA_ROOT` to select the local dataset directory. The guide describes the expected pose arrays and subtitle timings. [Data synthesis tools](StreamSLST/data_synth/README.md) cover preparation of continuous streams.

## Working with Uni-Sign

Use a separate environment for the requirements in `uni-sing/`. For example, StreamSLST pins PyTorch 2.6, while Uni-Sign pins PyTorch 2.1.1 with CUDA 12.1. Obtain the checkpoint and data listed for the experiment or demo you choose.

When comparing results, record the dataset split, input representation, checkpoint and metric for each run. Refer to the individual project guides for research credits and model-specific instructions.
