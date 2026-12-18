# Shared multi-reference DTW engine

This folder implements the alignment routines loaded by the dataset-specific
checkpoint-planner/dtw_transfer wrappers. It must be distributed or installed with
those wrappers; the planner repository alone does not contain this entire dependency.

## When to use it

Use labeled references to extend checkpoint boundaries to demonstrations that share
the fold sequence but execute at different speeds. The normal competition workflow
is driven from the checkpoint-planner wrapper, not by running every helper here.

1. Create manual reference checkpoints with FrameLine.
2. Export OOI crops or bounding-box fallback labels.
3. Precompute the configured coarse visual/numeric features.
4. Align reference/target sequences, rank matches and vote on boundaries.
5. Refine boundaries on the original frame timeline.
6. Inspect and validate transferred labels before planner training.

## Standalone usage

~~~text
python multi_reference_dtw_label_transfer.py --help
python multi_reference_dtw_label_transfer.py --config configs/multidtw_vith_stride10.yaml
~~~

Copy and edit the config before running. It may describe an older folder layout.
For Competition_Paper_Reprocessed_Dataset, use the dataset-specific wrapper and config
in checkpoint-planner/dtw_transfer instead.

## Inputs, settings and outputs

| Input/settings | Where configured | Output |
| --- | --- | --- |
| Reference videos and manual labels | Selection/reference paths | Candidate alignment paths and boundary proposals |
| Target episode streams | Target/modality paths | Transferred segment JSON |
| DINO weights/cache | DINO paths/settings | Feature cache |
| Coarse stride, modality weights, top-k and temperature | DTW/fusion settings | Reference ranking and boundary votes |
| Original-frame radius, before/after windows and feature sources | Refinement settings | Refined original-frame boundaries and diagnostics |

Read the exact selected config. Search radius, feature sources, episode selection
and top-k can differ between experiments. Keep a resolved config with the outputs.
Do not confuse normalized reference vote weights with individual DTW frame-pair costs.

## Environment and validation

Use the checkpoint-planner Python requirements and compatible PyTorch/DINO dependencies.
Video extraction needs OpenCV/FFmpeg; local-only model settings require populated weights.

Compare reference and target videos at transferred boundaries. Verify monotonicity,
frame bounds, vocabulary and complete coverage, including retries. A transferred
label is supervision produced by alignment, not independently hand-checked ground truth.

## How to use this guide

Run the workflow in order, not every Python file. All example paths in angle brackets
are placeholders. Run commands from this component's root unless stated otherwise.
Python commands with slash-separated relative paths work in PowerShell and a Unix shell.

- [Script/module reference](docs/SCRIPT_REFERENCE.md): source entry points, purpose, CLI arguments and top-level APIs.
- [Config reference](docs/CONFIG_REFERENCE.md): every included configuration and its actual current keys/values.
- [Previous README](docs/README_BEFORE_WORKFLOW.md): preserved original setup and historical notes.

Commands were checked against source and parsers. Full training, full dataset builds,
model restoration and robot services were not executed to write this documentation.
