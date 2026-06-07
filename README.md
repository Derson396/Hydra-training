# Hydra Training

This repository contains the training component for **Hydra**, the invisible watermarking method described in the article **Invisible and Resistant Watermark for AI-Generated Image Traceability**.

The attack and evaluation code is maintained separately in `Hydra-WEvade-attack`. This repository is focused on training watermark encoder/decoder models, inspecting training progress, and validating trained checkpoints.

## Background and Attribution

Hydra builds on the HiDDeN encoder-decoder watermarking architecture:

- Jiren Zhu, Russell Kaplan, Justin Johnson, and Li Fei-Fei, "HiDDeN: Hiding Data With Deep Networks", 2018.
- Original Lua/Torch implementation: <https://github.com/jirenz/HiDDeN>
- PyTorch implementation used as the base for this repository: <https://github.com/ando-khachatryan/HiDDeN>

This repository preserves the original MIT license from the PyTorch HiDDeN implementation. See `LICENSE`.

Hydra article citation: **available soon**.

## Repository Scope

This repository is intended for:

- Training Hydra/HiDDeN-style watermarking models.
- Training block-wise Hydra configurations with redundant message embedding.
- Continuing interrupted training runs from checkpoints.
- Inspecting run status and checkpoint progress.
- Running local validation on trained checkpoints.
- Running local hyperparameter sweeps for training configurations.

This repository is not intended to contain the WEvade attack loop or the article source. Attack and evaluation assets belong in `Hydra-WEvade-attack`.

## Project Layout

```text
.
|-- main.py                    # Training entry point
|-- train.py                   # Training and validation loop
|-- options.py                 # Training/model configuration classes
|-- model/                     # Encoder, decoder, discriminator, Hydra/HiDDeN model
|-- noise_layers/              # Differentiable noise layers used during training
|-- check_training_status.py   # Inspect or resume a training run
|-- run_model_sweep.py         # Launch and summarize training sweeps
|-- validate-trained-models.py # Validate checkpoints from completed runs
|-- test_model.py              # Run one trained checkpoint on one source image
|-- runfiles/                  # Example training shell commands
|-- LICENSE
`-- requirements.txt
```

Runtime artifacts such as datasets, checkpoints, logs, TensorBoard files, generated images, and sweep outputs should stay out of Git. The `.gitignore` is configured for those paths.

## Requirements

Python 3.10+ is recommended. Install PyTorch using the command appropriate for your CUDA or CPU environment from <https://pytorch.org/get-started/locally/>, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

TensorBoard support is optional at runtime. Use `--tensorboard` only when `tensorboardX` and `tensorboard` are installed.

## Dataset Layout

Hydra training follows the HiDDeN dataset convention and uses a standard torchvision image-folder layout. COCO-derived training subsets can be used as the base dataset.

```text
<data_root>/
|-- train/
|   `-- train_class/
|       |-- image_000001.jpg
|       `-- ...
`-- val/
    `-- val_class/
        |-- image_000001.jpg
        `-- ...
```

The class folder names are placeholders required by torchvision's image-folder loader. They do not represent semantic classes.

Ignored local dataset folders include `data/`, `coco/`, `coco2017/`, `coco_5k/`, and `coco_subset/`.

## Training

Start a new training run:

```bash
python main.py new --name hydra_training_run --data-dir ./coco --batch-size 16 --epochs 500
```

Common Hydra training options:

```bash
python main.py new \
  --name hydra_64bit_blocks32 \
  --data-dir ./coco \
  --batch-size 16 \
  --epochs 500 \
  --size 256 \
  --message 64 \
  --block-size 32 \
  --block-context 8 \
  --majority-loss 1.0 \
  --seam-loss 0.1 \
  --encoder-loss-weight 0.7 \
  --decoder-loss-weight 1.0 \
  --adversarial-loss-weight 0.001 \
  --early-stop-patience 12 \
  --early-stop-min-delta 0.0005
```

Use `--enable-fp16` for mixed-precision training and `--use-vgg` to use the VGG perceptual loss.

Noise layers can be enabled with `--noise`:

```bash
python main.py new \
  --name hydra_combined_noise \
  --data-dir ./coco \
  --batch-size 12 \
  --noise "crop((0.4,0.55),(0.4,0.55))+cropout((0.25,0.35),(0.25,0.35))+dropout(0.25,0.35)+resize(0.4,0.6)+jpeg()"
```

Each run writes artifacts under:

```text
runs/<experiment_name date-and-time>/
|-- checkpoints/
|-- images/
|-- train.csv
|-- validation.csv
|-- best_checkpoint.json
|-- options-and-config.pickle
`-- <experiment_name>.log
```

## Continue Training

Continue from the latest checkpoint in an existing run folder:

```bash
python main.py continue --folder "runs/hydra_training_run 2026.01.01--12-00-00"
```

You can override the dataset root, epoch target, or early-stopping settings:

```bash
python main.py continue \
  --folder "runs/hydra_training_run 2026.01.01--12-00-00" \
  --data-dir ./coco \
  --epochs 700 \
  --early-stop-patience 20
```

## Inspect Training Status

Inspect an existing run and get a suggested continue command:

```bash
python check_training_status.py --name hydra_training_run --runs-folder ./runs
```

Start or resume automatically when the script can infer a safe command:

```bash
python check_training_status.py \
  --name hydra_training_run \
  --execute \
  -- --data-dir ./coco --batch-size 16 --epochs 500
```

## Hyperparameter Sweeps

Plan a sweep without launching training:

```bash
python run_model_sweep.py --plan-only --data-dir ./coco
```

Run the configured sweep:

```bash
python run_model_sweep.py --execute --data-dir ./coco
```

Sweep summaries are written under `automation_outputs/`, which is ignored by Git.

## Validate Trained Models

Validate completed run folders:

```bash
python validate-trained-models.py --data-dir ./coco --runs_root ./runs --batch-size 1
```

Run a single trained checkpoint on one image:

```bash
python test_model.py \
  --options-file "runs/hydra_training_run 2026.01.01--12-00-00/options-and-config.pickle" \
  --checkpoint-file "runs/hydra_training_run 2026.01.01--12-00-00/checkpoints/hydra_training_run--best-bitwise.pyt" \
  --source-image ./coco/val/val_class/example.jpg
```

## Publication Notes

- Keep article source files outside the public repository contents.
- Keep datasets, checkpoints, local runs, and generated outputs out of Git unless a release explicitly requires them.
- Do not remove local training datasets, checkpoints, or ignored artifacts without explicit approval from the repository maintainer.
