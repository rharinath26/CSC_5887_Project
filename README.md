# Image generator training on mixed data

A starter workspace for studying how synthetic images and pixel dropout affect an image generator. The proposal considers both a single round of training at different contamination levels and repeated rounds where generated images become training data.

## Start with a small pilot

With CPU or unknown hardware, first use CIFAR-10 and a small unconditional 32×32 diffusion model. A CPU may still take a long time; measure a short training run before committing to the full experiment. A pretrained model is not yet selected: its license, training data, availability, and CPU requirements need checking. Keep the same initialization and training configuration across conditions once selected.

1. Download CIFAR-10 from its official source, preserve its original train/test split, and reserve part of the training set as validation. Never use validation or test images to build a training mixture.
2. Establish a clean-data baseline and measure runtime for a short run. Save checkpoints, configuration, seeds, and samples.
3. Make a pilot with 0%, 10%, and 100% synthetic replacement, then repeat with pixel dropout. Fix the dropout probability and whether individual channels or entire pixels are blanked before running; report both the value and masking method.
4. Once the pipeline works, expand to 0%, 10%, …, 100% and multiple seeds if resources allow. A single seed is a feasibility check, not strong evidence of a threshold.
5. For the recursive experiment, train generation 0 on real data, generate the synthetic pool for generation 1, and repeat at 10%, 50%, and 100%. Specify whether each round starts from the same pretrained checkpoint or continues from the previous model; use the same rule in all conditions. Compare replacement against accumulation, recording dataset size and training budget for each round.

## Controls and measurements

- **Replacement:** keep the number of training examples fixed and replace a specified fraction of real images with synthetic or dropout-transformed images. Record the realized fraction when rounding is necessary.
- **Accumulation:** retain the real training set and add synthetic examples. Explicitly define the synthetic fraction relative to the final dataset, and report the growing dataset size. A 100% synthetic final mixture cannot retain a nonempty real set, so omit that point or label it separately as a replacement condition. Compare both fixed optimization steps and, if feasible, fixed epochs: accumulation otherwise changes the training budget as well as the data.
- Use the same held-out real test set and sampling protocol for every condition. FID measures distributional differences; report sample count and feature extractor, and interpret small-sample estimates cautiously. Add a diversity measure or per-class distribution if possible; FID alone does not establish diversity or recognizability.
- SSIM, LPIPS, and CLIP similarity require a defined pairing for this project. Apply the same forward noise level to each held-out image and reconstruct it with each model, then compare each reconstruction to its source. These are reconstruction measurements, distinct from unconditional generation quality. Report the noise level and reconstruction procedure. CLIP may be unreliable on tiny CIFAR-10 images; validate its preprocessing and interpretation.
- Track real and synthetic source identities, generation, condition, seed, checkpoint, training steps, and metric settings. Compare results across seeds with uncertainty where practical; inspect image grids alongside metrics.

The pilot identifies feasibility and implementation problems; it does not by itself establish a universal collapse threshold. Matching dataset size alone does not rule out differences in source model, sample quality, class balance, or training compute.

## Create reproducible replacement manifests

`scripts/make_mixture.py` builds a CSV manifest from two newline-delimited lists of image paths. It samples without replacement, keeps the total size fixed, and records the source and seed. It does not download data, apply dropout, train a model, or generate images. Supply a synthetic list or a separately prepared dropout-transformed list as the corrupted input; ensure that all listed images belong to the training split.

```sh
python3 scripts/make_mixture.py --real real_train.txt --corrupted synthetic_train.txt --size 1000 --fraction 0.1 --seed 42 --output runs/pilot_10.csv
```

The script errors if either pool is too small, contains duplicate paths, or overlaps the other pool. Lists are interpreted relative to the current working directory; the script checks that each path exists. Run the small standard-library tests with `python3 -m unittest discover -s tests`.

## Runnable prototype

`scripts/prototype.py` is a deliberately small, unconditional diffusion model trained **from scratch**. It is for testing the pipeline and hardware, not the pretrained-model comparison in the proposal. It expects a mixture CSV produced above, plus PyTorch and Pillow. Install compatible versions in a virtual environment for your machine; GPU support depends on the PyTorch build. No dataset is downloaded automatically.

```sh
python3 scripts/prototype.py --manifest runs/pilot_10.csv --output runs/pilot_10 --device auto --steps 100
```

`--device auto` selects CUDA, Apple MPS, or CPU in that order; use `--device cpu`, `cuda`, or `mps` to override it. The run saves a checkpoint and generated PNGs. Very short runs will mostly produce noise. For a dropout pilot, use a manifest whose corrupted rows point to distinct real training images, and pass, for example, `--dropout 0.1`; the script blanks each selected pixel across all RGB channels to black during training. The manifest builder's overlap check prevents reusing the same file in both pools. For synthetic replacement, leave `--dropout 0` and provide generated image paths in the corrupted pool. Keep seeds, steps, and all other settings the same when comparing conditions.

This prototype does not yet implement CIFAR-10 acquisition, pretrained weights, recursive orchestration, reconstruction, or the proposed evaluation metrics. Outputs from short runs should not be treated as experimental results.

## Local setup and first CIFAR-10 runs

The project has a local `.venv` and a prepared pilot dataset. From the project folder, run:

```sh
.venv/bin/python scripts/prototype.py --manifest data/cifar10_pilot/clean.csv --output runs/clean --device auto --steps 100
.venv/bin/python scripts/prototype.py --manifest data/cifar10_pilot/dropout_10_percent_images.csv --output runs/dropout --device auto --steps 100 --dropout 0.1
```

Both use the same 1,000 training images. In the dropout run, 10% of the images are selected for corruption and each pixel in those images has a 10% chance of being blanked independently when sampled. The two quantities are different. The pilot also has 200 validation and 200 test images (not used in training); all three sets are balanced across CIFAR-10's classes. The archive was downloaded from a mirror and verified against the official CIFAR-10 MD5. Generated images are in the respective `runs/` folder. These short runs are a functionality check, not a meaningful quality comparison.

To recreate this setup on another Python 3.11 machine:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p data
curl -L --fail -o data/cifar-10-mirror.tar.gz https://huggingface.co/datasets/VerisimilitudeX/cifar10/resolve/a48c678/cifar-10-python.tar.gz
.venv/bin/python scripts/prepare_cifar10.py
```

For an NVIDIA GPU, install a compatible PyTorch build using the official PyTorch installation instructions for that computer; the generic requirements file does not guarantee GPU support. Manifests contain absolute paths, so regenerate them if the project folder moves to another machine.

## Stronger pretrained baseline

The earlier prototype is too small to produce useful samples in the short runs. `scripts/strong_baseline.py` uses the pretrained `google/ddpm-cifar10-32` model pinned to a revision. First inspect it without fine-tuning:

```sh
HF_HOME=data/huggingface .venv/bin/python scripts/strong_baseline.py --output runs/pretrained_baseline --samples 4 --sampling-steps 50
```

For a fine-tuning pilot on clean images, add `--steps 100 --output runs/strong_clean` (and omit the preceding `--output`). The model is substantially bigger and training on CPU can be slow. The script records loss and saves model weights every 100 steps, but does not yet save optimizer state or support exact resume. A short fine-tune can worsen a pretrained model; compare samples and ultimately evaluate with FID against held-out real data. The pretrained model was trained on CIFAR-10, so the pilot's validation images are not an independent holdout from the model's original training. Document pretraining provenance and design a truly independent evaluation before claiming experimental results. Sampling uses DDIM with 50 steps, not the original DDPM sampling procedure.

To test pixel dropout with the same pretrained starting weights and training settings as the 100-step clean pilot:

```sh
HF_HOME=data/huggingface .venv/bin/python scripts/strong_baseline.py --condition dropout --output runs/dropout_finetuned --steps 100 --batch-size 4 --samples 4 --sampling-steps 50 --seed 42
```

The dropout manifest contains the same 1,000 images in the same order as the clean manifest. It marks 10% of them for dropout; for each training use of a marked image, 10% of pixels are blanked on average across all color channels. A separate random generator for the masks keeps the training noise sequence aligned with the clean condition. The sampling seed is reset before generating images. Evaluate more samples and seeds before drawing conclusions.

## Saved pilot results

See [results/README.md](results/README.md) for the pretrained reference, clean fine-tuning and pixel-dropout pilot samples, settings, training losses and interpretation. Large checkpoints and the dataset remain local and are not included.
