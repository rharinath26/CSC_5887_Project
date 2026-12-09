# Image generator training on mixed data

This project studies how fine-tuning a pretrained image diffusion model on corrupted training data (pixel dropout) or on its own synthetic images affects what it generates. It sweeps the contaminated share of the training set from 0% to 100% and measures the damage mainly with FID and KID. It also compares replacing real images with generated ones against accumulating generated images over repeated generations.

## Pilot: a workflow feasibility check with no interpretable result

The pilot (`results/imagenet64_pilot/`, driven by `notebooks/corruption_study.ipynb`) confirmed that the Colab workflow runs end to end. **Its numbers cannot be interpreted**, for two reasons:

1. **25 fine-tuning steps at batch size 1**, so each model saw 25 images. That is too little training to change the pretrained model.
2. **FID computed over 20 generated vs 20 real images**, far too few for a stable estimate.

The evidence: the un-fine-tuned `pretrained_reference` scored FID **325.46**, while the `clean` fine-tune scored **325.34**. Fine-tuning changed nothing measurable, so differences between conditions are noise.

Setup: ImageNet-64 diffusion model, 100 CIFAR-10 images resized to 64x64, one seed, mixture levels 0/10/50/100%. For pixel dropout the percentage is the share of training images marked for corruption; each pixel of a marked image was blanked with probability 10%. Reconstruction metrics used 10 test images.

| Fine-tuning condition | FID | SSIM | LPIPS | CLIP similarity |
|---|---:|---:|---:|---:|
| Pretrained, no fine-tune | 325.5 | 0.709 | 0.168 | 0.867 |
| Clean | 325.3 | 0.754 | 0.115 | 0.879 |
| Dropout: 10% of images | 319.9 | 0.758 | 0.111 | 0.890 |
| Dropout: 50% of images | 335.5 | 0.718 | 0.178 | 0.854 |
| Dropout: 100% of images | 366.0 | 0.688 | 0.227 | 0.845 |
| Synthetic: 10% | 316.4 | 0.756 | 0.118 | 0.876 |
| Synthetic: 50% | 315.3 | 0.747 | 0.122 | 0.868 |
| Synthetic: 100% | 328.7 | 0.716 | 0.167 | 0.860 |

Pilot files: `results/imagenet64_pilot/README.md` explains which values were recovered from the completed notebook; generated images and checkpoints were not saved.

## Main run: Oxford-IIIT Pet at 64x64

Code is in `src/corruption_study/`; the Colab driver is `notebooks/pet64_main.ipynb`.

- **Data:** Oxford-IIIT Pet (37 cat and dog breeds). `trainval` (3,680 images) is the training set and `test` (3,669 images) is the evaluation set. Photos are center-cropped to the short side, then resized to 64x64 (the pilot's plain resize squashed the aspect ratio).
- **Model:** OpenAI `improved-diffusion` ImageNet-64 unconditional model (`imagenet64_uncond_100M_1500K`), pinned to upstream revision `1bc7bbbd`, checkpoint sha256-verified. Fine-tuned for 4,000 steps at batch size 64 (AdamW, learning rate 1e-5 with warmup and cosine decay, EMA weights, fp16). Images are sampled with 50-step DDIM.
- **Sweep:** two corruption types, **pixel dropout** (10% of pixels blanked, redrawn every step, in the marked images) and **synthetic replacement** (real images swapped for samples from the pretrained model), each at 0, 10, ..., 100% contamination. Marked and replaced sets are nested across levels so only the dose changes, not which images were chosen.
- **Metrics:** **FID and KID** on all 3,669 test images are the headline (clean-fid, `mode='clean'`), reported against a noise floor (FID between two halves of the real test set) and the un-fine-tuned model. Precision/recall (CLIP features) show whether degradation is loss of fidelity or of diversity. SSIM, LPIPS and CLIP cosine on noised-then-denoised test images are a reconstruction-fidelity probe, not a measure of generation quality.
- **Gate:** before the sweep, the fine-tuned `clean` model must beat the pretrained model by more than 3x the noise floor, the check the pilot failed.

| Phase | Runs | What | Rough A100 time |
|---|---:|---|---:|
| A | 22 | Dose-response, seed 0: reference, clean, both types at 10% steps | ~11 h |
| B | 18 | Seeds 1 and 2 at 0/25/50/75/100% (error bars) | ~9 h |
| C | 6 | Three recursive generations, replacement vs accumulation | ~3 h |

Every stage caches its output beside a hash of the config that produced it, so a disconnected Colab session resumes and a changed setting recomputes instead of reusing stale results. `notebooks/figures.ipynb` turns `results/pet64_main/summary.csv` into the charts in `results/pet64_main/figures/`.

### Known limitation

Pet removes CIFAR-10's duplicate-image overlap with ImageNet but **not category overlap**: ImageNet contains about 120 dog breeds, so the pretrained model has seen many of the classes it is fine-tuned on. This is **not an out-of-distribution test**.

## How to run

Local tests (CPU, no GPU or network; the torch-dependent pixel-dropout tests skip if torch is absent):

```bash
pip install pytest numpy
python -m pytest tests/ -q
```

Colab: upload or open `notebooks/pet64_main.ipynb` on an A100 runtime and run the cells in order. It installs the pinned dependencies, mounts Drive (outputs go to `MyDrive/corruption_study/pet64_main`), clones this repo and the pinned upstream code, then runs a smoke test and the gate before the three phases. Run each phase in its own session; rerunning after a disconnect skips finished runs. Unzip the exported results into `results/` and run `notebooks/figures.ipynb` for the charts.

## Open questions for the team

Items in the pilot record to resolve before relying on it:

- `results/imagenet64_pilot/summary_generations.csv` has `gen_2` and `gen_3` rows for the recursive runs, but `config.json` sets `generations: 1` and no run artifacts exist for those generations.
- That file and `summary_reconstructed.csv` disagree on the FID of every row they share (for example `clean`: 324.83 vs 325.34). It is not clear which is authoritative.
- `provenance.json`'s `experiment_sha256` is not produced by any code in `notebooks/corruption_study.ipynb`, so what it hashes is unknown.
