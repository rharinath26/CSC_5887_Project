# Pilot results

These results are an initial functionality check, not a final evaluation of the proposal. All three runs used `google/ddpm-cifar10-32` at revision `267b167dc01f0e4e61923ea244e8b988f84deb80`, Apple MPS, four samples, 50 DDIM sampling steps and seed 42. The same sample seed was used across runs.

- `reference_matched`: unmodified pretrained model; no project-specific fine-tuning.
- `clean_finetuned`: fine-tuned for 100 steps on 1,000 clean CIFAR-10 training images.
- `dropout_finetuned`: fine-tuned for 100 steps using the same images, with 10% of images marked for dropout. When a marked image was selected for training, each pixel had a 10% chance of being blanked across its RGB channels.

Both fine-tuning runs used batch size 4, learning rate 0.00001 and seed 42. The loss files record the noise-prediction training objective, not a direct measure of image quality. Mean loss for the first and last 25 training steps respectively was 0.0366 and 0.0256 for the clean run, and 0.0432 and 0.0358 for the dropout run. The four matching samples appear broadly similar across conditions; that small visual comparison does not establish a quality or diversity difference.

Each folder includes the generated samples and the original saved settings. Fine-tuned runs also include their loss logs. The referenced `runs/` and `data/` paths in those settings describe the original local run; they are not included in this repository. Model checkpoints and the dataset are not included. Results are from a single seed and do not include FID, reconstruction metrics, or independent statistical evaluation. The pretrained model's earlier CIFAR-10 training must be considered when selecting held-out evaluation data.
