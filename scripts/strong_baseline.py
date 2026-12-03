#!/usr/bin/env python3
"""Sample or fine-tune a pretrained CIFAR-10 DDPM on clean or pixel-dropout images."""
import argparse
import csv
import json
import random
from pathlib import Path

import safetensors.torch  # Required by some diffusers/safetensors combinations.
import torch
from diffusers import UNet2DModel, DDPMScheduler, DDIMScheduler
from prototype import device_for, read_image, save_image

MODEL = 'google/ddpm-cifar10-32'
REVISION = '267b167dc01f0e4e61923ea244e8b988f84deb80'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--condition', choices=['clean', 'dropout'], default='clean')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--steps', type=int, default=0, help='Fine-tuning steps; 0 samples pretrained model')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--sampling-steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.steps < 0 or min(args.batch_size, args.samples, args.sampling_steps) < 1 or args.sampling_steps > 1000:
        parser.error('Invalid step count, batch size, sample count, sampling steps')
    device = device_for(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = UNet2DModel.from_pretrained(MODEL, revision=REVISION, low_cpu_mem_usage=False).to(device)
    scheduler = DDPMScheduler.from_pretrained(MODEL, revision=REVISION)
    manifest = ('data/cifar10_pilot/clean.csv' if args.condition == 'clean'
                else 'data/cifar10_pilot/dropout_10_percent_images.csv')
    with (output / 'settings.json').open('w') as f:
        json.dump({**vars(args), 'model': MODEL, 'revision': REVISION, 'actual_device': device, 'manifest': manifest, 'learning_rate': 0.00001, 'pixel_dropout_probability': 0.1 if args.condition == 'dropout' else 0.0}, f, indent=2)
    if args.steps:
        with open(manifest, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows or any(row.get('source') not in ('real', 'corrupted') or not row.get('path') for row in rows):
            parser.error('Manifest must contain image paths and real/corrupted source labels')
        if args.condition == 'clean' and any(row['source'] != 'real' for row in rows):
            parser.error('Clean condition requires only real image labels')
        images = [read_image(row['path']) for row in rows]
        dropout_rng = torch.Generator(device='cpu').manual_seed(args.seed + 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.00001)
        model.train()
        with (output / 'loss.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'loss'])
            for step in range(1, args.steps + 1):
                indices = random.choices(range(len(images)), k=args.batch_size)
                batch = torch.stack([images[i] for i in indices]).to(device)
                if args.condition == 'dropout':
                    mask = torch.rand((len(indices), 1, 32, 32), generator=dropout_rng).to(device) < 0.1
                    affected = torch.tensor([rows[i]['source'] == 'corrupted' for i in indices], device=device)[:, None, None, None]
                    batch = batch.masked_fill(mask & affected, -1)
                noise = torch.randn_like(batch)
                timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (len(batch),), device=device).long()
                noisy = scheduler.add_noise(batch, noise, timesteps)
                prediction = model(noisy, timesteps).sample
                loss = (prediction - noise).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                writer.writerow([step, loss.item()])
                if step == 1 or step % 50 == 0 or step == args.steps:
                    f.flush()
                    print(f'Step {step}/{args.steps}: loss {loss.item():.4f}', flush=True)
                if step % 100 == 0 or step == args.steps:
                    model.save_pretrained(output / 'model', safe_serialization=True)
        print('Saved fine-tuned model weights. Optimizer state is not saved; exact resumption is not supported.')
    # Keep initial sample noise consistent between reference and fine-tuned runs.
    torch.manual_seed(args.seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    sampler = DDIMScheduler.from_config(scheduler.config)
    sampler.set_timesteps(args.sampling_steps, device=device)
    model.eval()
    print(f'Sampling on {device} using {args.sampling_steps} denoising steps', flush=True)
    with torch.no_grad():
        for i in range(args.samples):
            x = torch.randn((1, 3, 32, 32), device=device)
            for t in sampler.timesteps:
                x = sampler.step(model(x, t).sample, t, x).prev_sample
            save_image(x[0], output / f'sample_{i:03d}.png')
    print(f'Saved samples to {output}', flush=True)


if __name__ == '__main__':
    main()
