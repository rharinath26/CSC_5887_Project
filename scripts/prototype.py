#!/usr/bin/env python3
"""Small unconditional diffusion prototype for 32x32 RGB image manifests."""
import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn
from PIL import Image


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(64, 3, 3, padding=1))

    def forward(self, x, t):
        time = t[:, None, None, None].expand(-1, 1, x.shape[2], x.shape[3])
        return self.net(torch.cat((x, time), dim=1))


def read_image(path):
    with Image.open(path) as im:
        im = im.convert('RGB').resize((32, 32))
        data = torch.tensor(list(im.tobytes()), dtype=torch.float32)
    return data.reshape(32, 32, 3).permute(2, 0, 1) / 127.5 - 1


def save_image(tensor, path):
    data = ((tensor.clamp(-1, 1) + 1) * 127.5).to(torch.uint8)
    data = data.permute(1, 2, 0).contiguous().cpu().flatten().tolist()
    Image.frombytes('RGB', (32, 32), bytes(data)).save(path)


def device_for(name):
    if name == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        if torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is not available')
    if name == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS is not available')
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='CSV containing path and source columns')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--diffusion-steps', type=int, default=100)
    parser.add_argument('--dropout', type=float, default=0, help='Pixel dropout probability for corrupted rows')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.samples) <= 0 or args.diffusion_steps < 2 or not 0 <= args.dropout <= 1:
        parser.error('steps, batch size and samples must be positive; diffusion steps must be at least 2; dropout must be in [0, 1]')
    try:
        device = device_for(args.device)
        with open(args.manifest, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows or any(not row.get('path') or row.get('source') not in ('real', 'corrupted') for row in rows):
            raise ValueError('manifest must have nonempty path and real/corrupted source columns')
        images = [read_image(row['path']) for row in rows]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model = Denoiser().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    betas = torch.linspace(0.0001, 0.02, args.diffusion_steps, device=device)
    alphas = 1 - betas
    alpha_bar = torch.cumprod(alphas, 0)
    print(f'Training on {device} with {len(images)} images', flush=True)
    model.train()
    loss_path = output / 'loss.csv'
    with loss_path.open('w', newline='') as f:
        csv.writer(f).writerow(['step', 'loss'])
    for step in range(args.steps):
        indices = random.choices(range(len(images)), k=args.batch_size)
        batch = torch.stack([images[i] for i in indices]).to(device)
        if args.dropout:
            mask = torch.rand((len(indices), 1, 32, 32), device=device) < args.dropout
            affected = torch.tensor([rows[i]['source'] == 'corrupted' for i in indices], device=device)[:, None, None, None]
            batch = batch.masked_fill(mask & affected, -1)
        t = torch.randint(args.diffusion_steps, (len(indices),), device=device)
        noise = torch.randn_like(batch)
        a = alpha_bar[t, None, None, None]
        noisy = a.sqrt() * batch + (1 - a).sqrt() * noise
        loss = (model(noisy, t.float() / (args.diffusion_steps - 1)) - noise).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with loss_path.open('a', newline='') as f:
            csv.writer(f).writerow([step + 1, loss.item()])
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == args.steps:
            print(f'Step {step + 1}/{args.steps}: loss {loss.item():.4f}', flush=True)
    torch.save({'model': model.state_dict(), 'settings': vars(args)}, output / 'checkpoint.pt')
    model.eval()
    with torch.no_grad():
        x = torch.randn(args.samples, 3, 32, 32, device=device)
        for i in reversed(range(args.diffusion_steps)):
            t = torch.full((args.samples,), i / (args.diffusion_steps - 1), device=device)
            x = (x - betas[i] / (1 - alpha_bar[i]).sqrt() * model(x, t)) / alphas[i].sqrt()
            if i:
                variance = betas[i] * (1 - alpha_bar[i - 1]) / (1 - alpha_bar[i])
                x = x + variance.sqrt() * torch.randn_like(x)
        for i, sample in enumerate(x):
            save_image(sample, output / f'sample_{i:03d}.png')
    print(f'Saved checkpoint and samples to {output}', flush=True)


if __name__ == '__main__':
    main()
