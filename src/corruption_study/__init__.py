"""Corruption study: how fine-tuning a diffusion model on corrupted or synthetic data degrades it."""
from .config import ExperimentConfig
from .runner import run_all

__all__ = ["ExperimentConfig", "run_all"]
