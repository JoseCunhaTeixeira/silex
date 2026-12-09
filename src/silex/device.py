"""The device keras trains and evaluates a network on."""

import os

import torch


def choose_device() -> str:
    """The device keras is to run on, set as KERAS_TORCH_DEVICE, which keras reads once, at its
    first import (call this before): the one a person set there, else CUDA when torch finds a
    GPU, else the CPU."""
    return os.environ.setdefault(
        "KERAS_TORCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
    )
