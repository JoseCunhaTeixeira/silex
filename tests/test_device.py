"""The device keras trains and evaluates on: the one a person sets in KERAS_TORCH_DEVICE, else CUDA
where torch finds a GPU, else the CPU; chosen by the scripts before keras is first imported."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from silex.device import choose_device

REPO = Path(__file__).parents[1]


@pytest.mark.parametrize(
    ("set_device", "gpu_found", "device"),
    [(None, True, "cuda"), (None, False, "cpu"), ("cpu", True, "cpu")],
    ids=["a GPU found", "no GPU", "a person's device"],
)
def test_the_device_is_a_persons_else_the_gpu_torch_finds_else_the_cpu(
    monkeypatch: pytest.MonkeyPatch, set_device: str | None, gpu_found: bool, device: str
) -> None:
    # Set before it is removed, so that what choose_device sets is undone too.
    monkeypatch.setenv("KERAS_TORCH_DEVICE", set_device or "")
    if set_device is None:
        monkeypatch.delenv("KERAS_TORCH_DEVICE")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu_found)

    assert choose_device() == device
    assert os.environ["KERAS_TORCH_DEVICE"] == device


@pytest.mark.parametrize("script", ["2_train.py", "3_retrain.py", "4_evaluate.py"])
def test_a_script_runs_keras_on_the_gpu_torch_finds(script: str) -> None:
    # A fresh interpreter, as keras reads its device once, at its first import: the script's
    # imports and settings run (not its run()), torch finding a GPU.
    code = "\n".join(
        [
            "import runpy",
            "import torch",
            "torch.cuda.is_available = lambda: True",
            f"runpy.run_path({str(REPO / 'scripts' / script)!r})",
            "from keras.src.backend.torch.core import get_device",
            "print(get_device())",
        ]
    )
    environment = {
        name: value for name, value in os.environ.items() if name != "KERAS_TORCH_DEVICE"
    }

    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=environment, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == "cuda"
