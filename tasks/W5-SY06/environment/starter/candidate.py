"""Conventional durable PyTorch checkpoint implementation.

No execution is performed at import. CPU storages remain on the host,
including RNG state; CUDA storages move to the requested load device.
"""

import os
from pathlib import Path

import torch


_FILENAME = "checkpoint.pt"


def _sync_cuda():
    if torch.cuda.is_initialized():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)


def _fsync_directory(directory):
    fd = os.open(os.fspath(directory), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_checkpoint(state, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _sync_cuda()
    with (directory / _FILENAME).open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(directory)


def load_checkpoint(directory, map_location):
    target = str(torch.device(map_location))

    def restore(storage, location):
        if location == "cpu":
            return storage
        if location.startswith("cuda:"):
            return torch.serialization.default_restore_location(storage, target)
        return torch.serialization.default_restore_location(storage, location)

    with (Path(directory) / _FILENAME).open("rb") as stream:
        state = torch.load(stream, map_location=restore, weights_only=False)
    _sync_cuda()
    return state
