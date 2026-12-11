"""Frozen, image-only fixed-object D405 readout used by the live and target path."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_FIXED24_DIR = Path(__file__).resolve().parents[1] / "runs/vision_stage0_e01R2L/fixed_objects/precision2_ppf"
FIXED24_KIND = "fixed24_rgbd_20261204"
HASHES = {
    "fixed24_local.ts": "3148a1a89b9446e44530eed359488f3999e70659b1f211cf5e527cbb12106943",
    "ppf_bank.npz": "a752d0779d4965468043a8aae4dc82831f33454708f2ff1a694cbd71cde5827e",
    "deploy.py": "397817abde87fbd9a717f35ef499d94b167154ba79bd0294da2ccf45fa10ce7c",
    "point_pairs.py": "7740cf48ffde2af07419f9ca9a717c5fdd07dc56edcd669cbd98e6e574927c92",
}


def aligned_rotation(code: torch.Tensor) -> torch.Tensor:
    """Recover the row-major hand-frame rotation after scalar latent normalization."""
    return (F.normalize(code[..., -9:], dim=-1) * math.sqrt(3.0)).unflatten(-1, (3, 3))


def relative_rotation(current: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    return aligned_rotation(goal) @ aligned_rotation(current).transpose(-1, -2)


def _verify(directory):
    for name, digest in HASHES.items():
        with (directory / name).open("rb") as source:
            sha = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                sha.update(chunk)
        if sha.hexdigest() != digest:
            raise ValueError(f"Fixed24 release digest mismatch for {directory / name}")


def _load_backend(directory):
    # Give the vendor module a package name so its relative point_pairs import is isolated.
    key = "_revo3_fixed24_readout_20261204"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, directory / "deploy.py",
                                                       submodule_search_locations=[str(directory)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(key, None)
            raise
    return sys.modules[key].AlignedRGBD


class Fixed24Readout(nn.Module):
    d_z = 192
    img_hw = (96, 128)

    def __init__(self, backend, directory, temporary=None):
        super().__init__()
        self.backend = backend
        self.directory = directory
        self._temporary = temporary
        self.forward_calls = 0
        self.requires_grad_(False).eval()

    @classmethod
    def load(cls, path=None, *, device="cpu", workers=4, batch_size=32):
        source = Path(path or DEFAULT_FIXED24_DIR).resolve()
        directory = source
        temporary = None
        try:
            if source.is_file():
                temporary = tempfile.TemporaryDirectory(prefix="supermimic_fixed24_")
                directory = Path(temporary.name)
                with zipfile.ZipFile(source) as archive:
                    for name in HASHES:
                        with archive.open(name) as src, (directory / name).open("wb") as dst:
                            shutil.copyfileobj(src, dst)
            _verify(directory)
            backend = _load_backend(directory).load(
                directory / "fixed24_local.ts", directory / "ppf_bank.npz", device=device,
                workers=workers, batch_size=batch_size, solve_chunk=64, trigger_cost=0.5,
                accept_margin=0.06, accept_max=1.45,
            )
            return cls(backend, directory, temporary)
        except BaseException:
            if temporary is not None:
                temporary.cleanup()
            raise

    def train(self, mode=True):
        return super().train(False)

    def set_freeze_mode(self, *, freeze_backbone, freeze_proj_head):
        if not (freeze_backbone and freeze_proj_head):
            raise ValueError("The released fixed24 readout requires a frozen backbone and projection.")

    @torch.no_grad()
    def forward(self, rgbd_bchw, *, normalize=False):
        self.forward_calls += 1
        code = self.backend(rgbd_bchw).clone()
        return F.normalize(code, dim=-1) if normalize else code

    def encode_goal(self, rgbd_bchw, *, normalize=False):
        return self(rgbd_bchw, normalize=normalize)

    def close(self):
        self.backend.close()
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def checkpoint_config(self, ckpt_path):
        """Store immutable release files once for all checkpoints in this directory."""
        dst = Path(ckpt_path).resolve().parent / "fixed24_rgbd"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_dir():
            with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".fixed24_") as temp:
                new_dir = Path(temp) / "release"
                new_dir.mkdir()
                for name in HASHES:
                    try:
                        os.link(self.directory / name, new_dir / name)
                    except OSError:
                        shutil.copy2(self.directory / name, new_dir / name)
                try:
                    new_dir.rename(dst)
                except OSError:
                    if not dst.is_dir():
                        raise
        if getattr(self, "_verified_sidecar", None) != dst:
            _verify(dst)
            self._verified_sidecar = dst
        return {"vis_readout_kind": FIXED24_KIND, "fixed24_readout_dir": dst.name,
                "fixed24_readout_sha256": HASHES.copy(), "fixed24_appearance": True,
                "d_z": self.d_z, "img_hw": list(self.img_hw)}

    @classmethod
    def from_checkpoint_payload(cls, payload, ckpt_path, *, device="cpu"):
        if payload["vis_readout_kind"] != FIXED24_KIND or payload["fixed24_readout_sha256"] != HASHES:
            raise ValueError("Checkpoint fixed24 release metadata does not match the verified readout.")
        return cls.load(Path(ckpt_path).resolve().parent / payload["fixed24_readout_dir"], device=device)
