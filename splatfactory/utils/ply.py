"""Save Gaussians as a standard 3D Gaussian Splatting PLY (readable by common 3DGS viewers)."""
from pathlib import Path

import numpy as np
import torch

from splatfactory.gaussians import Gaussians


def save_ply(gaussians: Gaussians, path: Path, sh_dc_only: bool = False) -> None:
    """x y z, nx ny nz, f_dc_0..2, f_rest_*, opacity (logit), scale_0..2 (log), rot_0..3 (wxyz)."""
    from plyfile import PlyData, PlyElement

    g = gaussians[0] if len(gaussians.shape) == 2 else gaussians
    means = g.means.float().cpu().numpy()
    sh = g.sh_coeffs.float().cpu()                      # [N, K, 3]
    f_dc = sh[:, 0].numpy()
    f_rest = (sh[:, 1:].transpose(1, 2).reshape(sh.shape[0], -1).numpy()  # 3DGS order: channel-major
              if not sh_dc_only and sh.shape[1] > 1 else np.zeros((sh.shape[0], 0), np.float32))
    opacity = torch.logit(g.opacities.float().clamp(1e-6, 1 - 1e-6)).cpu().numpy()[:, None]
    scales = g.scales.float().clamp_min(1e-12).log().cpu().numpy()
    quats = torch.nn.functional.normalize(g.quats.float(), dim=-1).cpu().numpy()
    names = (['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2']
             + [f'f_rest_{i}' for i in range(f_rest.shape[1])]
             + ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'])
    values = np.concatenate([means, np.zeros_like(means), f_dc, f_rest, opacity, scales, quats], 1).astype(np.float32)
    elements = np.empty(values.shape[0], dtype=[(n, 'f4') for n in names])
    for i, n in enumerate(names):
        elements[n] = values[:, i]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(elements, 'vertex')]).write(str(path))
