"""ReSplat's recurrent update module, adapted to refine streaming ZipSplat Gaussians (the "streaming token refiner").

The update blocks (error attention, KNN point transformer, update head) are ReSplat's (Xu et al., MIT
license; its `src` package, weights at https://huggingface.co/haofeixu/resplat); this file only holds the adapter around them:
the ZipSplat <-> ReSplat parameterisation, the renderer used for the error maps, and the per-Gaussian
recurrent state initialised from the ZipSplat Gaussian-head tokens.

ReSplat itself is not vendored. Clone it and point RESPLAT_ROOT at the checkout (see README):
    export RESPLAT_ROOT=/path/to/resplat
The released refiner weights hold every parameter of `RefineModule`, so ReSplat's own checkpoint is only
read if it is present (it is not needed).
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision.transforms as T
from einops import rearrange
from torch import nn

from splatfactory.gaussians import Gaussians as ZGaussians
from splatfactory.utils import conversions as conv

RS_ROOT = Path(os.environ.get('RESPLAT_ROOT', Path(__file__).resolve().parents[3] / 'third_party' / 'resplat'))
RS_RES = 256  # ReSplat works on 256 x 256 images
RS_DL3DV = dict(experiment='dl3dv', checkpoint='pretrained/resplat-base-dl3dv-256x448-view8-1934a04c.pth', near=0.01, far=200.0)


def _add_resplat_to_path():
    if not (RS_ROOT / 'src').is_dir():
        raise FileNotFoundError(f'ReSplat not found at {RS_ROOT}: clone it and set RESPLAT_ROOT (see README).')
    if str(RS_ROOT) not in sys.path:  # ReSplat's `src` package (pointops is installed separately, see README)
        sys.path.insert(0, str(RS_ROOT))
    import matplotlib.cm
    if not hasattr(matplotlib.cm, 'get_cmap'):  # removed in matplotlib 3.9; ReSplat's vis code imports it
        import matplotlib
        matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap


# ----------------------------------------------------------------------------- quaternions
def wxyz_to_mat(q):
    return conv.quaternion_to_matrix(torch.cat([q[..., 1:], q[..., :1]], -1))


def mat_to_xyzw(R):
    q = conv.matrix_to_quaternion(R)
    return torch.cat([q[..., 1:], q[..., :1]], -1)


# ----------------------------------------------------------------------------- ReSplat model
def build_resplat(num_refine, device):
    """ReSplat's dl3dv encoder (only its update modules are used), as in resplat/scripts/infer_colmap.py."""
    _add_resplat_to_path()
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    import src.model.encoder.layer as rs_layer
    import src.model.encoder.point_transformer.layer as rs_pt

    def _mlp_rows(self, x, rows=1 << 19):
        """Point-wise MLP in row chunks: same result, bounded activations for millions of Gaussians."""
        if x.shape[0] <= rows:
            return self.fc2(self.act(self.fc1(x)))
        return torch.cat([self.fc2(self.act(self.fc1(x[i:i + rows]))) for i in range(0, x.shape[0], rows)], 0)

    rs_pt.MLP.forward = _mlp_rows
    _knn_attn = rs_pt.KNNAttention.forward

    def _knn_attn_rows(self, pxo, knn_idx=None, rows=1 << 18):
        """KNNAttention with queries in row chunks (same math; num_heads 1, qkv without bias)."""
        p, x, o = pxo
        if x.shape[0] <= rows:
            return _knn_attn(self, pxo, knn_idx=knn_idx)
        if knn_idx is None:
            knn_idx, _ = rs_pt.pointops.knn_query(self.knn_samples, p, o, p, o)
        wq, wk, wv = self.qkv.weight.chunk(3, 0)
        k, v = F.linear(x, wk), F.linear(x, wv)
        scale = wq.shape[0] ** -0.5
        out = []
        for i in range(0, x.shape[0], rows):
            idx = knn_idx[i:i + rows].long()
            q = F.linear(x[i:i + rows], wq)
            att = torch.softmax(torch.matmul(q.unsqueeze(1), k[idx].transpose(1, 2)) * scale, dim=2)
            out.append(self.proj(torch.matmul(att, v[idx]).squeeze(1)))
        return torch.cat(out, 0)

    rs_pt.KNNAttention.forward = _knn_attn_rows
    # the ResNet-18 feature extractor is part of the refiner weights: no torchvision download
    from torchvision.models import resnet18 as _resnet18
    rs_layer.resnet18 = lambda pretrained=False, **kw: _resnet18(weights=None)

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(RS_ROOT / 'config'), version_base=None):
        cfg_dict = compose(config_name='main', overrides=[
            f"+experiment={RS_DL3DV['experiment']}", 'mode=test', f'model.encoder.num_refine={num_refine}',
            f'dataset.image_shape=[{RS_RES},{RS_RES}]', 'output_dir=outputs/resplat'])
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper

    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)
    encoder, _ = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    wrapper = ModelWrapper(cfg.optimizer, cfg.test, cfg.train, encoder, None, decoder, [], None)
    ckpt = RS_ROOT / RS_DL3DV['checkpoint']
    if ckpt.is_file():
        state = torch.load(ckpt, map_location='cpu')
        wrapper.load_state_dict(state.get('state_dict', state), strict=False)
    return wrapper.to(device).eval().encoder, wrapper.decoder


# ----------------------------------------------------------------------------- views, projection, rendering
def resplat_context(data, s, near, far):
    img = data['context']['image'][0].float()
    V = img.shape[0]
    img = F.interpolate(img, size=(RS_RES, RS_RES), mode='bilinear', align_corners=False).clamp(0, 1)
    cam = data['context']['camera']
    K = cam.K[0].float().clone()
    size = cam.size[0].float()
    K[:, 0, :] /= size[:, 0:1]
    K[:, 1, :] /= size[:, 1:2]
    c2w = data['context']['pose'].Rt[0].float().clone()
    c2w[:, :3, 3] *= s
    dev = img.device
    return {'image': img[None], 'extrinsics': c2w[None], 'intrinsics': K[None],
            'near': torch.full((1, V), near, device=dev), 'far': torch.full((1, V), far, device=dev)}


def project_uv(points, view_id, ctx):
    """Normalised image coords of each point in its assigned view, plus validity."""
    c2w = ctx['extrinsics'][0][view_id]
    K = ctx['intrinsics'][0][view_id]
    pc = torch.einsum('nji,nj->ni', c2w[:, :3, :3], points - c2w[:, :3, 3])
    z = pc[:, 2:3]
    uv = torch.einsum('nij,nj->ni', K, pc)[:, :2] / z.clamp_min(1e-6)
    valid = (z[:, 0] > 1e-6) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
    return uv, valid


def world_covariance(scales, rot_xyzw, view_id, ctx):
    from src.model.encoder.common.gaussian_adapter import build_covariance

    rot = rot_xyzw / (rot_xyzw.norm(dim=-1, keepdim=True) + 1e-8)
    cov = build_covariance(scales, rot)
    R = ctx['extrinsics'][0][view_id][:, :3, :3]
    return R @ cov @ R.transpose(-1, -2)


def rs_render(means, cov, opac, harm, ctx):
    """ReSplat's renderer (gsplat antialiased, eps2d 0.1, covariances) -> [V, 3, H, W]."""
    from gsplat.rendering import rasterization

    K = ctx['intrinsics'][0].clone()
    K[:, 0] *= RS_RES
    K[:, 1] *= RS_RES
    viewmats = ctx['extrinsics'][0].inverse()
    quats = torch.zeros_like(means[:, :1]).expand(-1, 4) + torch.tensor([1.0, 0, 0, 0], device=means.device)
    step = max(1, int(1.5e7 // max(means.shape[0], 1)))  # view batches of <= ~15M Gaussian-views
    out = []
    for i in range(0, viewmats.shape[0], step):
        colors, _, _ = rasterization(
            means=means, quats=quats, scales=torch.ones_like(means), opacities=opac, colors=harm.permute(0, 2, 1),
            sh_degree=3, viewmats=viewmats[i:i + step], Ks=K[i:i + step], width=RS_RES, height=RS_RES,
            near_plane=ctx['near'][0, 0].item(), far_plane=ctx['far'][0, 0].item(),
            eps2d=0.1, rasterize_mode='antialiased', packed=False, render_mode='RGB', covars=cov)
        out.append(colors)
    return torch.cat(out, 0).permute(0, 3, 1, 2).clamp(0, 1)


def sample_maps_diff(maps, view_id, uv):
    """Differentiable per-token bilinear lookup of [V, C, H, W] maps."""
    grid = (uv * 2 - 1).to(maps.dtype)
    order = torch.argsort(view_id)
    parts = []
    for v in range(maps.shape[0]):
        sel = order[view_id[order] == v]
        if sel.numel():
            g = grid[sel].view(1, 1, -1, 2)
            parts.append(F.grid_sample(maps[v:v + 1], g, mode='bilinear', align_corners=False)[0, :, 0].T)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=order.device)
    return torch.cat(parts, 0)[inv]


def checkpoint_block(blk):
    """Activation-checkpoint one point-transformer block (ReSplat's own checkpointing path drops knn_idx)."""
    fwd = blk.forward

    def run(p, x, o, knn_idx):
        return fwd((p, x, o), knn_idx=knn_idx)

    def forward(pxo, knn_idx=None):
        if not torch.is_grad_enabled():
            return fwd(pxo, knn_idx=knn_idx)
        return torch.utils.checkpoint.checkpoint(run, *pxo, knn_idx, use_reentrant=False)

    blk.forward = forward


# ----------------------------------------------------------------------------- refine module
class RefineModule(nn.Module):
    """ReSplat's update modules with a per-Gaussian state initialised from the ZipSplat token (token_dim)."""

    def __init__(self, enc, token_dim, qnorm):
        super().__init__()
        cfg = enc.cfg
        self.cfg = cfg
        self.qnorm = qnorm
        self.same = cfg.refine_same_num_points
        self.mult, self.ld = cfg.init_gaussian_multiple, cfg.latent_downsample
        assert self.mult == 1 or self.same, 'per-Gaussian tokens only'
        self.hf = (RS_RES // self.ld) * ({4: 2, 16: 4}.get(self.mult, 1) if self.same else 1)
        self.state_bias = nn.Parameter(enc.update_proj.bias.detach().clone())
        self.state_proj = nn.Linear(token_dim, self.state_bias.numel())
        nn.init.zeros_(self.state_proj.weight)
        nn.init.zeros_(self.state_proj.bias)
        self.update_rgb_error_proj = enc.update_rgb_error_proj
        self.update_error_attn = enc.update_error_attn
        self.update_module = enc.update_module
        self.update_head = enc.update_head
        self.update_feature = enc.update_feature
        for p in self.update_feature.parameters():
            p.requires_grad = False
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def train(self, mode=True):
        super().train(mode)
        self.update_feature.eval()  # frozen BN statistics
        return self

    def _features(self, x):
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            feats = self.update_feature(self.norm(x))
        return torch.cat([F.interpolate(f.float(), size=(self.hf, self.hf), mode='bilinear', align_corners=True)
                          for f in feats], 1)

    def _update(self, pos, x, state):
        offset = torch.tensor([pos.shape[0]], device=pos.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.cfg.pt_update_amp):
            pxo = self.update_module[0]([pos, x, offset])
            state = (self.update_module[1](pxo) + state).float()
            delta = self.update_head(state).float()
        return state, delta

    def forward(self, zs_gauss, token_feat, gauss_token, view_id, patch_uv, ctx, s, n_iter):
        """One ReSplat-frame Gaussian parameter dict per iteration (inference path)."""
        V = ctx['image'].shape[1]
        N = zs_gauss.num_gaussians
        with torch.no_grad():
            means = zs_gauss.means.float() * s
            scales = zs_gauss.scales.float() * s
            R_w = wxyz_to_mat(F.normalize(zs_gauss.quats.float(), dim=-1))
            R_c = ctx['extrinsics'][0][view_id][:, :3, :3].transpose(-1, -2) @ R_w
            rot = mat_to_xyzw(R_c) * self.qnorm
            opac_raw = torch.logit(zs_gauss.opacities.float().clamp(1e-6, 1 - 1e-6)).unsqueeze(-1)
            sh = rearrange(zs_gauss.data_[..., ZGaussians.SH_START:].float(), 'n (k c) -> n c k', c=3)
            harm = means.new_zeros(N, 3, 16)
            harm[..., :sh.shape[-1]] = sh
            shs = harm.flatten(1)
            gt = ctx['image'][0]
            gt_feat = self._features(gt)
        state = self.state_bias + self.state_proj(token_feat.float())[gauss_token]
        outputs = []
        for _ in range(n_iter):
            means, scales, rot, opac_raw, shs = (t.detach() for t in (means, scales, rot, opac_raw, shs))
            with torch.no_grad():
                cov = world_covariance(scales, rot, view_id, ctx)
                render = rs_render(means, cov, opac_raw.squeeze(-1).sigmoid(), shs.view(N, 3, 16), ctx)
                corr = self._features(render) - gt_feat
                rgb_err = render - gt
                if self.mult != 4:
                    rgb_err = F.pixel_unshuffle(rgb_err, self.ld)
                uv, valid = project_uv(means, view_id, ctx)
                uv = torch.where(valid[:, None], uv, patch_uv)
            err = rearrange(corr, 'v c h w -> 1 (v h w) c') + self.update_rgb_error_proj(
                rearrange(rgb_err, 'v c h w -> 1 (v h w) c'))
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.cfg.use_amp):
                for blk in self.update_error_attn:
                    err = blk(err, v=V, h=self.hf, w=self.hf)
            err_map = rearrange(err.float(), '1 (v h w) c -> v c h w', v=V, h=self.hf, w=self.hf)
            err_tok = sample_maps_diff(err_map, view_id, uv)
            x = torch.cat((means, scales, rot, opac_raw, shs, state, err_tok), -1)
            if self.training:
                state, delta = torch.utils.checkpoint.checkpoint(self._update, means.contiguous(), x, state,
                                                                 use_reentrant=False)
            else:
                state, delta = self._update(means.contiguous(), x, state)
            dm, ds, dr, do, dsh = delta.split((3, 3, 4, 1, 48), -1)
            means = means + dm
            scales = (scales + ds).clamp(min=self.cfg.gaussian_adapter.clamp_min_scale)
            rot = rot + dr
            opac_raw = opac_raw + do
            shs = shs + dsh
            outputs.append(dict(means=means, scales=scales, rot=rot, opac_raw=opac_raw, shs=shs))
        return outputs
