"""Streaming token refiner: ReSplat's recurrent update module (resplat_refiner.py) applied to the
accumulated map. The update network stays in autograd; render-error observations are detached.
"""
import torch
import math
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint

from splatfactory.gaussians import Gaussians


def quaternion_product(a, b):
    """wxyz Hamilton product; avoids matrix->quaternion sqrt(0) backward."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,
                        aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx,
                        aw*bz+ax*by-ay*bx+az*bw), -1)


def canonical_quaternion(q):
    q = F.normalize(q, dim=-1, eps=1e-8)
    return torch.where(q[..., :1] < 0, -q, q)


def rotate_sh_gsplat(sh, rotation):
    """Rotate degree <=3 in gsplat's exact real-SH basis, not e3nn's axis order.

    Determine the small band rotation matrices from an overdetermined set of
    directions. Double precision limits solve error; no CUDA extension needed.
    """
    from gsplat.cuda._torch_impl import _eval_sh_bases_fast
    k = sh.shape[-2]
    if k not in (1,4,9,16):
        raise ValueError('Supported SH degrees: 0..3')
    i = torch.arange(48, device=sh.device, dtype=torch.float64)+.5
    z = 1-2*i/48
    phi = i*(math.pi*(3-math.sqrt(5)))
    r = (1-z*z).sqrt()
    dirs = torch.stack((r*phi.cos(), r*phi.sin(), z), -1)
    bases = _eval_sh_bases_fast(k, dirs)
    rotated_dirs = torch.einsum('mi,bij->bmj', dirs, rotation.double())
    rotated_bases = _eval_sh_bases_fast(k, rotated_dirs)
    transform = torch.linalg.pinv(bases) @ rotated_bases
    return torch.einsum('bij,bnjc->bnic', transform.to(sh), sh)


def cat_scenes(*scenes):
    scenes = [s for s in scenes if s is not None]
    width = max(s.data_.shape[-1] for s in scenes)
    return Gaussians(torch.cat([F.pad(s.data_, (0, width-s.data_.shape[-1]))
                                for s in scenes], dim=-2))


def select_views(start, end, current_views, history_views, stride=1):
    """Bounded causal window; history covers early and recent observations."""
    if int(stride) != stride or stride < 1:
        raise ValueError('Condition stride must be a positive integer')
    def evenly(lo, hi, count):
        if hi <= lo or count <= 0:
            return []
        candidates = list(range(lo, hi, int(stride)))
        indices = torch.linspace(0, len(candidates)-1, min(count, len(candidates))).round().long().tolist()
        return [candidates[i] for i in indices]
    history = evenly(0, start, history_views)
    return history + evenly(start, end, current_views), history


def preservation_loss(render, reference, gt, margin=0.0):
    """Penalize worsening old-view pixels, not improvements over the old map."""
    old_error = (reference.detach()-gt).square().mean(dim=-3)
    new_error = (render-gt).square().mean(dim=-3)
    return (new_error-old_error-float(margin)).clamp_min(0).mean()


def gaussian_change(scene, reference, count):
    if count == 0:
        return scene.data_.sum()*0
    new, old = scene[0][:count], reference[0][:count].detach()
    displacement = ((new.means-old.means) / old.scales.detach().clamp_min(1e-3))
    return (F.smooth_l1_loss(displacement, torch.zeros_like(displacement))
            + 0.1*F.smooth_l1_loss(new.scales.clamp_min(1e-6).log(), old.scales.clamp_min(1e-6).log())
            + 0.1*(1-(F.normalize(new.quats, dim=-1)*F.normalize(old.quats, dim=-1)).sum(-1).abs()).clamp_min(0).mean()
            + 0.1*F.mse_loss(new.opacities, old.opacities)
            + 0.01*F.mse_loss(new.sh_coeffs, old.sh_coeffs))


class _Plugin:
    """The refiner pieces the networks use (formerly an external plugin)."""
    from splatfactory.models.networks import resplat_refiner as ev
    RefineModule = ev.RefineModule
    checkpoint_block = staticmethod(ev.checkpoint_block)
    sample_maps_diff = staticmethod(ev.sample_maps_diff)


class StreamingRefiner(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.plugin = _Plugin
        self.ev = _Plugin.ev
        self.ev._add_resplat_to_path()
        try:
            import pointops  # noqa: F401: fail before loading the large ReSplat model
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                'ReSplat pointops extension is unavailable/incompatible. Use a Python/PyTorch/CUDA '
                'environment with a matching pointops build (see README, "ReSplat and pointops").'
            ) from exc
        # Built eagerly on the CPU, before optimizer/DDP construction. The weights come from the parent
        # model's `joint_refiner.init` (or a full checkpoint); `checkpoint` optionally holds a plugin-format
        # {'refine': state_dict, 'args': {'qnorm': ...}} start point.
        encoder, _ = self.ev.build_resplat(cfg.iterations, torch.device('cpu'))
        weights = torch.load(cfg.checkpoint, map_location='cpu', weights_only=False) if cfg.get('checkpoint') else None
        qnorm = float(weights['args']['qnorm']) if weights is not None else float(cfg.qnorm)
        self.network = self.plugin.RefineModule(encoder, 1536, qnorm)
        if weights is not None:
            self.network.load_state_dict(weights['refine'], strict=True)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Older plugins registered the same layers under update_0/1.
        # Recursive loading supports parent-model resume without relaxing strict.
        for index in (0, 1):
            old_prefix = f'{prefix}network.update_{index}.'
            new_prefix = f'{prefix}network.update_module.{index}.'
            for key in list(state_dict):
                if key.startswith(old_prefix):
                    renamed = new_prefix + key[len(old_prefix):]
                    if renamed in state_dict:
                        error_msgs.append(f'Ambiguous refiner checkpoint: both {key} and {renamed} exist.')
                    else:
                        state_dict[renamed] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def initial_state(self, tokens, gaussians_per_token):
        return (self.network.state_bias + self.network.state_proj(tokens.float())).repeat_interleave(
            gaussians_per_token, dim=0)

    def forward(self, scene, state, source_views, patch_uv, context, views, scale):
        rm, ev = self.network, self.ev
        group = {k: v[:, views] if getattr(v, 'shape', None) is not None
                 and len(v.shape) >= 2 and v.shape[1] == context['image'].shape[1] else v
                 for k, v in context.items()}
        ctx = ev.resplat_context({'context': group}, scale, self.cfg.near, self.cfg.far)
        g = scene[0]
        n = g.num_gaussians
        means, scales = g.means.float()*scale, g.scales.float()*scale
        with torch.no_grad():
            wview = torch.full((n,), -1, device=means.device, dtype=torch.long)
            source_slot = torch.full_like(wview, -1)
            for wi, original in enumerate(views):
                _, visible = ev.project_uv(means, torch.full_like(wview, wi), ctx)
                wview[visible] = wi
                source_slot[(source_views == original) & visible] = wi
            view_id = torch.where(source_slot >= 0, source_slot, wview).clamp_min(0)
            active = wview >= 0
            fallback = torch.where((source_slot >= 0)[:, None], patch_uv, torch.full_like(patch_uv, .5))
        from splatfactory.utils.conversions import matrix_to_quaternion
        with torch.no_grad():
            camera_quat = matrix_to_quaternion(ctx['extrinsics'][0][view_id, :3, :3])
            camera_inverse = camera_quat * camera_quat.new_tensor([1., -1., -1., -1.])
        local_quat = canonical_quaternion(quaternion_product(camera_inverse, g.quats.float()))
        rot = torch.cat((local_quat[:, 1:], local_quat[:, :1]), -1)*rm.qnorm
        opacity = torch.logit(g.opacities.float().clamp(1e-6, 1-1e-6))[:, None]
        harmonics = F.pad(g.sh_coeffs.float().transpose(-1, -2), (0, 16-g.sh_coeffs.shape[-2])).flatten(1)
        with torch.no_grad():
            gt = ctx['image'][0]
            gt_features = rm._features(gt)
        outputs = []
        for _ in range(int(self.cfg.iterations)):
            # Plugin-style state-only recurrence by default; optionally unroll
            # Gaussian parameters too. Error observations/visibility stay detached.
            if self.cfg.detach_gaussian_iterations:
                means, scales, rot, opacity, harmonics = [x.detach() for x in (means, scales, rot, opacity, harmonics)]
            with torch.no_grad():
                cov = ev.world_covariance(scales, rot, view_id, ctx)
                rendered = ev.rs_render(means, cov, opacity[:, 0].sigmoid(), harmonics.view(n, 3, 16), ctx)
                feature_error = rm._features(rendered)-gt_features
                rgb_error = rendered-gt
                if rm.mult != 4:
                    rgb_error = F.pixel_unshuffle(rgb_error, rm.ld)
                uv, valid = ev.project_uv(means, view_id, ctx)
                uv = torch.where(valid[:, None], uv, fallback)
            error = rearrange(feature_error, 'v c h w -> 1 (v h w) c') + rm.update_rgb_error_proj(
                rearrange(rgb_error, 'v c h w -> 1 (v h w) c'))
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=rm.cfg.use_amp):
                for block in rm.update_error_attn:
                    error = block(error, v=len(views), h=rm.hf, w=rm.hf)
            error_map = rearrange(error.float(), '1 (v h w) c -> v c h w', v=len(views), h=rm.hf, w=rm.hf)
            error_token = self.plugin.sample_maps_diff(error_map, view_id, uv)
            inputs = torch.cat((means, scales, rot, opacity, harmonics, state, error_token), -1)
            if self.training:
                updated_state, delta = checkpoint(rm._update, means.contiguous(), inputs, state, use_reentrant=False)
            else:
                updated_state, delta = rm._update(means.contiguous(), inputs, state)
            state = torch.where(active[:, None], updated_state, state)
            delta = delta*float(self.cfg.get('delta_scale', 1.))  # inference ablation: damped updates (default 1 = as trained)
            dm, ds, dr, do, dh = torch.where(active[:, None], delta, torch.zeros_like(delta)).split((3, 3, 4, 1, 48), -1)
            means, scales = means+dm, (scales+ds).clamp_min(rm.cfg.gaussian_adapter.clamp_min_scale)
            rot, opacity, harmonics = rot+dr, opacity+do, harmonics+dh
            local_quat = canonical_quaternion(torch.cat((rot[:, -1:], rot[:, :3]), -1))
            world_quat = canonical_quaternion(quaternion_product(camera_quat, local_quat))
            refined = Gaussians.from_parameters((means/scale)[None], (scales/scale)[None],
                world_quat[None], opacity[:, 0].sigmoid()[None], harmonics.view(n, 3, 16).transpose(-1, -2)[None])
            # Preserve inactive values exactly (including rotation and small scales).
            original = cat_scenes(scene, Gaussians(refined.data_[:, :0])).data_
            outputs.append(Gaussians(torch.where(active[None, :, None], refined.data_, original)))
        return outputs, state, active.float().mean()
