"""ReMemSplat with the streaming token refiner: the streaming generator (ZipSplatStreaming) plus ReSplat's
recurrent update module (streaming_refiner.py / resplat_refiner.py) applied after every chunk. Per chunk:
  1. the generator makes the chunk's Gaussians (spatial memory from the refined map, retrieved memory tokens)
     and its generator loss is taken on its own unrefined accumulation
  2. S = new Gaussians + old ones with summed blend weight > tau in the chunk's views
  3. error views: the last <= current_views of the chunk + the history_views past views that see S most
  4. `iterations` refiner iterations on S (the rest is rendered, frozen): ResNet18 error maps, a
     multi-view error read-out (multiview_error) and frozen KNN context (knn_context)
  5. S is written back, old Gaussians with opacity < prune are deleted
Training backpropagates every refiner iteration inside the forward (Gaussians and refiner state
detached between iterations and chunks) and returns the generator's stage-1 loss plus
<new Gaussians, d refiner loss / d new Gaussians> as the total for the trainer's backward, so
the generator gets the refiner signal of the first iteration. Single process only.
"""
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf
from torch import nn

from splatfactory.gaussians import Gaussians
from splatfactory.models.networks.streaming_refiner import StreamingRefiner, canonical_quaternion, quaternion_product
from splatfactory.models.networks.zipsplat_streaming import ZipSplatStreaming
from splatfactory.utils.conversions import matrix_to_quaternion



class MultiViewError(nn.Module):
    """Multi-view error read-out: the error maps of all error views a refined Gaussian is visible in,
    averaged with its blend weight per view, plus the evidence (log summed weight, visible-view
    fraction), through a zero-initialized projection added to the single-view error token."""

    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Linear(channels+2, channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, emap, means, weights, ev, rctx):
        if not torch.is_grad_enabled():
            return self._forward_fast(emap, means, weights, rctx)
        V = emap.shape[0]
        acc = emap.new_zeros(means.shape[0], emap.shape[1])
        wsum = means.new_zeros(means.shape[0])
        nvis = means.new_zeros(means.shape[0])
        for v in range(V):
            uv, valid = ev.project_uv(means.detach(), torch.full((means.shape[0],), v, device=means.device, dtype=torch.long), rctx)
            wv = weights[v]*valid.float()
            grid = (uv*2-1).to(emap.dtype).view(1, 1, -1, 2)
            e = F.grid_sample(emap[v:v+1], grid, mode='bilinear', align_corners=False)[0, :, 0].T  # [N, C]
            acc = acc+wv[:, None]*e
            wsum = wsum+wv
            nvis = nvis+(wv > 1e-3).float()
        feat = torch.cat([acc/wsum.clamp_min(1e-6)[:, None], torch.log1p(wsum)[:, None], (nvis/V)[:, None]], -1)
        return self.proj(feat)

    def _forward_fast(self, emap, means, weights, rctx, group=16):
        """Inference: the same sums as forward, over the Gaussians with a nonzero weight in each view only (the
        others add exact zeros), with the projection (ev.project_uv) batched over `group` views."""
        V = emap.shape[0]
        means = means.detach()
        acc = emap.new_zeros(means.shape[0], emap.shape[1])
        wsum = means.new_zeros(means.shape[0])
        nvis = means.new_zeros(means.shape[0])
        for v0 in range(0, V, group):
            v1 = min(v0+group, V)
            uv, valid = project_uv_views(means, rctx, v0, v1)
            wv = weights[v0:v1]*valid.float()  # [g, N]
            wsum += wv.sum(0)
            nvis += (wv > 1e-3).float().sum(0)
            for j, v in enumerate(range(v0, v1)):
                idx = (wv[j] != 0).nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                grid = (uv[j][idx]*2-1).to(emap.dtype).view(1, 1, -1, 2)
                e = F.grid_sample(emap[v:v+1], grid, mode='bilinear', align_corners=False)[0, :, 0].T
                acc.index_add_(0, idx, wv[j][idx, None]*e)
        feat = torch.cat([acc/wsum.clamp_min(1e-6)[:, None], torch.log1p(wsum)[:, None], (nvis/V)[:, None]], -1)
        return self.proj(feat)


def project_uv_views(points, ctx, v0, v1):
    """ev.project_uv of every point in each of the views v0..v1-1 at once -> uv [g, N, 2], valid [g, N]."""
    c2w = ctx['extrinsics'][0][v0:v1]
    K = ctx['intrinsics'][0][v0:v1]
    pc = torch.einsum('gji,gnj->gni', c2w[:, :3, :3], points[None]-c2w[:, None, :3, 3])
    z = pc[..., 2:3]
    uv = torch.einsum('gij,gnj->gni', K, pc)[..., :2]/z.clamp_min(1e-6)
    valid = (z[..., 0] > 1e-6) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
    return uv, valid


def visible_counts(points, ctx, group=16):
    """[V] number of points ev.project_uv finds inside each ctx view (batched over `group` views)."""
    V = ctx['extrinsics'].shape[1]
    return torch.cat([project_uv_views(points, ctx, v0, min(v0+group, V))[1].sum(1) for v0 in range(0, V, group)])


def _autograd_ready(*xs):
    """Copies usable by autograd of tensors (or dicts of tensors) made under torch.inference_mode,
    for the render-gradient weights below; call inside torch.inference_mode(False)."""
    def one(x):
        if isinstance(x, dict):
            return {k: one(v) for k, v in x.items()}
        return x.clone() if torch.is_tensor(x) and x.is_inference() else x
    return [one(x) for x in xs]


@torch.no_grad()
def per_view_weights(ev, means, cov, opac, rctx):
    """[V, N] summed alpha-blend weight of every Gaussian in every view (render gradient w.r.t. per-view colors)."""
    from gsplat.rendering import rasterization
    with torch.inference_mode(False):
        return _per_view_weights(rasterization, ev, *_autograd_ready(means, cov, opac, rctx))


def _per_view_weights(rasterization, ev, means, cov, opac, rctx):
    K = rctx['intrinsics'][0].clone()
    K[:, 0] *= ev.RS_RES
    K[:, 1] *= ev.RS_RES
    V, N = K.shape[0], means.shape[0]
    viewmats = rctx['extrinsics'][0].inverse()
    quats = means.new_tensor([1., 0, 0, 0]).expand(N, 4)
    parts = []
    for a in range(0, V, 12):  # view batches: the unpacked rasterizer holds [views, N] buffers
        sl = slice(a, min(a+12, V))
        col = means.new_zeros(sl.stop-sl.start, N, 3, requires_grad=True)
        with torch.enable_grad():
            out, _, _ = rasterization(means=means.detach(), quats=quats, scales=torch.ones_like(means), opacities=opac.detach(),
                                      colors=col, viewmats=viewmats[sl], Ks=K[sl], width=ev.RS_RES, height=ev.RS_RES,
                                      near_plane=rctx['near'][0, 0].item(), far_plane=rctx['far'][0, 0].item(), eps2d=0.1,
                                      rasterize_mode='antialiased', packed=False, render_mode='RGB', covars=cov.detach())
            out[..., 0].sum().backward()
        parts.append(col.grad[..., 0])
    return torch.cat(parts, 0)


@torch.no_grad()
def knn_context(means_all, sel, k, cap_ratio):
    """Non-selected Gaussians among the k nearest neighbours of the selected ones (<= cap_ratio * |sel|)."""
    import pointops
    p = means_all.detach().float().contiguous()
    q = p[sel].contiguous()
    o_p = torch.tensor([p.shape[0]], device=p.device, dtype=torch.int32)
    o_q = torch.tensor([q.shape[0]], device=p.device, dtype=torch.int32)
    idx, _ = pointops.knn_query(k, p, o_p, q, o_q)
    nb = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    nb[idx.long().flatten().clamp_min(0)] = True
    nb &= ~sel
    cand = nb.nonzero(as_tuple=True)[0]
    cap = int(cap_ratio*int(sel.sum()))
    if cand.numel() > cap:
        cand = cand[torch.randperm(cand.numel(), device=p.device)[:cap]]
    out = torch.zeros_like(nb)
    out[cand] = True
    return out


@torch.no_grad()
def in_frustum(means, ctx, margin=.2):
    """Gaussians whose center projects into any view of ctx (normalized uv in [-margin, 1 + margin], in front)."""
    hit = torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
    for v in range(ctx['extrinsics'].shape[1]):
        c2w, K = ctx['extrinsics'][0][v], ctx['intrinsics'][0][v]
        pc = (means-c2w[:3, 3]) @ c2w[:3, :3]
        z = pc[:, 2]
        uv = (pc @ K.T)[:, :2]/z.clamp_min(1e-6)[:, None]
        hit |= (z > 1e-6) & (uv >= -margin).all(-1) & (uv <= 1+margin).all(-1)
    return hit


def rs_params(g, view_id, ctx, rm, scale):
    """Gaussians (normalized frame) -> the refiner's parameters (ReSplat frame, camera-relative rotation)."""
    means, scales = g.means.float()*scale, g.scales.float()*scale
    cq = matrix_to_quaternion(ctx['extrinsics'][0][view_id, :3, :3])
    lq = canonical_quaternion(quaternion_product(cq*cq.new_tensor([1., -1, -1, -1]), g.quats.float()))
    rot = torch.cat((lq[:, 1:], lq[:, :1]), -1)*rm.qnorm
    opac = torch.logit(g.opacities.float().clamp(1e-6, 1-1e-6))[:, None]
    harm = F.pad(g.sh_coeffs.float().transpose(-1, -2), (0, 16-g.sh_coeffs.shape[-2])).flatten(1)
    return means, scales, rot, opac, harm, cq


def to_gaussians(means, scales, rot, opac, harm, cq, scale):
    lq = canonical_quaternion(torch.cat((rot[:, -1:], rot[:, :3]), -1))
    wq = canonical_quaternion(quaternion_product(cq, lq))
    n = means.shape[0]
    return Gaussians.from_parameters((means/scale)[None], (scales/scale)[None], wq[None], opac[:, 0].sigmoid()[None],
                                     harm.view(n, 3, 16).transpose(-1, -2)[None])


@torch.no_grad()
def assign_views(ev, means, src, ctx, views):
    """Error view of every Gaussian: its source view when listed and visible, else the last view it is visible in."""
    n = means.shape[0]
    wview = torch.full((n,), -1, device=means.device, dtype=torch.long)
    slot = torch.full_like(wview, -1)
    views_t = torch.as_tensor(list(views), device=means.device)
    for w0 in range(0, len(views), 16):  # the per-view ev.project_uv loop, batched over 16 views (same result)
        w1 = min(w0+16, len(views))
        _, vis = project_uv_views(means, ctx, w0, w1)  # [g, n]
        wi = torch.arange(w0, w1, device=means.device)[:, None]
        last = torch.where(vis, wi, -1).amax(0)  # the last visible view of the group overrides
        wview = torch.where(last >= 0, last, wview)
        own = vis & (src[None] == views_t[w0:w1, None])
        hit = torch.where(own, wi, -1).amax(0)
        slot = torch.where(hit >= 0, hit, slot)
    return torch.where(slot >= 0, slot, wview).clamp_min(0), wview >= 0, slot >= 0


def blend_weight(ev, means, cov, opac, harm, ctx):
    """Per-Gaussian summed alpha-blend weight over the ctx views (render gradient w.r.t. the SH DC term)."""
    with torch.inference_mode(False):
        means, cov, opac, harm, ctx = _autograd_ready(means, cov, opac, harm, ctx)
        h = harm.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            out = ev.rs_render(means.detach(), cov.detach(), opac.detach()[:, 0].sigmoid(), h.view(-1, 3, 16), ctx)
            out[:, 0].sum().backward()
        return h.grad[:, 0].abs()


@torch.no_grad()
def render_rgb_depth_alpha(g, scale, ctx, res):
    """Gaussians (normalized frame, single scene) rendered at the refiner's views as the refiner
    does (gsplat antialiased, eps2d 0.1, SH degree 3): rgb [V, 3, H, W], expected depth and
    alpha [V, 1, H, W]; zeros (an empty map) for None."""
    from gsplat.rendering import rasterization
    V = ctx['extrinsics'].shape[1]
    dev = ctx['extrinsics'].device
    if g is None or g.num_gaussians == 0:
        z = torch.zeros(V, 1, res, res, device=dev)
        return z.expand(-1, 3, -1, -1), z, z
    K = ctx['intrinsics'][0].clone()
    K[:, 0] *= res
    K[:, 1] *= res
    viewmats = ctx['extrinsics'][0].inverse()
    sh = g.sh_coeffs.float()
    sh = F.pad(sh, (0, 0, 0, 16-sh.shape[-2]))
    means = g.means.float()*scale
    step = max(1, int(1.5e7//max(means.shape[0], 1)))
    rgb, depth, alpha = [], [], []
    for i in range(0, V, step):
        colors, alphas, _ = rasterization(means=means, quats=F.normalize(g.quats.float(), dim=-1), scales=g.scales.float()*scale,
            opacities=g.opacities.float(), colors=sh, sh_degree=3, viewmats=viewmats[i:i+step], Ks=K[i:i+step],
            width=res, height=res, near_plane=ctx['near'][0, 0].item(), far_plane=ctx['far'][0, 0].item(),
            eps2d=0.1, rasterize_mode='antialiased', packed=False, render_mode='RGB+ED')
        rgb.append(colors[..., :3]); depth.append(colors[..., 3:4]); alpha.append(alphas)
    hwc = lambda x: torch.cat(x, 0).permute(0, 3, 1, 2)
    return hwc(rgb).clamp(0, 1), hwc(depth), hwc(alpha)


@torch.no_grad()
def change_conditions(ev, means, weights, ctx, before, after_rgb, new_alpha, change=True, free_space=True):
    """Per refined Gaussian (ReSplat-frame means [N, 3]), blend-weight averages over the error views
    (weights [V, N] from per_view_weights) of what the chunk changed at its projection:
      change:     L1 RGB error of the map before the chunk, after it (unrefined), their difference,
                  the old map's alpha, the new Gaussians' own alpha                         (5)
      free_space: (depth - old map depth) / old map depth where the old map is opaque, clamped to
                  [-1, 1], and the fraction of views where it is in front of the old surface  (2)
    before = (rgb, depth, alpha) of the map before the chunk."""
    gt = ctx['image'][0].float()
    b_rgb, b_depth, b_alpha = before
    e_before = (b_rgb-gt).abs().mean(1, keepdim=True)
    e_after = (after_rgb-gt).abs().mean(1, keepdim=True)
    maps = []
    if change:
        maps += [e_before, e_after, e_after-e_before, b_alpha, new_alpha]
    if free_space:
        maps += [b_depth, b_alpha]
    maps = torch.cat(maps, 1)  # [V, C, H, W]
    N, V = means.shape[0], maps.shape[0]
    acc = means.new_zeros(N, 5*change+2*free_space)
    wsum = means.new_zeros(N)
    for v in range(V):
        ids = torch.full((N,), v, device=means.device, dtype=torch.long)
        uv, valid = ev.project_uv(means, ids, ctx)
        c2w = ctx['extrinsics'][0][v]
        z = (means-c2w[:3, 3]) @ c2w[:3, 2]  # depth along the camera axis
        wv = weights[v]*valid.float()
        e = F.grid_sample(maps[v:v+1], (uv*2-1).view(1, 1, -1, 2), mode='bilinear', align_corners=False)[0, :, 0].T
        feats = []
        if change:
            feats.append(e[:, :5])
        if free_space:
            d_old, a_old = e[:, -2], e[:, -1]
            opaque = (a_old > .5) & (d_old > 1e-6)
            rel = torch.where(opaque, ((z-d_old)/d_old.clamp_min(1e-6)).clamp(-1, 1), torch.zeros_like(z))  # ED: alpha-normalized
            feats.append(torch.stack([rel, (opaque & (rel < -.05)).float()], -1))
        acc = acc+wv[:, None]*torch.cat(feats, -1)
        wsum = wsum+wv
    return acc/wsum.clamp_min(1e-6)[:, None]


def pad_cat(a, b):
    if a is None:
        return b
    D = max(a.data_.shape[-1], b.data_.shape[-1])
    return Gaussians(torch.cat([F.pad(a.data_, (0, D-a.data_.shape[-1])), F.pad(b.data_, (0, D-b.data_.shape[-1]))], 1))


def sub(group, ids, n):
    return {k: v[:, ids] if getattr(v, 'shape', None) is not None and len(v.shape) >= 2 and v.shape[1] == n else v
            for k, v in group.items()}


def span_targets(data, a, b, last):
    tgt = data.get('target')
    if tgt is None:
        return None
    if last:
        return list(range(tgt['image'].shape[1]))
    ci, ti = data['context']['index'][0, :, 0], tgt['index'][0, :, 0]
    return ((ti >= ci[a]) & (ti <= ci[b-1])).nonzero(as_tuple=True)[0].tolist()


class ZipSplatRefineJoint(ZipSplatStreaming):
    runs_learned_selection = True  # _forward computes the selection features and gates as ZipSplatStreaming
    runs_first_chunk_weights = True  # and runs chunk 0 in _chunk_weights(0)
    runs_retrieved_memory = True  # and retrieves / injects the memory before every chunk
    default_conf = {'joint_refiner': {
        # Optional plugin-format start point {'refine': state_dict, 'args': {'qnorm': ...}} ...
        'checkpoint': None,
        'qnorm': 7.49,  # rotation scale of the refiner input (that of the released refiner)
        # ... then the refiner weights {'refiner': ..., 'mve': ...} (the released streaming token refiner).
        'init': None,
        'iterations': 4, 'decay': .9,
        'current_views': 24, 'history_views': 64, 'eval_history_views': 1000,
        # inference history error views: 'topk' = the eval_history_views past views that see S most (trained),
        # 'stride' = eval_history_views past views evenly spaced in time, 'recent' = the last eval_history_views
        'eval_history_mode': 'topk',
        'tau': .01, 'prune': .005, 'max_refine': 500000,
        'multiview_error': True, 'knn_context': True, 'knn_k': 8, 'knn_cap': .15,
        'loss_view_batch': 12,  # K-view refiner loss back-propagated in view batches (same gradient, less memory)
        'near': .01, 'far': 200.,
        'generator_freeze_steps': 200,  # refiner warmup: the generator is frozen for the first training forwards
        'eval_cull': True,  # inference: background outside every error view's frustum is not rendered
        # Extra conditions of the refiner, zero-initialized (start = the plain refiner):
        # new_old: [is new, log(1 + age in chunks), log(1 + times refined)] -> added to the refiner state
        # change / free_space: see change_conditions -> added to the error token every iteration
        'conditions': {'new_old': False, 'change': False, 'free_space': False},
        'checkpoint_blocks': True,  # activation checkpointing of the point-transformer blocks
    }}

    def _init(self, conf):
        cfg = conf.streaming
        if cfg.token_distillation.enabled or cfg.memory_reconstruction.enabled or cfg.token_dropout.enabled:
            raise ValueError('joint refiner: token_distillation / memory_reconstruction / token_dropout are not supported')
        if cfg.novel_region.learned_selection.straight_through:
            raise ValueError('joint refiner: straight-through learned selection is not supported')
        super()._init(conf)
        jc = conf.joint_refiner
        self.refiner = StreamingRefiner(OmegaConf.create({
            'checkpoint': jc.checkpoint, 'qnorm': jc.qnorm, 'iterations': jc.iterations,
            'near': jc.near, 'far': jc.far, 'detach_gaussian_iterations': True}))
        init = torch.load(jc.init, map_location='cpu', weights_only=False) if jc.init else None
        if init is not None:
            self.refiner.load_state_dict(init['refiner'])
        if jc.multiview_error:
            # Inside the refiner module: optional when loading a stage-1 checkpoint (refiner.*) and
            # covered by lr_scaling.refiner.
            self.refiner.mve = MultiViewError(self.refiner.network.update_rgb_error_proj[0].out_features)
            if init is not None and 'mve' in init:
                self.refiner.mve.load_state_dict(init['mve'])
        cond = jc.conditions
        if cond.new_old:
            self.refiner.cond_state = nn.Linear(3, self.refiner.network.state_proj.out_features)
            nn.init.zeros_(self.refiner.cond_state.weight); nn.init.zeros_(self.refiner.cond_state.bias)
        if cond.change or cond.free_space:
            self.refiner.cond_error = nn.Linear(5*cond.change+2*cond.free_space, self.refiner.network.update_rgb_error_proj[0].out_features)
            nn.init.zeros_(self.refiner.cond_error.weight); nn.init.zeros_(self.refiner.cond_error.bias)
        if jc.checkpoint_blocks:
            for block in self.refiner.network.update_module[1].blocks:
                self.refiner.plugin.checkpoint_block(block)
        # Training forwards seen (generator warmup), saved with the model (refiner.*: optional when
        # loading a stage-1 checkpoint).
        self.refiner.register_buffer('joint_step', torch.zeros((), dtype=torch.long))

    def _refiner_anchor(self):
        """Zero with a graph into the refiner, so the trainer's backward / step also runs while the
        generator is frozen (the refiner gradient is already accumulated in the forward)."""
        return self.refiner.network.state_bias.sum()*0

    def _forward(self, data):
        ctx = data['context']; cfg = self.conf.streaming; jc = self.conf.joint_refiner
        if ctx['image'].shape[0] != 1:
            raise ValueError('joint refiner: batch_size=1')
        if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise ValueError('joint refiner: single process only (backward inside the forward)')
        train = self.training
        if train:
            self.refiner.joint_step += 1
        frozen = train and int(self.refiner.joint_step) <= jc.generator_freeze_steps
        gen_grad = train and not frozen
        select = cfg.novel_region.learned_selection
        if select.enabled and train:
            self.streaming_select_step += 1
        V = ctx['image'].shape[1]
        H, W = ctx['image'].shape[-2:]
        P = self.patch_size
        T, gw, gh = (H//P)*(W//P), W//P, H//P
        s = float(ctx['scene_scale'].reshape(-1)[0])
        ranges = self._streaming_chunk_ranges(V, data)
        rm, ev = self.refiner.network, self.refiner.ev
        dev = ctx['image'].device
        wsum = sum(jc.decay**j for j in range(jc.iterations))
        hist_views = jc.history_views if train else jc.eval_history_views
        cull = jc.eval_cull and not train
        scene = src = puv = tok_bank = gtok = state = raw = birth = nref = None
        memory_tokens, memory_gaussians = [], []  # retrieved_memory: the generator's own (unrefined) tokens / Gaussians
        terms, sur_total, predictions, individual = [], None, [], []
        logs = {'refine': [], 'S': [], 'NB': [], 'pruned': 0}
        self.__dict__['_state_stats'] = {}
        for c, (a, b) in enumerate(ranges):
            last = c == len(ranges)-1
            cur = self._slice_context(ctx, a, b, V)
            pre_prune = self.__dict__.get('_pre_refine_prune')
            if pre_prune is not None and scene is not None and not train:
                # evaluation hook (eval_tartanair_longterm --ep-pre-refine): delete old Gaussians
                # the chunk's views show to be gone, before this chunk is generated and refined
                keep_g = pre_prune(Gaussians(scene.data_.detach()), a, b).to(dev)
                logs['pruned_error'] = logs.get('pruned_error', 0)+int((~keep_g).sum())
                scene, src, puv, gtok = Gaussians(scene.data_[:, keep_g]), src[keep_g], puv[keep_g], gtok[keep_g]
                birth, nref = birth[keep_g], nref[keep_g]
            pixels = features = None
            if scene is not None and cfg.novel_region.enabled:
                previous = Gaussians(scene.data_.detach())
                if select.enabled:
                    pixels, features = self._novel_pixel_mask(previous, cur, features=True)
                else:
                    pixels = self._novel_pixel_mask(previous, cur)
            self.__dict__['_state_chunk'] = c
            # --- generator (state carried with full BPTT), stage-1 loss on its unrefined accumulation
            extra_kw = {}
            if cfg.retrieved_memory.enabled:  # as ZipSplatStreaming._forward
                retrieved = None
                if memory_tokens:
                    retrieved = self._retrieve_memory(torch.cat(memory_tokens, 1), Gaussians(torch.cat(memory_gaussians, 1)),
                                                      cur, ctx['pose'][:, a].Rt.float())
                if cfg.retrieved_memory.mode == 'concat':
                    if retrieved is not None:
                        extra_kw['memory_context'] = retrieved
                else:
                    state = self._initial_state(ctx['image'].shape[0])
                    if retrieved is not None:
                        state = torch.cat([state.to(retrieved), retrieved], 1)
            with torch.set_grad_enabled(gen_grad):
                with self._chunk_weights(c):
                    tok, fused = self._forward_chunk_tokens({'context': cur}, state_tokens=state,
                        novelty_mask=self._patch_novelty_mask(pixels) if pixels is not None else None,
                        novelty_features=features, **extra_kw)
                    with torch.autocast('cuda', enabled=False):
                        local = self.gaussian_head.decode_gaussians(tok.float())
                state = fused['state_tokens']
                selection = fused.get('selection'); keep = None; ungated = None
                if selection is not None:
                    if select.opacity_gate:
                        if not select.outside_gated and gen_grad and select.outside_weight > 0:
                            with torch.autocast('cuda', enabled=False):
                                ungated = self._transform_gaussians(local, ctx['pose'][:, a].Rt)
                        local, keep = self._gate_gaussians(local, selection['gate'])
                with torch.autocast('cuda', enabled=False):
                    new_g = self._transform_gaussians(local, ctx['pose'][:, a].Rt)
                if cfg.retrieved_memory.enabled and tok.shape[1]:
                    stored = fused['layer_scene_tokens']['initial'] if cfg.retrieved_memory.source == 'cluster' else tok
                    memory_tokens.append(stored.detach()); memory_gaussians.append(new_g.data_.detach())
                prev_raw = raw
                raw = new_g if raw is None else Gaussians(torch.cat([raw.data_, new_g.data_], 1))
                if gen_grad:
                    with torch.autocast('cuda', enabled=False):
                        value = cfg.current_weight*self._image_loss(raw, cur)
                        if a and cfg.history_weight > 0:
                            ids = torch.linspace(0, a-1, min(a, cfg.history_views), device=dev).round().long().tolist()
                            value = value+cfg.history_weight*self._image_loss(raw, sub(ctx, ids, V))
                        if pixels is not None and new_g.num_gaussians:
                            value = value+cfg.novel_region.masked_loss_weight*self._image_loss(new_g, cur, pixels)
                        if 'target' in data and cfg.target_weight > 0:
                            m = self._targets_in_chunk_span(data, a, b)
                            ids = m[0].nonzero().flatten().tolist() if m is not None else []
                            if ids:
                                tg = sub(data['target'], ids, data['target']['image'].shape[1])
                                value = value+cfg.target_weight*self._image_loss(raw, tg)
                                if prev_raw is not None and new_g.num_gaussians and cfg.novel_region.enabled:
                                    tn = self._novel_pixel_mask(Gaussians(prev_raw.data_.detach()), tg)
                                    value = value+cfg.novel_region.masked_loss_weight*self._image_loss(new_g, tg, tn)
                        extra, _ = self._auxiliary(local, fused)
                        if selection is not None:
                            more, _ = self._selection_loss(selection, features, new_g, cur, pixels, keep, ungated)
                            extra = extra+more
                    terms.append(value+extra)
            with torch.autocast('cuda', enabled=False):  # the refiner runs in fp32 (its error attention: own bf16)
                # --- bookkeeping: source view / patch uv / generating token of every new Gaussian
                n_new = new_g.num_gaussians
                gper = max(1, n_new//max(1, tok.shape[1]))
                near = fused['nearest_idx'][0]
                nsrc = (a+near//T).repeat_interleave(gper)
                p = near % T
                nuv = torch.stack((((p % gw).float()+.5)/gw, ((p//gw).float()+.5)/gh), -1).repeat_interleave(gper, 0)
                ntok = (torch.arange(tok.shape[1], device=dev)+(0 if tok_bank is None else tok_bank.shape[0])).repeat_interleave(gper)
                tok_bank = tok[0].detach().float() if tok_bank is None else torch.cat([tok_bank, tok[0].detach().float()])
                old = None if scene is None else Gaussians(scene.data_.detach())
                # The refiner sees a leaf copy; its gradient is injected into the generator graph at the end.
                new = Gaussians(new_g.data_.detach().requires_grad_(gen_grad))
                full = pad_cat(old, new)
                src = nsrc if src is None else torch.cat([src, nsrc])
                puv = nuv if puv is None else torch.cat([puv, nuv])
                gtok = ntok if gtok is None else torch.cat([gtok, ntok])
                nbirth = torch.full((n_new,), c, device=dev, dtype=torch.long)
                birth = nbirth if birth is None else torch.cat([birth, nbirth])
                nref = torch.zeros_like(nbirth) if nref is None else torch.cat([nref, torch.zeros_like(nbirth)])
                N = full.num_gaussians
                is_new = torch.zeros(N, dtype=torch.bool, device=dev)
                is_new[N-n_new:] = True
                tsel = span_targets(data, a, b, last) if train else None
                tgt = sub(data['target'], tsel, data['target']['image'].shape[1]) if tsel else None
                # --- refined set S and error views
                with torch.no_grad():
                    cctx = ev.resplat_context({'context': cur}, s, jc.near, jc.far)
                    vid, _, _ = assign_views(ev, full[0].means.float()*s, src-a, cctx, list(range(b-a)))
                    m_, s_, r_, o_, h_, _ = rs_params(Gaussians(full.data_.detach())[0], vid, cctx, rm, s)
                    if cull:
                        cm = in_frustum(m_, cctx)
                        w = m_.new_zeros(m_.shape[0])
                        w[cm] = blend_weight(ev, m_[cm], ev.world_covariance(s_[cm], r_[cm], vid[cm], cctx), o_[cm], h_[cm], cctx)
                    else:
                        w = blend_weight(ev, m_, ev.world_covariance(s_, r_, vid, cctx), o_, h_, cctx)
                    S = is_new | (w > jc.tau)
                    if jc.max_refine and int(S.sum()) > jc.max_refine:  # memory guard: all new, a subset of the old
                        old_vis = (S & ~is_new).nonzero(as_tuple=True)[0]
                        room = max(0, jc.max_refine-int(is_new.sum()))
                        S[old_vis[torch.randperm(old_vis.numel(), device=dev)[room:]]] = False
                    hist = []
                    # evaluation hook (eval_tartanair_longterm --refine-phase-history): history only
                    # from the current phase (views >= the last phase boundary <= a)
                    h0 = max([f for f in self.__dict__.get('_history_floors', []) if f <= a] or [0]) if not train else 0
                    mode = 'topk' if train else jc.eval_history_mode
                    if a > h0 and hist_views > 0 and mode == 'stride':
                        n_h = min(hist_views, a-h0)
                        hist = sorted(set(torch.linspace(h0, a-1, n_h).round().long().tolist()))
                    elif a > h0 and hist_views > 0 and mode == 'recent':
                        hist = list(range(max(h0, a-hist_views), a))
                    elif a > h0 and hist_views > 0:
                        hctx = ev.resplat_context({'context': sub(ctx, list(range(h0, a)), V)}, s, jc.near, jc.far)
                        cnt = visible_counts(m_[S], hctx)  # = [ev.project_uv(m_[S], hv, hctx) visible count for every hv]
                        hist = sorted((h0+cnt.topk(min(hist_views, a-h0)).indices).tolist())
                    views = hist+list(range(a, b))[-jc.current_views:]
                logs['S'].append(int(S.sum()))
                group = sub(ctx, views, V)
                rctx = ev.resplat_context({'context': group}, s, jc.near, jc.far)
                g = full[0]
                upd_mask = None
                if jc.knn_context:
                    NB = knn_context(g.means.float()*s, S, jc.knn_k, jc.knn_cap)
                    logs['NB'].append(int(NB.sum()))
                    U = S | NB
                    upd_mask = S[U]  # within U only S is updated
                    S = U
                gs, gb = Gaussians(g.data_[S]), Gaussians(g.data_[~S].detach())
                with torch.no_grad():
                    vid, active, has_src = assign_views(ev, gs.means.float()*s, src[S], rctx, views)
                    fallback = torch.where(has_src[:, None], puv[S], torch.full_like(puv[S], .5))
                    bvid, _, _ = assign_views(ev, gb.means.float()*s, src[~S], rctx, views)
                    bm, bs, br, bo, bh, _ = rs_params(gb, bvid, rctx, rm, s)
                    bcov = ev.world_covariance(bs, br, bvid, rctx)
                    if cull:
                        bv = in_frustum(bm, rctx)
                        bm, bcov, bo, bh = bm[bv], bcov[bv], bo[bv], bh[bv]
                    gt = rctx['image'][0]
                    gt_feat = rm._features(gt)
                with torch.set_grad_enabled(train):
                    means, scales, rot, opac, harm, cq = rs_params(gs, vid, rctx, rm, s)
                    rstate = self.refiner.initial_state(tok_bank[gtok[S]], 1)  # refiner state reset every chunk
                    if hasattr(self.refiner, 'cond_state'):
                        age = (c-birth[S]).float()
                        rstate = rstate+self.refiner.cond_state(torch.stack(
                            [is_new[S].float(), torch.log1p(age), torch.log1p(nref[S].float())], -1))
                    if upd_mask is not None:
                        frz = (~upd_mask)[:, None].float()
                        means, scales, rot, opac, harm = (t*(1-frz)+t.detach()*frz for t in (means, scales, rot, opac, harm))
                pvw = None
                mve = getattr(self.refiner, 'mve', None)
                cond_error = getattr(self.refiner, 'cond_error', None)
                if mve is not None or cond_error is not None:
                    pvw = per_view_weights(ev, means, ev.world_covariance(scales, rot, vid, rctx), opac[:, 0].sigmoid(), rctx)
                if cond_error is not None:
                    before = render_rgb_depth_alpha(None if old is None else old[0], s, rctx, ev.RS_RES)
                    after_rgb = render_rgb_depth_alpha(full[0], s, rctx, ev.RS_RES)[0]
                    new_alpha = render_rgb_depth_alpha(Gaussians(new.data_.detach())[0], s, rctx, ev.RS_RES)[2]
                    change = change_conditions(ev, means.detach(), pvw, rctx, before, after_rgb, new_alpha,
                                               jc.conditions.change, jc.conditions.free_space)
                    if jc.conditions.free_space:
                        logs.setdefault('front', []).append(float(change[:, -1].mean()))  # refined set in front of the old surface
                refined, chunk_refine = None, 0.
                for it in range(jc.iterations):
                    with torch.set_grad_enabled(train):
                        with torch.no_grad():
                            cov = ev.world_covariance(scales, rot, vid, rctx)
                            render = ev.rs_render(torch.cat([means, bm]), torch.cat([cov, bcov]), torch.cat([opac, bo])[:, 0].sigmoid(),
                                                  torch.cat([harm, bh]).view(-1, 3, 16), rctx)
                            corr = rm._features(render)-gt_feat
                            rgb_err = render-gt
                            if rm.mult != 4:
                                rgb_err = F.pixel_unshuffle(rgb_err, rm.ld)
                            uv, valid = ev.project_uv(means.detach(), vid, rctx)
                            uv = torch.where(valid[:, None], uv, fallback)
                        err = rearrange(corr, 'v c h w -> 1 (v h w) c')+rm.update_rgb_error_proj(rearrange(rgb_err, 'v c h w -> 1 (v h w) c'))
                        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=rm.cfg.use_amp):
                            for blk in rm.update_error_attn:
                                err = blk(err, v=len(views), h=rm.hf, w=rm.hf)
                        emap = rearrange(err.float(), '1 (v h w) c -> v c h w', v=len(views), h=rm.hf, w=rm.hf)
                        etok = self.refiner.plugin.sample_maps_diff(emap, vid, uv)
                        if mve is not None:
                            etok = etok+mve(emap, means, pvw, ev, rctx)
                        if cond_error is not None:
                            etok = etok+cond_error(change)
                        x = torch.cat((means, scales, rot, opac, harm, rstate, etok), -1)
                        if train:
                            new_state, delta = torch.utils.checkpoint.checkpoint(rm._update, means.contiguous(), x, rstate, use_reentrant=False)
                        else:
                            new_state, delta = rm._update(means.contiguous(), x, rstate)
                        rstate = torch.where(active[:, None], new_state, rstate)
                        act = active if upd_mask is None else (active & upd_mask)
                        dm, ds, dr, do, dh = torch.where(act[:, None], delta, torch.zeros_like(delta)).split((3, 3, 4, 1, 48), -1)
                        clamp = rm.cfg.gaussian_adapter.clamp_min_scale
                        if upd_mask is None:
                            means, scales = means+dm, (scales+ds).clamp_min(clamp)
                        else:  # the frozen KNN context keeps its exact values
                            means, scales = means+dm, torch.where(act[:, None], (scales+ds).clamp_min(clamp), scales)
                        rot, opac, harm = rot+dr, opac+do, harm+dh
                        refined = pad_cat(Gaussians(gb.data_[None]), to_gaussians(means, scales, rot, opac, harm, cq, s))
                        if train:
                            chunk_refine += self._refiner_backward(refined, group, tgt, jc.decay**(jc.iterations-1-it)/wsum)
                    means, scales, rot, opac, harm, rstate = (t.detach() for t in (means, scales, rot, opac, harm, rstate))
                if train:
                    logs['refine'].append(chunk_refine)
                if gen_grad and new.data_.grad is not None:
                    sur = (new_g.data_*new.data_.grad.detach()).sum()
                    sur_total = sur if sur_total is None else sur_total+sur
            # write back: background first, then refined S (keep src / puv / gtok aligned)
            order = torch.cat([(~S).nonzero(as_tuple=True)[0], S.nonzero(as_tuple=True)[0]])
            scene = Gaussians(refined.data_.detach())
            updated = S if upd_mask is None else S.clone().index_fill_(0, S.nonzero(as_tuple=True)[0][~upd_mask], False)
            nref = nref+updated.long()
            src, puv, gtok, is_new, birth, nref = src[order], puv[order], gtok[order], is_new[order], birth[order], nref[order]
            if jc.prune > 0:
                keep_g = is_new | (scene[0].opacities.float() >= jc.prune)
                logs['pruned'] += int((~keep_g).sum())
                scene, src, puv, gtok = Gaussians(scene.data_[:, keep_g]), src[keep_g], puv[keep_g], gtok[keep_g]
                birth, nref = birth[keep_g], nref[keep_g]
            post_prune = self.__dict__.get('_post_refine_prune')
            if post_prune is not None and not train and c > 0:
                # evaluation hook (eval_tartanair_longterm --interference-pruning --ip-in-model): delete the
                # chunk's new Gaussians that hurt earlier views, from the model's map (later chunks see it)
                keep_g = post_prune(Gaussians(scene.data_.detach()), a, b, birth == c).to(dev)
                logs['pruned_interference'] = logs.get('pruned_interference', 0)+int((~keep_g).sum())
                scene, src, puv, gtok = Gaussians(scene.data_[:, keep_g]), src[keep_g], puv[keep_g], gtok[keep_g]
                birth, nref = birth[keep_g], nref[keep_g]
            if self.light_chunk_predictions and not train:
                # Inference: every chunk's map is a refined copy, so the per-chunk maps go to the CPU
                # (memory no longer grows with #chunks); the final map stays on the GPU below.
                predictions.append({'gaussians': Gaussians(scene.data_.cpu())})
                individual.append(Gaussians(new_g.data_.detach().cpu()))
            else:
                predictions.append({'gaussians': scene})
                individual.append(Gaussians(new_g.data_.detach()))
        total = None
        if gen_grad and terms:
            with torch.autocast('cuda', enabled=False):
                final = (cfg.final_target_weight*self._image_loss(raw, data['target'])
                         if 'target' in data and cfg.final_target_weight > 0 else 0.)
            gen_total = torch.stack(terms).mean()+final
            total = gen_total+(sur_total if sur_total is not None else 0.)
            logs['generator'] = gen_total.detach()
        if train:
            total = self._refiner_anchor() if total is None else total+self._refiner_anchor()
        with torch.no_grad():
            result = self.gaussian_head._render_results(scene, data) | {'gaussians': scene}
            if 'target' in data:
                with torch.autocast('cuda', enabled=False):
                    psnr = lambda g: -10*torch.log10(F.mse_loss(self._render_rgb_targets(g, data), data['target']['image'].float()).clamp_min(1e-10))
                    logs['refine_gain'] = psnr(scene)-psnr(Gaussians(raw.data_.detach()))
        stats = self.__dict__.pop('_state_stats')
        result.update(joint_total=total, joint_logs=logs, joint_generator_frozen=frozen,
                      streaming_state_stats={k: torch.stack(v).mean() for k, v in stats.items()},
                      streaming_chunk_ranges=ranges, streaming_chunk_predictions=predictions,
                      streaming_individual_gaussians=individual, streaming_novelty_masks=[])
        return result

    def _render_rgb_targets(self, scene, data):
        tgt = data['target']
        return scene.render_view(tgt['camera'], tgt['pose'], rendering_mode='RGB')['rendering'].float().clamp(0, 1)

    def _refiner_backward(self, refined, group, tgt, weight):
        """weight * image loss of the refined scene on the error views (+ span targets), back-propagated
        now through the refiner (in view batches into a leaf copy when loss_view_batch is set).
        Returns the loss value."""
        jc = self.conf.joint_refiner
        nv = group['image'].shape[1]
        vb = jc.loss_view_batch
        with torch.autocast('cuda', enabled=False):
            if vb and nv > vb:
                leaf = refined.data_.detach().requires_grad_()
                parts = [(sub(group, list(range(i, min(i+vb, nv))), nv), (min(i+vb, nv)-i)/nv) for i in range(0, nv, vb)]
                if tgt is not None:
                    parts.append((tgt, 1.))
                value, ok = 0., True
                for part, share in parts:
                    loss = weight*share*self._image_loss(Gaussians(leaf), part)
                    ok = ok and bool(torch.isfinite(loss))
                    if ok:
                        loss.backward()
                    value += float(loss.detach())
                if ok and leaf.grad is not None:
                    (refined.data_*leaf.grad).sum().backward()
                return value
            loss = self._image_loss(refined, group)
            if tgt is not None:
                loss = loss+self._image_loss(refined, tgt)
            loss = weight*loss
            if torch.isfinite(loss):
                loss.backward()
            return float(loss.detach())

    def loss(self, pred, data):
        with torch.no_grad():
            losses, metrics = self.gaussian_head.loss(pred, data)
        logs = pred.get('joint_logs', {})
        if self.training and pred.get('joint_total') is not None:
            losses = {'total': pred['joint_total'].reshape(1)}
            dev = losses['total'].device
            scalar = lambda v: torch.as_tensor(float(v), device=dev).reshape(1)
            if 'generator' in logs:
                losses['joint/generator'] = scalar(logs['generator'])
            if logs.get('refine'):
                losses['joint/refine'] = scalar(sum(logs['refine'])/len(logs['refine']))
            losses['joint/generator_frozen'] = scalar(pred['joint_generator_frozen'])
            for k, v in pred.get('streaming_state_stats', {}).items():
                losses[f'streaming/{k}'] = v.reshape(1)
        dev = next(iter(losses.values())).device
        if 'refine_gain' in logs:
            metrics = {**metrics, 'joint/refine_gain': logs['refine_gain'].reshape(1).to(dev)}
        for key in ('S', 'NB', 'front'):
            if logs.get(key):
                metrics = {**metrics, f'joint/{key}': torch.tensor([sum(logs[key])/len(logs[key])], device=dev, dtype=torch.float)}
        if not self.training and self.conf.streaming.chunk_metrics:
            metrics = {**metrics, **self._chunk_metrics(pred, data)}
        return losses, metrics


__main_model__ = ZipSplatRefineJoint
