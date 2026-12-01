"""Streaming extension of the NEW ZipSplat; native model/checkpoint keys stay intact.

GT camera priors, batch size one, local auxiliary losses and causal map supervision.
The frozen-refiner stage reuses the same generator rather than the legacy architecture.
"""
import collections
import contextlib
import copy
import math
import random
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn
from torch.utils.checkpoint import checkpoint

from splatfactory.gaussians import Gaussians
from splatfactory.geometry import Pose
from splatfactory.models.networks.zipsplat import ZipSplat as NativeZipSplat
from splatfactory.models.decoders.gaussian_head import GaussianHead
from splatfactory.models.modules.transformer_block import CrossAttentionBlock
from splatfactory.geometry.utils.clustering import cluster_mean
from splatfactory.utils.conversions import matrix_to_quaternion
from splatfactory.utils.streaming_chunks import chunk_ranges


class StreamingHead(GaussianHead):
    """Legacy refiner API without changing native decoder parameters or activation."""
    global_opacity_head = None

    def decode_gaussians(self, tokens):
        return Gaussians.from_parameters(*self.decode(tokens))


def masked_mean(error, mask):
    mask = mask.to(error).expand_as(error)
    return (error * mask).sum() / mask.sum().clamp_min(1)


class ZipSplatStreaming(NativeZipSplat):
    head_class = StreamingHead
    default_conf = {
        'align_streaming_chunks_with_pose': True,
        'streaming': {
            'enabled': True, 'chunk_size': 6, 'bptt_chunks': 0,  # 0 = full BPTT
            'chunk_size_range': None, 'chunk_size_multiple': 2,
            'normalize_chunk_scale': False,
            'chunk_metrics': True,  # validation: per-chunk quality of every accumulated map
            'chunk_plots': True,  # plots: chunk i only vs accumulated 1..i, per chunk
            # layer_scale: LayerScale init of the state read/write blocks (None = fuse_layer_scale).
            # read_from: 'tokens' (scene tokens query the state) | 'features' (layer-l patch
            # features query it; the per-token mean of the update is added to the tokens).
            # write_from: 'features' (state reads the patch features) | 'tokens' (scene tokens).
            # read_layer_scale: LayerScale init of the read blocks only (None = layer_scale).
            # read_gate_floor: added to the read gate tanh(g), decaying linearly to 0 over
            # read_gate_floor_steps training forwards (0 = constant; counted in the
            # streaming_read_gate_step buffer, saved with the model). It keeps the read path open
            # while the read blocks learn (a zero gate passes them no gradient); g learns
            # throughout, so it decides the gate once the floor is gone.
            # read_gate_min: training loss read_gate_min_weight * mean_l relu(read_gate_min -
            # gate_l) on the read gates (tanh(g) + current floor), so they do not close (0 = off).
            # read_gate_lower: hard minimum of the read gates, straight-through (the forward uses
            # max(gate, lower), g gets the gradient of the unclamped gate, so it can still open
            # further) (0 = off).
            'learnable_state': {'enabled': True, 'num_tokens': 64, 'layer_scale': None,
                                'read_from': 'tokens', 'write_from': 'features',
                                'read_layer_scale': None, 'read_gate_floor': 0.,
                                'read_gate_floor_steps': 0, 'read_gate_min': 0.,
                                'read_gate_min_weight': 1., 'read_gate_lower': 0.},
            'gaussian_readout': {'enabled': False},
            'memory_guided': {'enabled': False},
            # Retrieved memory instead of a written state (needs learnable_state for the read
            # blocks; the state write is skipped). Before chunk i >= 1, the previous chunks' scene
            # tokens whose Gaussians (opacity-weighted center) project into chunk i's views are
            # retrieved (at most max_tokens, the most covered views first). Each becomes one
            # memory token: MLP([its G Gaussians moved to chunk i's frame (mean, log scale, quat,
            # opacity, SH DC), the scene token]), inputs detached. The read blocks attend to
            # [learned state tokens, memory tokens]; chunk 0 reads the learned tokens only.
            # With learned_selection the retained clusters are remembered (gated opacities),
            # minus the ones a straight-through forward closes.
            # mode: 'read' (the above) | 'concat': the memory tokens instead join the scene tokens
            # in every decoder self-attention (not the cross-attention to the patch features, not
            # decoded); learnable_state may then be disabled, the state is left as configured.
            # source: what is stored per previous scene token: 'final' (the decoder output token,
            # memory = MLP([Gaussians, token])) | 'cluster' (the decoder input / cluster token, the
            # scene tokens' starting space; memory = token + MLP([Gaussians, token]) with a
            # zero-initialized last layer). cross_attend (concat mode): the memory tokens also go
            # through every decoder cross-attention to the current chunk's patch features, as the
            # scene tokens, before the joint self-attention.
            'retrieved_memory': {'enabled': False, 'max_tokens': 2048, 'hidden_dim': 1024, 'mode': 'read',
                                 'source': 'final', 'cross_attend': False,
                                 # selection: 'visible' (the tokens seen by the most chunk views) | 'random' (ablation:
                                 # as many tokens, drawn uniformly from every previous token, visible or not)
                                 'selection': 'visible'},
            # Inference only: after every chunk, the previous chunks' Gaussians with opacity <
            # prune_opacity are deleted (the chunk's new ones are kept), as the joint refiner's
            # prune (0 = off). Not with light_chunk_predictions (they assume a growing map).
            'prune_opacity': 0.,
            # Native-teacher token distillation (training only). A frozen native ZipSplat in
            # bf16 (not a submodule: never saved, never optimized) sees chunk i's views followed
            # by up to max_previous_views earlier views, chunk i's first view as reference, i.e.
            # in the student's chunk-local frame, causal. The student's final scene tokens of
            # chunk i regress onto the teacher tokens of their member patches (relative MSE):
            # the cross-view part is only reachable through the state. num_chunks random
            # chunks i >= 1 per step (0 = all). The teacher runs before the chunk loop, so its
            # activations are freed before the student graph builds up.
            # layers: where the tokens are matched, summed: 'final' (the scene tokens fed to the
            # Gaussian head) and/or decoder layer indices l, the student's tokens right after layer
            # l's state step vs the teacher's after layer l's self-attention. Summed, so adding
            # layers keeps the final term at full weight.
            'token_distillation': {'enabled': False,
                'teacher_weights': 'pretrained_weight/zipsplat-da3g-252.tar',
                'weight': 1., 'num_chunks': 2, 'max_previous_views': 24, 'layers': ['final']},
            # State -> Gaussians reconstruction (training only). After chunk i, ray queries of
            # `views` sampled views of chunks 0..i (`current_views` of them from chunk i) read the
            # state through `layers` cross-attention blocks. Each query (a cell x cell patch
            # block, Pluecker ray in chunk i's frame with `ray_frequencies` Fourier bands)
            # decodes `gaussians` pixel-aligned Gaussians in chunk i's frame: depth along the ray
            # (>= min_depth, also the render near plane, so that no Gaussian sits on a camera),
            # scale floored at `scale_floor` x the
            # footprint of a cell / sqrt(gaussians) (the share of one Gaussian), so that few,
            # large Gaussians cover the view. They are moved to the world like the
            # chunk Gaussians and rendered at `render_scale` of the input resolution: L1 to the
            # downsampled images + depth_weight * relative L1 to the DA3 depth. The last chunk is
            # skipped (no chunk reads its state).
            # decoder: 'rays' (the above) | 'state_head': the state tokens are decoded like scene
            # tokens by a copy of the Gaussian head MLP (initialized from the loaded head), in
            # chunk i's frame, and rendered and supervised the same way (cell, gaussians, layers,
            # scale_floor and ray_frequencies are unused). Each state token is first rescaled to
            # the mean norm of chunk i's scene tokens (the state is ~3x larger, which the copied
            # head turns into saturated colors and huge Gaussians).
            # 'read': `queries` learned query tokens read the state through the decoder's own
            # state read blocks (layers 2 -> 0, at full strength: no read gate), are rescaled to
            # the scene-token norm and decoded by the main Gaussian head with its parameters
            # detached, so the loss trains the state AND the read blocks (state_head trains the
            # write side only), and the read output has to live in the scene-token space.
            # read_head (decoder 'read'): 'frozen' (the main head, detached) | 'copy' (a trainable
            # copy of the Gaussian head MLP, initialized from the loaded head, as state_head).
            # render_low_pass: screen-space low-pass (gsplat eps2d, px^2 at the render resolution,
            # added to every 2D covariance), divided by 3 every low_pass_decay_steps training
            # forwards down to 0.3 (as C3G's decrease_lpf_step): few Gaussians cover the view
            # early without growing their 3D scale. 0.3 / 0 = gsplat's default, no schedule.
            # low_pass_smooth: the same curve continuously, render_low_pass * 3^(-step / decay).
            # state_max_scale (state_head): soft cap max * tanh(scale / max) on the decoded scales
            # (None = off); without it the few state Gaussians grow to the head's clamp (15) to
            # cover the views, which blurs everything and can crash the rasterizer.
            'memory_reconstruction': {'enabled': False, 'decoder': 'rays', 'weight': .1, 'views': 4,
                'current_views': 1, 'cell': 2, 'gaussians': 8, 'layers': 2,
                'render_scale': .25, 'depth_weight': .1, 'scale_floor': .5,
                'ray_frequencies': 6, 'min_depth': .05,
                'render_low_pass': .3, 'low_pass_decay_steps': 0, 'low_pass_smooth': False,
                'state_max_scale': None, 'queries': 64, 'read_head': 'frozen'},
            # Input patch dropout (training, chunks >= 1, needs novel_region): `ratio` of chunk i's
            # 14 px patches are filled with the ImageNet mean color in the images fed to the
            # backbone, preferring the patches the previous map already covers (prefer_seen), so
            # the current chunk cannot see them at all (the backbone mixes all patches, a
            # decoder-side mask would leak). Losses and distillation targets keep the full images:
            # the masked content has to come through the state. Off at inference.
            # only_seen: drop `ratio` of the patches the previous map already covers and never a
            # novel one (the masked content is in the retrieved memory / map, not only in neighbours).
            'token_dropout': {'enabled': False, 'ratio': .4, 'prefer_seen': True, 'only_seen': False},
            # mask_source: what marks a covered pixel novel besides alpha < alpha_threshold:
            # 'depth' (rendered vs DA3 depth beyond depth_abs + depth_rel * depth) | 'error' (the
            # map's mean abs RGB error > error_threshold; the learned selection then gets no depth
            # features either) | 'error_patch' (the same on the patch-mean RGB error: whole patches,
            # not the scattered pixels at edges / texture) | ablations 'alpha' (alpha < alpha_threshold
            # only) | 'error_only' (the RGB error alone, also on uncovered pixels).
            # outside_weight (no learned selection): outside_weight * mean alpha of the chunk's new
            # Gaussians rendered alone in its views, over the patches that are not novel (the hard
            # mask gives them no token, but the neighbours' Gaussians spread over them).
            'novel_region': {'enabled': True, 'alpha_threshold': .5, 'mask_source': 'depth', 'error_threshold': .1,
                'outside_weight': 0.,
                'depth_abs_threshold': .05, 'depth_rel_threshold': .05,
                'patch_threshold': .1, 'masked_loss_weight': 1.,
                # Learned token selection for chunks 2..N: a per-patch score from the geometry
                # token + error-map features replaces the hard novelty threshold. It weights the
                # cluster means, and its cluster value multiplies the opacity of the new Gaussians, in training and
                # inference alike, so the photometric losses reach the score. Clusters below
                # prune_threshold are dropped in both. straight_through instead binarizes the
                # forward at `threshold` (closed gates then get no photometric gradient).
                # The prior logit prior_scale * (novel fraction - patch_threshold) with a
                # zero-initialized MLP starts close to the hard mask.
                # The cut ramps linearly from prune_threshold to prune_threshold_final over the
                # training forwards prune_ramp=[start, end] (counted in the streaming_select_step
                # buffer, saved with the checkpoint); inference uses the cut reached, or
                # eval_prune_threshold when set.
                'learned_selection': {'enabled': False, 'hidden_dim': 128, 'detach_tokens': True,
                    'prior_scale': 50., 'prune_threshold': .05,
                    # condition: 'mask' (the selector sees the binary novel fraction, 1 - alpha,
                    # depth error, depth validity, RGB error; prior from the novel fraction) |
                    # 'continuous' (it sees only the map's 1 - alpha and mean abs RGB error per patch;
                    # prior prior_scale * (need - patch_threshold), need = max(1 - alpha,
                    # (error - guide_error_low) / (guide_error_high - guide_error_low)) in [0, 1]) |
                    # ablations 'alpha' (only 1 - alpha; need = 1 - alpha) | 'error' (only the RGB error;
                    # need = the normalized error above).
                    'condition': 'mask',
                    'prune_threshold_final': None, 'prune_ramp': [0, 0], 'eval_prune_threshold': None,
                    'straight_through': False, 'threshold': .5,
                    # K = ratio * sum(score) clusters instead of one token per patch: complexity x
                    # score seeding, score-weighted k-means updates (min_tokens floor).
                    # ratio_range [min, max]: training samples the ratio uniformly per chunk (as the
                    # native query_sample_ratio); inference uses `ratio`.
                    'adaptive_queries': {'enabled': False, 'ratio': .8, 'min_tokens': 16,
                                         'weighted_update': True, 'ratio_range': None},
                    'guide_weight': .1,     # BCE of the score to the hard error mask
                    # guide target: 'novel' (novel fraction / patch_threshold, the above) | 'error':
                    # the previous map's mean abs RGB error in the patch, (err - low) / (high - low)
                    # clamped to [0, 1] (also opens badly covered patches) | 'novel_or_error' (max) |
                    # 'alpha': the previous map's rendered 1 - alpha averaged over the patch (open where
                    # it does not cover) | 'alpha_or_error' (max of the two)
                    'guide_target': 'novel', 'guide_error_low': .03, 'guide_error_high': .1,
                    'outside_weight': .1,   # alpha of new Gaussians outside the error mask
                    # outside_gated: the outside alpha from the gated opacities (its gradient also
                    # closes gates) | false: from the ungated Gaussians (only their spread is penalized)
                    'outside_gated': True,
                    # opacity_gate: the cluster gate multiplies the new Gaussians' opacities (training
                    # and inference) | false: the gate only drops clusters below the cut; the score then
                    # learns through the score-weighted cluster means and the guide loss only.
                    'opacity_gate': True,
                    'sparsity_weight': .01}},  # mean score
            'current_weight': 1., 'history_weight': 1., 'target_weight': 1.,
            'final_target_weight': 1., 'history_views': 4,
            # Separate weights for the first chunk (no prior map/state) and the later chunks.
            # Both copies start from the same checkpoint; backbone=true also splits DA3.
            'first_chunk_weights': {'enabled': False, 'backbone': False},
        },
    }
    # Generator modules duplicated by first_chunk_weights (attribute paths on the model).
    first_chunk_modules = ('local_norm', 'local_gate', 'color_embed_mlp', 'geo_merge',
                           'cross_attention', 'self_attention', 'color_ca',
                           'streaming_state_write', 'streaming_state_read', 'streaming_read_gate',
                           'gaussian_head.gaussian_head')
    # Inference-only memory savers (set by the long-sequence eval; outputs unchanged):
    # chunk maps/new Gaussians returned as views of the final map instead of per-chunk copies,
    # and the novelty render split into batches of this many views (None = all at once).
    light_chunk_predictions = False
    novelty_render_views = None
    # Per reconstruction Gaussian: depth, pixel offset (2), scale (3), quat (4), opacity, color (3).
    recon_params = 14
    # Patch error features of learned_selection: hard mask, 1 - alpha, relative depth error,
    # depth validity, RGB error.
    novelty_feature_dim = 5

    def _init(self, conf):
        super()._init(conf)
        cfg = conf.streaming
        if cfg.chunk_size < 1 or cfg.bptt_chunks < 0:
            raise ValueError('chunk_size >= 1, bptt_chunks >= 0 required')
        if cfg.normalize_chunk_scale:
            raise ValueError('Use common scene scale; per-chunk rescaling is not implemented')
        D = self.embed_dim
        self.streaming_state_tokens = nn.Parameter(torch.randn(1, cfg.learnable_state.num_tokens, D)*.02)
        st = cfg.learnable_state
        if st.read_from not in ('tokens', 'features') or st.write_from not in ('tokens', 'features'):
            raise ValueError('learnable_state.read_from / write_from: tokens | features')
        scale = conf.fuse_layer_scale if st.layer_scale is None else st.layer_scale
        read_scale = scale if st.read_layer_scale is None else st.read_layer_scale
        def block(init_values=scale):
            return CrossAttentionBlock(D, conf.num_heads, mlp_ratio=2., qk_norm=True,
                                       init_values=init_values)
        self.streaming_state_write = nn.ModuleList([block() for _ in range(self.num_layers)])
        self.streaming_state_read = nn.ModuleList([block(read_scale) for _ in range(self.num_layers)])
        # Exactly preserve native scene tokens initially; state can still collect observations.
        self.streaming_read_gate = nn.Parameter(torch.zeros(self.num_layers))
        if st.read_gate_floor:
            if type(self)._forward is not ZipSplatStreaming._forward:
                raise ValueError('read_gate_floor is implemented for the stage-1 streaming forward only')
            self.register_buffer('streaming_read_gate_step', torch.zeros((), dtype=torch.long))
        if cfg.novel_region.learned_selection.enabled:
            # Subclasses with their own chunk loop opt in by running the selection as _forward does.
            if type(self)._forward is not ZipSplatStreaming._forward and not getattr(self, 'runs_learned_selection', False):
                raise ValueError('learned_selection is implemented for the stage-1 streaming forward only')
            hidden = cfg.novel_region.learned_selection.hidden_dim
            F_ = {'mask': self.novelty_feature_dim, 'continuous': 2, 'alpha': 1, 'error': 1}[cfg.novel_region.learned_selection.condition]
            self.streaming_selector = nn.Sequential(nn.LayerNorm(D+F_),
                nn.Linear(D+F_, hidden), nn.GELU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.streaming_selector[-1].weight)
            nn.init.zeros_(self.streaming_selector[-1].bias)
            self.register_buffer('streaming_select_step', torch.zeros((), dtype=torch.long))
        if cfg.token_distillation.enabled and type(self)._forward is not ZipSplatStreaming._forward:
            raise ValueError('token_distillation is implemented for the stage-1 streaming forward only')
        rec = cfg.memory_reconstruction
        if rec.enabled:
            if type(self)._forward is not ZipSplatStreaming._forward:
                raise ValueError('memory_reconstruction is implemented for the stage-1 streaming forward only')
            # Training forwards seen by the reconstruction (low-pass schedule), saved with the model.
            self.register_buffer('streaming_recon_step', torch.zeros((), dtype=torch.long))
            if rec.decoder == 'state_head':
                # Weights copied from the loaded Gaussian head in flexible_load.
                self.streaming_recon_state_head = copy.deepcopy(self.gaussian_head.gaussian_head)
            elif rec.decoder == 'read':
                if not st.read_from == 'tokens':
                    raise ValueError("memory_reconstruction.decoder 'read' needs learnable_state.read_from: tokens")
                self.streaming_recon_queries = nn.Parameter(torch.randn(1, rec.queries, D)*.02)
                if rec.read_head == 'copy':
                    # Weights copied from the loaded Gaussian head in flexible_load.
                    self.streaming_recon_state_head = copy.deepcopy(self.gaussian_head.gaussian_head)
                elif rec.read_head != 'frozen':
                    raise ValueError('memory_reconstruction.read_head: frozen | copy')
            elif rec.decoder == 'rays':
                self.streaming_recon_ray = nn.Sequential(nn.Linear(6*(1+2*rec.ray_frequencies), D), nn.GELU(), nn.Linear(D, D))
                self.streaming_recon_ca = nn.ModuleList([CrossAttentionBlock(D, conf.num_heads, mlp_ratio=2.,
                    qk_norm=True, init_values=1.) for _ in range(rec.layers)])
                self.streaming_recon_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, rec.gaussians*self.recon_params))
                nn.init.normal_(self.streaming_recon_head[-1].weight, std=.02)
                nn.init.zeros_(self.streaming_recon_head[-1].bias)
            else:
                raise ValueError('memory_reconstruction.decoder: rays | state_head | read')
        if cfg.retrieved_memory.enabled:
            if type(self)._forward is not ZipSplatStreaming._forward and not getattr(self, 'runs_retrieved_memory', False):
                raise ValueError('retrieved_memory is implemented for the stage-1 streaming forward only')
            if cfg.retrieved_memory.mode not in ('read', 'concat'):
                raise ValueError('retrieved_memory.mode: read | concat')
            if cfg.retrieved_memory.mode == 'read' and (not st.enabled or st.read_from != 'tokens'):
                raise ValueError("retrieved_memory mode 'read' needs learnable_state (read_from: tokens)")
            G, hidden = conf.gaussians_per_token, cfg.retrieved_memory.hidden_dim
            self.streaming_memory_encoder = nn.Sequential(nn.Linear(G*self.memory_gaussian_dim+D, hidden), nn.GELU(),
                                                          nn.Linear(hidden, D))
            self.streaming_memory_norm = nn.LayerNorm(G*self.memory_gaussian_dim)
            if cfg.retrieved_memory.source not in ('final', 'cluster'):
                raise ValueError('retrieved_memory.source: final | cluster')
            if cfg.retrieved_memory.cross_attend and cfg.retrieved_memory.mode != 'concat':
                raise ValueError("retrieved_memory.cross_attend needs mode 'concat'")
            if cfg.retrieved_memory.source == 'cluster':  # start exactly at the stored cluster token
                nn.init.zeros_(self.streaming_memory_encoder[-1].weight)
                nn.init.zeros_(self.streaming_memory_encoder[-1].bias)
        if cfg.first_chunk_weights.enabled:
            # Subclasses with their own chunk loop opt in by running chunk 0 in _chunk_weights(0).
            if type(self)._forward is not ZipSplatStreaming._forward and not getattr(self, 'runs_first_chunk_weights', False):
                raise ValueError('first_chunk_weights is implemented for the stage-1 streaming forward only')
            # streaming_ prefix: optional at load time (initialized from the shared copy) and
            # covered by lr_scaling.streaming_; a split backbone matches lr_scaling.backbone first.
            self.streaming_first_chunk = nn.ModuleDict()
            self.streaming_first_chunk_params = nn.ParameterDict()
            for path in self._first_chunk_paths():
                original = self._get_path(path)
                key = path.replace('.', '__')
                if isinstance(original, nn.Parameter):
                    self.streaming_first_chunk_params[key] = nn.Parameter(original.detach().clone())
                else:
                    self.streaming_first_chunk[key] = copy.deepcopy(original)

    def _first_chunk_paths(self):
        paths = self.first_chunk_modules
        return paths+('backbone',) if self.conf.streaming.first_chunk_weights.backbone else paths

    def _get_path(self, path):
        owner, _, name = path.rpartition('.')
        return getattr(self._get_path(owner) if owner else self, name)

    def _first_chunk_copy(self, path):
        key = path.replace('.', '__')
        return self.streaming_first_chunk_params[key] if key in self.streaming_first_chunk_params else self.streaming_first_chunk[key]

    @contextlib.contextmanager
    def _chunk_weights(self, chunk_idx):
        """Run chunk 0 with the first-chunk copies; later chunks use the shared weights.

        Swaps the attributes for the duration of the block. Activation checkpoints receive the
        module objects themselves, so recomputation in backward uses the right copy."""
        if chunk_idx or not self.conf.streaming.first_chunk_weights.enabled:
            yield
            return
        swapped = []
        try:
            for path in self._first_chunk_paths():
                owner, _, name = path.rpartition('.')
                target = self._get_path(owner) if owner else self
                swapped.append((target, name, getattr(target, name)))
                setattr(target, name, self._first_chunk_copy(path))
            yield
        finally:
            for target, name, original in reversed(swapped):
                setattr(target, name, original)

    def flexible_load(self, state_dict):
        state_dict = {k.removeprefix('module.'): v for k,v in state_dict.items()}
        expected = self.state_dict()
        required = {k for k in expected if not k.startswith(('streaming_', 'refiner.'))}
        missing = required - state_dict.keys()
        if missing:
            raise ValueError(f'Not a compatible NEW ZipSplat checkpoint; missing {sorted(missing)[:12]}')
        # Stage 2 must load a trained state, never silently freeze random state parameters.
        if hasattr(self, 'refiner'):
            absent = {k for k in expected if k.startswith('streaming_')} - state_dict.keys()
            if absent:
                raise ValueError('Refiner stage requires the stage-1 streaming/state checkpoint')
        unexpected = state_dict.keys() - expected.keys()
        if unexpected:
            raise ValueError(f'Unexpected checkpoint keys: {sorted(unexpected)[:12]}')
        self.load_state_dict(state_dict, strict=False)
        if self.conf.streaming.first_chunk_weights.enabled and not any(
                k.startswith('streaming_first_chunk') for k in state_dict):
            # Checkpoint without first-chunk weights: both copies start from the loaded ones.
            with torch.no_grad():
                for path in self._first_chunk_paths():
                    source, target = self._get_path(path), self._first_chunk_copy(path)
                    if isinstance(source, nn.Parameter):
                        target.copy_(source)
                    else:
                        target.load_state_dict(source.state_dict())
        if hasattr(self, 'streaming_recon_state_head') and not any(
                k.startswith('streaming_recon_state_head') for k in state_dict):
            # The state decodes like scene tokens: start from the loaded Gaussian head.
            self.streaming_recon_state_head.load_state_dict(self.gaussian_head.gaussian_head.state_dict())

    def _use_priors(self):
        return True

    def _initial_state(self,batch_size):
        return self.streaming_state_tokens.expand(batch_size,-1,-1)

    memory_gaussian_dim = 14  # mean 3, log scale 3, quat 4, opacity 1, SH DC 3

    def _retrieve_memory(self,tokens,gaussians,current,pose):
        """Memory tokens [B, M, D] for the chunk `current` (reference pose [B, 4, 4], c2w) from
        the previous scene tokens [B, N, D] and their world Gaussians [B, N * G] (see
        streaming.retrieved_memory), or None when nothing projects into the chunk."""
        cfg=self.conf.streaming.retrieved_memory
        G=self.conf.gaussians_per_token
        B,N,_=tokens.shape
        with torch.no_grad(), torch.autocast('cuda',enabled=False):
            means=gaussians.means.float().reshape(B,N,G,3)
            w=gaussians.opacities.float().reshape(B,N,G,1)
            center=(means*w).sum(2)/w.sum(2).clamp_min(1e-6)  # [B, N, 3]
            c2w=current['pose'].Rt.float()  # [B, V, 4, 4]
            R,t=c2w[...,:3,:3],c2w[...,:3,3]
            cam=torch.einsum('bvji,bvnj->bvni',R,center[:,None]-t[:,:,None])  # world -> camera
            z=cam[...,2]
            uv=cam[...,:2]/z.clamp_min(1e-6)[...,None]*current['camera'].f.float()[:,:,None]+current['camera'].c.float()[:,:,None]
            H,W=current['image'].shape[-2:]
            inside=(z>.05)&(uv[...,0]>=0)&(uv[...,0]<W)&(uv[...,1]>=0)&(uv[...,1]<H)
            score=inside.float().sum(1)  # [B, N] views that see the token
            M=min(cfg.max_tokens,int((score>0).sum(1).min()))
            if M==0:
                return None
            if cfg.get('selection','visible')=='random':  # ablation: the same count, uniformly from all previous tokens
                idx=torch.rand_like(score).topk(M,dim=1).indices
            else:
                idx=(score+torch.rand_like(score)*.5).topk(M,dim=1).indices  # ties broken at random
        # Optional inference diagnostic; observe the exact selection without resampling it.
        observer=self.__dict__.get('_retrieval_observer')
        if observer is not None:
            observer(idx.detach(), tokens)
        pick=lambda x:x.gather(1,idx[...,None].expand(-1,-1,x.shape[-1]))
        g=Gaussians(pick(gaussians.data_.reshape(B,N,-1)).reshape(B,M*G,-1).detach())
        with torch.autocast('cuda',enabled=False):
            g=self._transform_gaussians(g,torch.linalg.inv(pose))  # world -> chunk frame
            params=torch.cat([g.means,g.scales.clamp_min(1e-8).log(),g.quats,g.opacities[...,None],
                              g.sh_coeffs[...,0,:]],-1).reshape(B,M,-1)
            stored=pick(tokens.detach()).float()
            x=torch.cat([self.streaming_memory_norm(params),stored],-1)
            if cfg.source=='cluster':
                return stored+self.streaming_memory_encoder(x)
            return self.streaming_memory_encoder(x)

    def _state_step(self,l,tokens,keys,values,state):
        """Decoder layer l: read the previous-chunk memory into the scene tokens, write the
        current patch features (keys = geometry tokens, values = layer-l payload) into it."""
        st=self.conf.streaming.learnable_state
        if st.enabled:
            use_ckpt=self.training and self.conf.use_checkpoint
            gate=self.streaming_read_gate[l].tanh()+self._read_gate_floor()
            if st.read_gate_lower:
                gate=gate+(st.read_gate_lower-gate).clamp_min(0).detach()
            if st.read_from=='features':
                # Patch features query the state; each token takes the mean update of its
                # member patches (the patch itself with one token per patch).
                read,_=self._ca_step(self.streaming_state_read[l],values,state,state,use_ckpt=use_ckpt)
                tokens=tokens+gate*self._state_token_pool(read-values).to(tokens.dtype)
            else:
                # Read previous-chunk state; write current features separately at every layer.
                read,_=self._ca_step(self.streaming_state_read[l],tokens,state,state,use_ckpt=use_ckpt)
                tokens=tokens+gate*(read-tokens)
            if self.conf.streaming.retrieved_memory.enabled and self.conf.streaming.retrieved_memory.mode=='read':
                pass  # the memory is retrieved from the map before every chunk, not written
            elif st.write_from=='tokens':
                state,_=self._ca_step(self.streaming_state_write[l],state,tokens,tokens,use_ckpt=use_ckpt)
            else:
                state,_=self._ca_step(self.streaming_state_write[l],state,keys,values,use_ckpt=use_ckpt)
        return tokens,state

    def _read_gate_floor(self):
        """Current floor added to the state read gates (see learnable_state.read_gate_floor)."""
        st=self.conf.streaming.learnable_state
        if not st.read_gate_floor:
            return 0.
        if st.read_gate_floor_steps<=0:
            return float(st.read_gate_floor)
        return float(st.read_gate_floor)*max(0.,1.-int(self.streaming_read_gate_step)/st.read_gate_floor_steps)

    def _set_state_token_pool(self,assign,retained):
        """Patch -> retained-token mean pooling [B, V*T, D] -> [B, R, D] for read_from=features."""
        K=int(assign.max())+1
        counts=assign.new_zeros(1,K,dtype=torch.float).scatter_add_(1,assign,torch.ones_like(assign,dtype=torch.float))
        def pool(x):
            sums=x.new_zeros(x.shape[0],K,x.shape[-1]).scatter_add_(1,assign[...,None].expand(x.shape[0],-1,x.shape[-1]),x)
            return (sums/counts.clamp_min(1)[...,None].to(x))[:,retained]
        self._state_token_pool=pool

    def _distill_teacher(self, device):
        """The frozen bf16 native teacher, built on first use (kept out of the module tree)."""
        teacher = self.__dict__.get('_teacher')
        if teacher is None:
            raise NotImplementedError('streaming.token_distillation (an ablation) is not part of this release')
            full = OmegaConf.to_container(self.conf, resolve=True)
            native = {k: full[k] for k in NativeZipSplat.default_conf if k in full}
            conf = {**native, 'weights': self.conf.streaming.token_distillation.teacher_weights,
                    'backbone': {**native['backbone'], 'weights': None, 'use_checkpoint': False},
                    'use_checkpoint': False, 'return_attention': False,
                    'query_sample_ratio': [1., 1.], 'query_scale_with_views': 0.,
                    'token_ba': None, 'use_priors': True}
            teacher = ZipSplatEval(conf).eval().requires_grad_(False)
            teacher = teacher.to(device=device, dtype=torch.bfloat16)
            self.__dict__['_teacher'] = teacher
        return teacher

    @torch.no_grad()
    def _distill_targets(self, ctx, ranges):
        """{chunk i: teacher tokens of chunk i's patches [B, V_i * T, D]} for the sampled chunks."""
        cfg = self.conf.streaming.token_distillation
        chunks = list(range(1, len(ranges)))
        if cfg.num_chunks and len(chunks) > cfg.num_chunks:
            chunks = sorted(random.sample(chunks, cfg.num_chunks))
        teacher = self._distill_teacher(ctx['image'].device)
        n = ctx['image'].shape[1]
        targets = {}
        for i in chunks:
            s, e = ranges[i]
            prev = torch.arange(s, device=ctx['image'].device)
            if cfg.max_previous_views is not None and s > cfg.max_previous_views:
                prev = torch.linspace(0, s-1, cfg.max_previous_views, device=prev.device).round().long()
            ids = torch.cat([torch.arange(s, e, device=prev.device), prev])
            views = self._local_context({k: v[:, ids] if hasattr(v, 'shape') and len(v.shape) >= 2 and v.shape[1] == n else v
                                         for k, v in ctx.items()})
            with torch.autocast('cuda', dtype=torch.bfloat16):
                features, _ = teacher._backbone_features({'context': views})
                tokens = self._teacher_layer_tokens(teacher, features, views['image'])
            # Query ratio 1: one teacher token per patch, chunk i's views first.
            T = features[0].shape[2]
            targets[i] = {k: tokens[k][:, :(e-s)*T] for k in self._distill_layers()}
        return targets

    def _distill_layers(self):
        layers = list(self.conf.streaming.token_distillation.layers)
        if any(k != 'final' and not (isinstance(k, int) and 0 <= k < self.num_layers) for k in layers) or not layers:
            raise ValueError(f'token_distillation.layers: final and/or 0..{self.num_layers-1}, got {layers}')
        return layers

    @staticmethod
    def _teacher_layer_tokens(teacher, features, images):
        """The native fusion (ZipSplat._fuse) returning the scene tokens after every decoder
        layer's self-attention ({l: [B, K, D]}) and after the color CA ('final')."""
        layer_tokens, geo_tokens, color_tokens = teacher._prepare(features, images)
        tokens, _, _ = teacher._scene_tokens(geo_tokens, images)
        geo_flat = geo_tokens.flatten(1, 2)
        out = {}
        for l in reversed(range(teacher.num_layers)):
            tokens, _ = teacher._ca_step(teacher.cross_attention[l], tokens, geo_flat, layer_tokens[l].flatten(1, 2))
            tokens = teacher.self_attention[l](tokens)
            out[l] = tokens
        out['final'], _ = teacher._ca_step(teacher.color_ca, tokens, geo_flat, color_tokens.flatten(1, 2))
        return out

    def _distill_loss(self, tokens, targets):
        """Sum over the distilled layers of the relative MSE of the student's retained tokens
        ({layer: [B, R, D]}) to the pooled teacher tokens."""
        losses = []
        for k, target in targets.items():
            target = self._state_token_pool(target.float())
            losses.append((tokens[k].float()-target).square().mean()/target.square().mean().clamp_min(1e-6))
        return torch.stack(losses).sum()

    def _decode_state_gaussians(self, state, tokens):
        """State tokens [B, S, D] -> Gaussians [B, S * G] in chunk i's frame, through the Gaussian
        head's decoding with the state head MLP swapped in (same activations as scene tokens),
        after rescaling each state token to the mean norm of the scene tokens [B, K, D]."""
        state = state.float()
        norm = state.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        target = tokens.float().norm(dim=-1).mean() if tokens.shape[1] else norm.mean()
        state = state*(target/norm).detach()
        head = self.gaussian_head
        mlp = head.gaussian_head
        try:
            head.gaussian_head = self.streaming_recon_state_head
            g = head.decode_gaussians(state)
        finally:
            head.gaussian_head = mlp
        cap = self.conf.streaming.memory_reconstruction.state_max_scale
        if cap:
            g = Gaussians.from_parameters(g.means, cap*torch.tanh(g.scales/cap), g.quats, g.opacities, g.sh_coeffs)
        return g

    def _decode_read_gaussians(self, state, tokens):
        """Learned queries read the state through the state read blocks (no gate) -> Gaussians
        [B, Q * G] in chunk i's frame by the main Gaussian head with detached parameters
        (read_head 'frozen') or by the trainable head copy (read_head 'copy')."""
        state = state.float()  # _recon_loss runs without autocast
        q = self.streaming_recon_queries.expand(state.shape[0], -1, -1).float()
        use_ckpt = self.training and self.conf.use_checkpoint
        for l in reversed(range(self.num_layers)):
            q, _ = self._ca_step(self.streaming_state_read[l], q, state, state, use_ckpt=use_ckpt)
        q = q.float()
        norm = q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        target = tokens.float().norm(dim=-1).mean() if tokens.shape[1] else norm.mean()
        q = q*(target/norm).detach()
        head = self.gaussian_head
        mlp = head.gaussian_head
        if self.conf.streaming.memory_reconstruction.read_head == 'copy':
            decoder = self.streaming_recon_state_head
        else:
            frozen = {k: v.detach() for k, v in mlp.named_parameters()}
            class Frozen(nn.Module):
                def forward(self, x):
                    return torch.func.functional_call(mlp, frozen, (x,))
            decoder = Frozen()
        try:
            head.gaussian_head = decoder
            g = head.decode_gaussians(q)
        finally:
            head.gaussian_head = mlp
        cap = self.conf.streaming.memory_reconstruction.state_max_scale
        if cap:
            g = Gaussians.from_parameters(g.means, cap*torch.tanh(g.scales/cap), g.quats, g.opacities, g.sh_coeffs)
        return g

    def _recon_loss(self, ctx, s, e, state, tokens):
        """Render the Gaussians decoded from chunk i's state at sampled views of chunks 0..i."""
        rec = self.conf.streaming.memory_reconstruction
        dev = state.device
        if s:
            cur = torch.randperm(e-s, device=dev)[:min(rec.current_views, e-s)]+s
            past = torch.randperm(s, device=dev)[:max(rec.views-len(cur), 0)]
        else:
            cur, past = torch.randperm(e, device=dev)[:rec.views], torch.arange(0, device=dev)
        ids = torch.cat([cur, past])
        B, R = state.shape[0], len(ids)
        H, W = ctx['image'].shape[-2:]
        c = rec.cell*self.patch_size
        with torch.autocast('cuda', enabled=False):
            cam = ctx['camera'][:, ids]
            poses = Pose(ctx['pose'].data_.float())
            if rec.decoder in ('state_head', 'read'):
                decode = self._decode_state_gaussians if rec.decoder == 'state_head' else self._decode_read_gaussians
                local = decode(state, tokens)
                return self._recon_render_loss(ctx, s, ids, len(cur), local, cam, poses)
            rel = Pose(poses[:, s].inv().data_[:, None]) @ poses[:, ids]  # views in chunk i's frame
            v, u = torch.meshgrid(torch.arange(H//c, device=dev), torch.arange(W//c, device=dev), indexing='ij')
            uv = (torch.stack([u, v], -1).reshape(-1, 2).float()+.5)*c  # cell centers [Q, 2]
            f, pp = cam.f.float()[:, :, None], cam.c.float()[:, :, None]  # [B, R, 1, 2]
            ray = torch.cat([(uv-pp)/f, torch.ones_like(uv[..., :1]).expand(B, R, -1, 1)], -1)
            d = F.normalize(torch.einsum('brij,brqj->brqi', rel.R, ray), dim=-1)
            o = rel.t[:, :, None].expand_as(d)
            pluecker = torch.cat([d, torch.cross(o, d, dim=-1)], -1)  # [B, R, Q, 6]
            bands = (2.**torch.arange(rec.ray_frequencies, device=dev))*math.pi
            x = pluecker[..., None]*bands  # [B, R, Q, 6, F]
            rays = torch.cat([pluecker, x.sin().flatten(-2), x.cos().flatten(-2)], -1)
        Q = uv.shape[0]
        query = self.streaming_recon_ray(rays.flatten(1, 2))
        for blk in self.streaming_recon_ca:
            query, _ = self._ca_step(blk, query, state, state, use_ckpt=self.conf.use_checkpoint)
        with torch.autocast('cuda', enabled=False):
            p = self.streaming_recon_head(query.float()).reshape(B, R, Q, rec.gaussians, self.recon_params)
            depth = rec.min_depth+F.softplus(p[..., 0]+.54)  # ~1 (the normalized scene scale) at init
            pix = uv[:, None]+p[..., 1:3].tanh()*c/2  # [B, R, Q, G, 2]
            f, pp = f[..., None, :], pp[..., None, :]
            xyz = torch.cat([(pix-pp)/f, torch.ones_like(pix[..., :1])], -1)*depth[..., None]
            means = torch.einsum('brij,brqgj->brqgi', rel.R, xyz)+rel.t[:, :, None, None]
            floor = depth*rec.scale_floor*c/math.sqrt(rec.gaussians)/f.mean(-1)
            scales = floor[..., None]*(1+F.softplus(p[..., 3:6]))
            quats = F.normalize(p[..., 6:10]+p.new_tensor([1., 0., 0., 0.]), dim=-1)
            local = Gaussians.from_parameters(means.flatten(1, 3), scales.flatten(1, 3), quats.flatten(1, 3),
                p[..., 10].sigmoid().flatten(1, 3), p[..., 11:14].flatten(1, 3)[..., None, :])
            return self._recon_render_loss(ctx, s, ids, len(cur), local, cam, poses)

    def _recon_low_pass(self):
        """Current screen-space low-pass of the reconstruction render (px^2)."""
        rec = self.conf.streaming.memory_reconstruction
        if rec.low_pass_decay_steps <= 0:
            return float(rec.render_low_pass)
        step = int(self.streaming_recon_step)
        decays = step / rec.low_pass_decay_steps if rec.low_pass_smooth else step // rec.low_pass_decay_steps
        return max(.3, float(rec.render_low_pass) / 3**decays)

    def _recon_render_loss(self, ctx, s, ids, num_current, local, cam, poses):
        """Move chunk i's reconstruction Gaussians to the world, render them at the views `ids`
        (the first num_current from chunk i) at render_scale, L1 RGB + relative depth L1."""
        rec = self.conf.streaming.memory_reconstruction
        dev = ctx['image'].device
        B, R = ctx['image'].shape[0], len(ids)
        with torch.autocast('cuda', enabled=False):
            scene = self._transform_gaussians(local, poses[:, s].Rt)
            small = cam.scale(torch.full((2,), float(rec.render_scale), device=dev))
            out = scene.render_view(small, poses[:, ids], rendering_mode='RGB+ED', near_plane=rec.min_depth,
                                    eps2d=self._recon_low_pass())['rendering']
            h, w = out.shape[-2:]
            def pool(x):
                return F.interpolate(x.flatten(0, 1).float(), size=(h, w), mode='area').reshape(B, R, -1, h, w)
            gt = pool(ctx['image'][:, ids])
            err = (out[:, :, :3]-gt).abs().mean((2, 3, 4))  # [B, R]
            loss = err.mean()
            diag = {'recon_l1': loss.detach(), 'recon_low_pass': loss.new_tensor(self._recon_low_pass())}
            if 'depth' in ctx and rec.depth_weight > 0:
                mask = pool(ctx['depth_mask'][:, ids, None].float())
                target = pool(torch.where(ctx['depth_mask'][:, ids], ctx['depth'][:, ids], 0.)[:, :, None])/mask.clamp_min(1e-6)
                valid = mask > .5
                rel_err = ((out[:, :, 3:]-target).abs()/target.clamp_min(1e-6))
                depth_loss = masked_mean(rel_err, valid)
                loss = loss+rec.depth_weight*depth_loss
                diag['recon_depth'] = depth_loss.detach()
            mse = (out[:, :, :3]-gt).square().mean((2, 3, 4)).detach()
            psnr = -10*torch.log10(mse.clamp_min(1e-10))
            diag['recon_psnr_current'] = psnr[:, :num_current].mean()
            if R > num_current:
                diag['recon_psnr_past'] = psnr[:, num_current:].mean()
        return loss, diag

    def _record_state_ratios(self,l,before,after,previous,state):
        """Feature norm ratios of state step l (set up by _forward, else skipped), per-token L2:
        read_ratio = |tokens change| / |tokens| (gate * read update; first_chunk_read_ratio on
        chunk 0, which reads the learned initial state), write_ratio = |state change| / |state|
        (tensor states only)."""
        stats=self.__dict__.get('_state_stats')
        if stats is None:
            return
        with torch.no_grad():
            def ratio(new,old):
                return (new.float()-old.float()).norm(dim=-1).mean()/old.float().norm(dim=-1).mean().clamp_min(1e-8)
            name='read_ratio' if self.__dict__.get('_state_chunk',1) else 'first_chunk_read_ratio'
            stats.setdefault(f'{name}_{l}',[]).append(ratio(after,before))
            if torch.is_tensor(state) and torch.is_tensor(previous) and state.shape==previous.shape:
                stats.setdefault(f'write_ratio_{l}',[]).append(ratio(state,previous))

    @staticmethod
    def _detach_state(state):
        """Cut the chunk-to-chunk memory at a BPTT boundary (subclasses carry richer states)."""
        return state.detach()

    @staticmethod
    def _slice_context(context, start, end, num_views):
        return {k: v[:,start:end] if hasattr(v,'shape') and len(v.shape)>=2 and v.shape[1]==num_views else v
                for k,v in context.items()}

    def _streaming_chunk_ranges(self, n, data=None):
        if data is not None and 'streaming_input_chunk_ranges' in data:
            values = data['streaming_input_chunk_ranges']
            ranges = [tuple(map(int, pair)) for pair in values.reshape(-1, 2).tolist()]
            if (not ranges or ranges[0][0] != 0 or ranges[-1][1] != n
                    or any(s >= e for s, e in ranges)
                    or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:]))):
                raise ValueError('Invalid dataset streaming chunk partition')
            return ranges
        cfg = self.conf.streaming
        return chunk_ranges(n, int(cfg.chunk_size),
                            cfg.chunk_size_range if self.training else None,
                            int(cfg.chunk_size_multiple))

    def _chunk_scales(self, data, ranges):
        return [data['context']['image'].new_ones(1) for _ in ranges]

    @staticmethod
    def _local_context(context):
        local = dict(context)
        # fp32 outside autocast: bf16 matmuls would round the chunk-local poses.
        with torch.autocast(device_type=context['pose'].device.type, enabled=False):
            poses = Pose(context['pose'].data_.float())
            local['pose'] = Pose(poses[:,0].inv().data_[:,None]) @ poses
        return local

    @staticmethod
    def _rotate_sh(sh, R):
        if sh.shape[-2] == 1:
            return sh
        if sh.shape[-2] > 4:
            from splatfactory.models.networks.streaming_refiner import rotate_sh_gsplat
            return rotate_sh_gsplat(sh,R)
        v=torch.stack([-sh[...,3,:],-sh[...,1,:],sh[...,2,:]],-2)
        v=torch.einsum('bij,bnjc->bnic',R,v)
        return torch.cat([sh[...,:1,:],torch.stack([-v[...,1,:],v[...,2,:],-v[...,0,:]],-2)],-2)

    def _transform_gaussians(self,g,pose,scale=None):
        R,t=pose[...,:3,:3].float(),pose[...,:3,3].float()
        scale=torch.ones_like(t[...,0]) if scale is None else scale
        a=matrix_to_quaternion(R)[:,None]
        b=g.quats.float()
        w=a[...,:1]*b[...,:1]-(a[...,1:]*b[...,1:]).sum(-1,keepdim=True)
        xyz=a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+torch.cross(a[...,1:].expand_as(b[...,1:]),b[...,1:],dim=-1)
        return Gaussians.from_parameters(
            torch.einsum('bij,bnj->bni',R,g.means.float()*scale[:,None,None])+t[:,None],
            g.scales.float()*scale[:,None,None],F.normalize(torch.cat([w,xyz],-1),dim=-1),
            g.opacities,self._rotate_sh(g.sh_coeffs.float(),R))

    @torch.no_grad()
    def _novel_pixel_mask(self,scene,context,features=False):
        """Pixel novelty mask [B, V, H, W]; with features, also the patch error features
        [B, V, T, novelty_feature_dim] of learned_selection."""
        V=context['camera'].shape[1]; step=self.novelty_render_views or V
        if step>=V:
            return self._novel_pixel_mask_views(scene,context,features)
        parts=[self._novel_pixel_mask_views(scene,self._slice_context(context,a,min(a+step,V),V),features)
               for a in range(0,V,step)]
        if features:
            return torch.cat([p[0] for p in parts],1),torch.cat([p[1] for p in parts],1)
        return torch.cat(parts,1)

    def _novel_pixel_mask_views(self,scene,context,features=False):
        out=scene.render_view(context['camera'],context['pose'],rendering_mode='RGB+ED')
        depth,alpha=out['rendering'][:,:,3],out['alphas'][:,:,0]
        c=self.conf.streaming.novel_region
        missing=alpha<c.alpha_threshold
        relative=valid=torch.zeros_like(depth)
        rgb=(out['rendering'][:,:,:3]-context['image'].float()).abs().mean(2)
        if c.mask_source=='error':
            missing |= rgb>c.error_threshold
        elif c.mask_source=='alpha':  # ablation: uncovered pixels only
            pass
        elif c.mask_source=='error_only':  # ablation: the RGB error alone (uncovered pixels count only through it)
            missing=rgb>c.error_threshold
        elif c.mask_source=='error_patch':
            B_,V_=rgb.shape[:2]
            patch=F.avg_pool2d(rgb.reshape(B_*V_,1,*rgb.shape[-2:]),self.patch_size,self.patch_size)>c.error_threshold
            missing |= F.interpolate(patch.float(),size=rgb.shape[-2:],mode='nearest').reshape(rgb.shape).bool()
        elif 'depth' in context:
            gt=context['depth']
            valid=torch.isfinite(gt)&(gt>0)&context.get('depth_mask',torch.ones_like(gt,dtype=torch.bool)).bool()
            missing |= valid & ((depth-gt).abs()>c.depth_abs_threshold+c.depth_rel_threshold*gt.abs())
            relative=torch.where(valid,(depth-gt).abs()/gt.abs().clamp_min(1e-6),0.).clamp(max=1.)
            valid=valid.float()
        if not features:
            return missing.float()
        pixels=torch.stack([missing.float(),1-alpha,relative,valid,rgb.clamp(max=1.)],2)
        B,V,F_,H,W=pixels.shape
        patches=F.avg_pool2d(pixels.reshape(B*V,F_,H,W),self.patch_size,self.patch_size)
        return missing.float(),patches.reshape(B,V,F_,-1).transpose(2,3)

    def _selection_scores(self,geo,features):
        """Per-patch selection score [B, V*T] in (0, 1) from the geometry tokens [B, V, T, D]
        and the patch error features [B, V, T, F]."""
        c=self.conf.streaming.novel_region
        sel=c.learned_selection
        x=geo.detach() if sel.detach_tokens else geo
        error=((features[...,4].float()-sel.guide_error_low)/(sel.guide_error_high-sel.guide_error_low)).clamp(0,1)
        if sel.condition=='continuous':  # 1 - alpha and RGB error, no binary mask / depth
            feats=features[...,[1,4]]
            need=torch.maximum(features[...,1].float(),error)
        elif sel.condition=='alpha':  # ablation: the opacity map alone (1 - alpha)
            feats=features[...,[1]]
            need=features[...,1].float()
        elif sel.condition=='error':  # ablation: the error map alone (mean abs RGB error)
            feats=features[...,[4]]
            need=error
        else:
            feats=features
            need=features[...,0].float()
        logit=self.streaming_selector(torch.cat([x,feats.to(x.dtype)],-1))[...,0].float()
        prior=sel.prior_scale*(need-c.patch_threshold)
        return (logit+prior).flatten(1).sigmoid()

    def _prune_threshold(self):
        """Current learned-selection cut (see learned_selection.prune_ramp)."""
        sel=self.conf.streaming.novel_region.learned_selection
        if not self.training and sel.eval_prune_threshold is not None:
            return float(sel.eval_prune_threshold)
        if sel.prune_threshold_final is None:
            return float(sel.prune_threshold)
        start,end=sel.prune_ramp
        f=min(max((int(self.streaming_select_step)-start)/max(end-start,1),0.),1.)
        return float(sel.prune_threshold+(sel.prune_threshold_final-sel.prune_threshold)*f)

    def _adaptive_clusters(self,geo,images,score):
        """learned_selection.adaptive_queries: k-means of the geometry tokens [B, V, T, D] into
        K = ratio * sum(score) clusters (the soft error-region size), seeded by complexity x
        score, centroids updated as score-weighted means. Returns nearest_idx, assignments."""
        from splatfactory.geometry.utils.clustering import hard_kmeans_chunked, photo_complexity_weights
        aq=self.conf.streaming.novel_region.learned_selection.adaptive_queries
        B,V,T,_=geo.shape; VT=V*T
        ratio=aq.ratio
        if aq.ratio_range is not None and self.training:
            ratio=random.uniform(*aq.ratio_range)
        K=int(min(VT,max(aq.min_tokens,round(ratio*float(score.sum())))))
        if K>=VT:
            idx=torch.arange(VT,device=geo.device)[None].expand(B,-1)
            return idx,idx
        knn=dict(self.conf.knn)
        pH,pW=images.shape[-2]//self.patch_size,images.shape[-1]//self.patch_size
        seeds=photo_complexity_weights(images,pH,pW,knn.get('init_alpha',2.),knn.get('init_eps',.05))*score
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            _,nearest,assign=hard_kmeans_chunked(geo.flatten(1,2),K,n_iters=knn.get('n_iters',50),
                chunk_size=knn.get('chunk_size',2048),init_mode='complexity',init_weights=seeds,
                point_weights=score if aq.weighted_update else None)
        return nearest,assign

    def _drop_input_patches(self,context,pixels):
        """Chunk context with `ratio` of its patches masked (see token_dropout) and stats."""
        cfg=self.conf.streaming.token_dropout
        image=context['image']
        B,V,_,H,W=image.shape
        P=self.patch_size
        seen=(self._patch_novelty_mask(pixels)<=self.conf.streaming.novel_region.patch_threshold).float()
        if cfg.only_seen:
            score=torch.rand_like(seen)*seen+seen  # seen patches first, in random order
            k=int(round(cfg.ratio*float(seen.flatten(1).sum(1).min())))
        else:
            score=torch.rand_like(seen)+(seen if cfg.prefer_seen else 0)
            k=int(round(cfg.ratio*score.shape[-1]*V))
        drop=torch.zeros_like(score).flatten(1)
        drop.scatter_(1,score.flatten(1).topk(k,dim=1).indices,1.)
        drop=drop.reshape(B,V,H//P,W//P)
        mask=drop.repeat_interleave(P,2).repeat_interleave(P,3)[:,:,None].bool()
        mean=image.new_tensor([0.485,0.456,0.406]).view(1,1,3,1,1)
        masked=dict(context,image=torch.where(mask,mean,image))
        stats={'dropout_ratio':drop.mean().detach(),
               'dropout_seen':((drop.flatten(1)*seen.flatten(1)).sum()/drop.sum().clamp_min(1)).detach(),
               'seen_patches':seen.mean().detach()}
        return masked,stats

    def _patch_novelty_mask(self,pixels):
        B,V,H,W=pixels.shape
        return F.avg_pool2d(pixels.reshape(B*V,1,H,W),self.patch_size,self.patch_size).reshape(B,V,-1)

    def _forward_chunk_tokens(self,data,memory_tokens=None,novelty_mask=None,state_tokens=None,
                              novelty_features=None,memory_context=None):
        """memory_context [B, M, D]: extra tokens joining the scene tokens in every decoder
        self-attention (retrieved_memory mode 'concat'), dropped afterwards."""
        local=self._local_context(data['context'])
        features,cam=self._backbone_features({'context':local})
        images=local['image']
        layers,geo,color=self._prepare(features,images)
        score=selection=None
        if novelty_features is not None:
            score=self._selection_scores(geo,novelty_features)
        if score is not None and self.conf.streaming.novel_region.learned_selection.adaptive_queries.enabled:
            tokens=None; nearest,assign=self._adaptive_clusters(geo,images,score.detach())
        else:
            tokens,nearest,assign=self._scene_tokens(geo,images)
        # Cluster with the native geometry representation, aggregate ONLY novel member patches.
        # Retain original cluster ids separately for local cone supervision.
        full_assign=assign
        novel=None
        retained=torch.arange(nearest.shape[1],device=geo.device)
        if score is not None:
            # Learned selection: score-weighted cluster means, cluster score = score-weighted
            # mean member score; clusters below prune_threshold (straight-through inference:
            # below threshold) are dropped.
            sel=self.conf.streaming.novel_region.learned_selection
            K=nearest.shape[1]; w=score.to(geo.dtype)
            mass=geo.new_zeros(1,K).scatter_add_(1,assign,w)
            cluster=geo.new_zeros(1,K).scatter_add_(1,assign,w*w)/mass.clamp_min(1e-6)
            cut=sel.threshold if sel.straight_through and not self.training else self._prune_threshold()
            retained=(cluster[0]>cut).nonzero().flatten()
            flat=geo.flatten(1,2)
            if K==flat.shape[1]:  # one token per cluster (no k-means): the token itself
                tokens=flat[:,retained]
            else:
                sums=flat.new_zeros(1,K,flat.shape[-1]).scatter_add_(1,assign[...,None].expand_as(flat),flat*w[...,None])
                tokens=(sums/mass.clamp_min(1e-6)[...,None])[:,retained]
            # Representative source patch: the highest-scoring member.
            w0=w.detach(); best=w0.new_zeros(1,K).scatter_reduce_(1,assign,w0,reduce='amax')
            ids=torch.arange(assign.shape[1],device=assign.device)[None].expand_as(assign)
            candidates=torch.where(w0>=best.gather(1,assign),ids,torch.full_like(ids,assign.shape[1]))
            nearest=torch.full((1,K),assign.shape[1],device=assign.device,dtype=torch.long).scatter_reduce_(1,assign,candidates,reduce='amin')[:,retained]
            novel=score>sel.threshold
            selection=dict(score=score,gate=cluster[:,retained].float())
        elif novelty_mask is not None:
            novel=novelty_mask.flatten(1)>self.conf.streaming.novel_region.patch_threshold
            K=tokens.shape[1]
            counts=geo.new_zeros(1,K).scatter_add_(1,assign,novel.to(geo))
            retained=(counts[0]>0).nonzero().flatten()
            flat=geo.flatten(1,2)
            sums=flat.new_zeros(1,K,flat.shape[-1]).scatter_add_(1,assign[...,None].expand_as(flat),flat*novel[...,None])
            tokens=(sums/counts.clamp_min(1)[...,None])[:,retained]
            # Representative source patch MUST be one of the novel cluster members.
            ids=torch.arange(assign.shape[1],device=assign.device)[None].expand_as(assign)
            candidates=torch.where(novel,ids,torch.full_like(ids,assign.shape[1]))
            nearest=torch.full((1,K),assign.shape[1],device=assign.device,dtype=torch.long).scatter_reduce_(1,assign,candidates,reduce='amin')[:,retained]
        state=state_tokens
        if state is None:
            state=self._initial_state(images.shape[0])
        self._set_state_token_pool(full_assign,retained)
        keys=geo.flatten(1,2)
        layer_scene_tokens={'initial':tokens}  # decoder input (cluster) tokens, then after each layer's state step
        memory_ca=memory_context is not None and self.conf.streaming.retrieved_memory.cross_attend
        for l in reversed(range(self.num_layers)):
            values=layers[l].flatten(1,2)
            tokens,_=self._ca_step(self.cross_attention[l],tokens,keys,values,
                                  use_ckpt=self.training and self.conf.use_checkpoint)
            if memory_ca:  # the memory reads the current chunk's patch features as the scene tokens do
                memory_context,_=self._ca_step(self.cross_attention[l],memory_context.to(tokens.dtype),keys,values,
                                               use_ckpt=self.training and self.conf.use_checkpoint)
            if memory_context is not None:
                K=tokens.shape[1]
                joint=self.self_attention[l](torch.cat([tokens,memory_context.to(tokens.dtype)],1))
                tokens,memory_context=joint[:,:K],joint[:,K:]
            else:
                tokens=self.self_attention[l](tokens)
            before,previous=tokens,state
            tokens,state=self._state_step(l,tokens,keys,values,state)
            self._record_state_ratios(l,before,tokens,previous,state)
            layer_scene_tokens[l]=tokens
        tokens,_=self._ca_step(self.color_ca,tokens,keys,color.flatten(1,2),
                              use_ckpt=self.training and self.conf.use_checkpoint)
        layer_scene_tokens['final']=tokens
        pose,camera,encoding=self._predict_pose(cam,*images.shape[-2:])
        return tokens,dict(scene_tokens=tokens,nearest_idx=nearest,assignments=full_assign,
            retained=retained,novel_members=novel,layer_tokens=[geo],state_tokens=state,local=local,
            layer_scene_tokens=layer_scene_tokens,
            pose_pred=pose,camera_pred=camera,pose_enc=encoding,selection=selection)

    @staticmethod
    def _targets_in_chunk_span(data,start,end):
        context,target=data['context'],data.get('target')
        if target is None or 'index' not in context or 'index' not in target:
            return None
        idx=context['index'][:,start:end,0]
        tgt=target['index'][...,0]
        # NO fallback to future targets for an early chunk without targets.
        return (tgt>=idx.amin(1,keepdim=True))&(tgt<=idx.amax(1,keepdim=True))

    def _image_loss(self,scene,context,mask=None):
        if context['image'].shape[1]==0:
            return scene.data_.sum()*0
        rgb=scene.render_view(context['camera'],context['pose'],rendering_mode='RGB')['rendering']
        gt=context['image'].float()
        error=(rgb-gt).abs() if self.gaussian_head.conf.use_l1_loss else (rgb-gt).square()
        pixel=error.mean() if mask is None else masked_mean(error,mask[:,:,None])
        loss=self.gaussian_head.conf.mse_weight*pixel
        # Spatial masking an LPIPS scalar is not a masked perceptual loss: use pixel-only for novel regions.
        if mask is None and self.gaussian_head.conf.lpips_weight>0:
            def percept(x,y):
                return self.gaussian_head.lpips({'rendering':x},{'image':y}).mean()
            pieces=[]
            for x,y in zip(rgb.flatten(0,1),gt.flatten(0,1)):
                pieces.append(checkpoint(percept,x[None].float(),y[None],use_reentrant=False))
            loss=loss+self.gaussian_head.conf.lpips_weight*torch.stack(pieces).mean()
        return loss

    def _auxiliary(self,local_scene,fused):
        ctx=fused['local']; loss=local_scene.data_.sum()*0
        terms={}
        if self.geoce_loss.conf.weight>0:
            terms['geoce']=self.geoce_loss(fused['layer_tokens'],ctx).mean()
            loss=loss+self.geoce_loss.conf.weight*terms['geoce']
        if self.pose_loss.conf.weight>0:
            pl,_=self.pose_loss(fused['pose_enc'],fused['pose_pred'],fused['camera_pred'],ctx['pose'],ctx['camera'])
            terms['pose']=pl['pose'].mean();loss=loss+self.pose_loss.conf.weight*terms['pose']
        if self.cone_loss.conf.weight>0 and local_scene.num_gaussians:
            # Reconstruct full cluster slots. Ignore removed slots in the cone reduction.
            K=int(fused['assignments'].max())+1
            G=self.conf.gaussians_per_token
            means=local_scene.means.reshape(1,-1,G,3)
            expanded=means.new_zeros(1,K,G,3).index_copy(1,fused['retained'],means)
            H,W=ctx['image'].shape[-2:]
            terms['cone']=self.cone_loss(expanded,fused['assignments'],ctx['pose'],ctx['camera'],
                (H//self.patch_size,W//self.patch_size),float(self.patch_size),active_clusters=fused['retained'],
                valid_members=fused['novel_members']).mean()
            loss=loss+self.cone_loss.conf.weight*terms['cone']
        if local_scene.num_gaussians:
            penalties=self.gaussian_head._penalties({'gaussians':local_scene})
            loss=loss+self.gaussian_head.conf.scale_penalty_weight*penalties['scale_penalty'].mean()
            loss=loss+self.gaussian_head.conf.opacity_penalty_weight*penalties['opacity_penalty'].mean()
            loss=loss+penalties['location_penalty'].mean()
        return loss,terms

    def _gate_gaussians(self,g,gate):
        """Multiply the opacities of the decoded Gaussians [1, K*G] by their cluster gate [1, K].

        Returns the gated Gaussians and, for straight-through training, the mask of the
        Gaussians open in the forward (None when all are kept)."""
        sel=self.conf.streaming.novel_region.learned_selection
        gate=gate.repeat_interleave(self.conf.gaussians_per_token,1)
        if not sel.straight_through:
            m=gate
        else:
            hard=(gate>sel.threshold).to(gate)
            m=hard+gate-gate.detach() if self.training else hard
        o0,o1=Gaussians.OPACITY_START,Gaussians.OPACITY_END
        d=g.data_.float()
        d=torch.cat([d[...,:o0],d[...,o0:o1]*m[...,None],d[...,o1:]],-1)
        keep=hard[0].bool() if self.training and sel.straight_through else None
        return Gaussians(d),keep

    def _selection_loss(self,selection,features,new,context,pixels,keep,ungated=None):
        """Guide the score to the error mask (BCE), penalize the alpha of the new Gaussians in
        the patches outside it, and an optional sparsity term on the mean score."""
        sel=self.conf.streaming.novel_region.learned_selection
        score=selection['score'].float().clamp(1e-6,1-1e-6)
        novel_target=(features[...,0].float()/self.conf.streaming.novel_region.patch_threshold).clamp(0,1).flatten(1)
        error_target=((features[...,4].float()-sel.guide_error_low)/(sel.guide_error_high-sel.guide_error_low)).clamp(0,1).flatten(1)
        alpha_target=features[...,1].float().clamp(0,1).flatten(1)  # patch mean of 1 - alpha
        target={'novel':novel_target,'error':error_target,'novel_or_error':torch.maximum(novel_target,error_target),
                'alpha':alpha_target,'alpha_or_error':torch.maximum(alpha_target,error_target)}[sel.guide_target]
        guide=F.binary_cross_entropy(score,target)
        outside=score.new_zeros(())
        if sel.outside_weight>0 and new.num_gaussians:
            scene=new if sel.outside_gated or ungated is None else ungated
            alpha=scene.render_view(context['camera'],context['pose'],rendering_mode='RGB')['alphas'][:,:,0]
            # Outside = patches the hard mask leaves out (pixels of a novel patch are inside).
            B,V,H,W=pixels.shape
            novel=(features[...,0]>self.conf.streaming.novel_region.patch_threshold).float()
            novel=novel.reshape(B*V,1,H//self.patch_size,W//self.patch_size)
            covered=1-F.interpolate(novel,size=(H,W),mode='nearest').reshape(B,V,H,W)
            outside=(alpha*covered).sum()/covered.sum().clamp_min(1)
        loss=sel.guide_weight*guide+sel.outside_weight*outside+sel.sparsity_weight*score.mean()
        kept=(keep.float().mean()*keep.numel()/self.conf.gaussians_per_token if keep is not None
              else score.new_tensor(float(selection['gate'].shape[1])))
        return loss,{'select_guide':guide.detach(),'select_outside':outside.detach(),
                     'select_score':score.mean().detach(),'select_kept':(kept/score.shape[1]).detach(),
                     'select_mask':target.mean().detach(),'select_cut':score.new_tensor(self._prune_threshold())}

    def _forward(self,data):
        ctx=data['context'];cfg=self.conf.streaming
        if ctx['image'].shape[0]!=1:
            raise ValueError('Novel-region streaming currently supports batch_size=1')
        ranges=self._streaming_chunk_ranges(ctx['image'].shape[1], data)
        select=cfg.novel_region.learned_selection
        if select.enabled and self.training:
            self.streaming_select_step+=1
        scene=state=None; terms=[]; aux=[]; masks=[]; individual=[]; predictions=[]
        distill=self._distill_targets(ctx,ranges) if cfg.token_distillation.enabled and self.training else {}
        distill_terms=[]
        dropout_stats=[]
        memory_tokens=[]; memory_gaussians=[]  # retrieved_memory: previous scene tokens and their world Gaussians
        self.__dict__['_state_stats']={}
        recon=cfg.memory_reconstruction.enabled and self.training
        if recon:
            self.streaming_recon_step+=1
        if cfg.learnable_state.read_gate_floor and self.training:
            self.streaming_read_gate_step+=1
        recon_terms=[]; recon_aux=[]
        for i,(s,e) in enumerate(ranges):
            current=self._slice_context(ctx,s,e,ctx['image'].shape[1])
            pixels=features=None
            if scene is not None and cfg.novel_region.enabled:
                if select.enabled:
                    pixels,features=self._novel_pixel_mask(scene,current,features=True)
                else:
                    pixels=self._novel_pixel_mask(scene,current)
            self.__dict__['_state_chunk']=i
            inputs=current
            if cfg.token_dropout.enabled and self.training and pixels is not None:
                inputs,stats=self._drop_input_patches(current,pixels)
                dropout_stats.append(stats)
            context_tokens=None
            if cfg.retrieved_memory.enabled:
                retrieved=None
                if memory_tokens:
                    retrieved=self._retrieve_memory(torch.cat(memory_tokens,1),Gaussians(torch.cat(memory_gaussians,1)),
                                                    current,ctx['pose'][:,s].Rt.float())
                if cfg.retrieved_memory.mode=='concat':
                    context_tokens=retrieved
                else:
                    state=self._initial_state(ctx['image'].shape[0])
                    if retrieved is not None:
                        state=torch.cat([state.to(retrieved),retrieved],1)
            with self._chunk_weights(i):
                tok,fused=self._forward_chunk_tokens({'context':inputs},state_tokens=state,
                    novelty_mask=self._patch_novelty_mask(pixels) if pixels is not None else None,
                    novelty_features=features,**({'memory_context':context_tokens} if context_tokens is not None else {}))
                if i in distill and tok.shape[1]:
                    # Right after chunk i's tokens: _state_token_pool is still chunk i's.
                    distill_terms.append(self._distill_loss(fused['layer_scene_tokens'],distill.pop(i)))
                with torch.autocast('cuda',enabled=False):
                    local=self.gaussian_head.decode_gaussians(tok.float())
            state=fused['state_tokens']
            if recon and i+1<len(ranges):
                loss,diagnostics=self._recon_loss(ctx,s,e,state,tok)
                recon_terms.append(loss);recon_aux.append(diagnostics)
            selection=fused.get('selection'); keep=None; ungated=None
            if selection is not None:
                if select.opacity_gate:
                    if not select.outside_gated and self.training and select.outside_weight>0:
                        with torch.autocast('cuda',enabled=False):
                            ungated=self._transform_gaussians(local,ctx['pose'][:,s].Rt)
                    local,keep=self._gate_gaussians(local,selection['gate'])
            with torch.autocast('cuda',enabled=False):
                new=self._transform_gaussians(local,ctx['pose'][:,s].Rt)
                if cfg.retrieved_memory.enabled and tok.shape[1]:
                    stored=fused['layer_scene_tokens']['initial'] if cfg.retrieved_memory.source=='cluster' else tok
                    mem_tok,mem_g=stored.detach(),new.data_.detach()
                    if keep is not None:  # straight-through: drop the clusters closed in the forward
                        G=self.conf.gaussians_per_token
                        open_=keep.reshape(-1,G).any(1)
                        mem_tok=mem_tok[:,open_]; mem_g=mem_g.reshape(1,-1,G,mem_g.shape[-1])[:,open_].flatten(1,2)
                    if mem_tok.shape[1]:
                        memory_tokens.append(mem_tok); memory_gaussians.append(mem_g)
                previous=scene
                scene=new if scene is None else Gaussians(torch.cat([scene.data_,new.data_],1))
                if self.training:
                    value=cfg.current_weight*self._image_loss(scene,current)
                    if s and cfg.history_weight>0:
                        ids=torch.linspace(0,s-1,min(s,cfg.history_views),device=tok.device).round().long()
                        past={k:v[:,ids] if hasattr(v,'shape') and len(v.shape)>=2 and v.shape[1]==ctx['image'].shape[1] else v for k,v in ctx.items()}
                        value=value+cfg.history_weight*self._image_loss(scene,past)
                    if pixels is not None and new.num_gaussians:
                        value=value+cfg.novel_region.masked_loss_weight*self._image_loss(new,current,pixels)
                    if 'target' in data and cfg.target_weight>0:
                        m=self._targets_in_chunk_span(data,s,e)
                        # No temporal metadata -> final-only targets, never future leakage in early supervision.
                        ids=m[0].nonzero().flatten() if m is not None else torch.arange(data['target']['image'].shape[1],device=tok.device)[:0]
                        if len(ids):
                            target={k:v[:,ids] for k,v in data['target'].items() if hasattr(v,'shape') and len(v.shape)>=2}
                            value=value+cfg.target_weight*self._image_loss(scene,target)
                            if previous is not None and new.num_gaussians and cfg.novel_region.enabled:
                                target_novel=self._novel_pixel_mask(previous,target)
                                value=value+cfg.novel_region.masked_loss_weight*self._image_loss(new,target,target_novel)
                    extra,diagnostics=self._auxiliary(local,fused)
                    if selection is not None:
                        loss,more=self._selection_loss(selection,features,new,current,pixels,keep,ungated)
                        extra=extra+loss;diagnostics.update(more)
                    elif cfg.novel_region.outside_weight>0 and pixels is not None and new.num_gaussians:
                        alpha=new.render_view(current['camera'],current['pose'],rendering_mode='RGB')['alphas'][:,:,0]
                        novel=(self._patch_novelty_mask(pixels)>cfg.novel_region.patch_threshold).float()
                        B_,V_,H_,W_=pixels.shape
                        novel=F.interpolate(novel.reshape(B_*V_,1,H_//self.patch_size,W_//self.patch_size),size=(H_,W_),mode='nearest').reshape(B_,V_,H_,W_)
                        covered=1-novel
                        outside=(alpha*covered).sum()/covered.sum().clamp_min(1)
                        extra=extra+cfg.novel_region.outside_weight*outside;diagnostics['outside']=outside.detach()
                    terms.append(value+extra);aux.append(diagnostics)
                if keep is not None and not bool(keep.all()):
                    # Carry only the Gaussians open in the forward (training decodes down to the floor).
                    new=Gaussians(new.data_[:,keep])
                    scene=new if previous is None else Gaussians(torch.cat([previous.data_,new.data_],1))
                if not self.training and cfg.prune_opacity>0 and previous is not None and previous.num_gaussians:
                    if self.light_chunk_predictions:
                        raise ValueError('streaming.prune_opacity does not work with light_chunk_predictions')
                    kept_old=previous.opacities[0]>=cfg.prune_opacity
                    scene=Gaussians(torch.cat([previous.data_[:,kept_old],new.data_],1))
                masks.append(pixels)
                if self.light_chunk_predictions:
                    individual.append(scene.data_.shape[1])  # map size after chunk i, as views below
                else:
                    individual.append(new.detach())
                    with torch.no_grad():
                        predictions.append({'gaussians':scene.detach()})
                if i+1<len(ranges) and cfg.bptt_chunks and (i+1)%cfg.bptt_chunks==0:
                    scene,state=scene.detach(),self._detach_state(state)
        if self.light_chunk_predictions:
            data,ends=scene.data_.detach(),individual
            predictions=[{'gaussians':Gaussians(data[:,:e])} for e in ends]
            individual=[Gaussians(data[:,s:e]) for s,e in zip([0]+ends[:-1],ends)]
        final=scene.data_.sum()*0
        if self.training and 'target' in data and cfg.final_target_weight>0:
            final=cfg.final_target_weight*self._image_loss(scene,data['target'])
        with torch.no_grad():
            result=self.gaussian_head._render_results(scene.detach(),data)|{'gaussians':scene.detach()}
        if distill_terms:
            result['streaming_distill']=torch.stack(distill_terms).mean()
        if recon_terms:
            result['streaming_recon']=torch.stack(recon_terms).mean()
            result['streaming_recon_aux']=recon_aux
        if dropout_stats:
            result['streaming_dropout']={k:torch.stack([d[k] for d in dropout_stats]).mean() for k in dropout_stats[0]}
        stats=self.__dict__.pop('_state_stats')
        result['streaming_state_stats']={k:torch.stack(v).mean() for k,v in stats.items()}
        result.update(streaming_loss_terms=terms,streaming_aux=aux,streaming_final_loss=final,
            streaming_chunk_ranges=ranges,streaming_chunk_predictions=predictions,
            streaming_individual_gaussians=individual,streaming_novelty_masks=masks)
        return result

    def loss(self,pred,data):
        with torch.no_grad():
            losses,metrics=self.gaussian_head.loss(pred,data)
        if pred['streaming_loss_terms']:
            total=torch.stack(pred['streaming_loss_terms']).mean()+pred['streaming_final_loss']
            losses={'total':total.reshape(1),'streaming/final_target':pred['streaming_final_loss'].reshape(1)}
            if 'streaming_distill' in pred:
                distill=pred['streaming_distill']
                losses['total']=losses['total']+self.conf.streaming.token_distillation.weight*distill.reshape(1)
                losses['streaming/distill']=distill.detach().reshape(1)
            if 'streaming_recon' in pred:
                recon=pred['streaming_recon']
                losses['total']=losses['total']+self.conf.streaming.memory_reconstruction.weight*recon.reshape(1)
                losses['streaming/recon']=recon.detach().reshape(1)
                for key in ('recon_l1','recon_depth','recon_psnr_current','recon_psnr_past','recon_low_pass'):
                    vals=[x[key] for x in pred['streaming_recon_aux'] if key in x]
                    if vals: losses['streaming/'+key]=torch.stack(vals).mean().reshape(1)
            for key in ('geoce','cone','pose','outside','select_guide','select_outside','select_score','select_kept','select_mask','select_cut'):
                vals=[x[key] for x in pred['streaming_aux'] if key in x]
                if vals: losses['streaming/'+key]=torch.stack(vals).mean().reshape(1)
            # State read gates tanh(g_l) (chunks 2..N; first_chunk_weights: chunk 1 separately).
            gates=[('read_gate',getattr(self,'streaming_read_gate',None)),
                   ('first_chunk_read_gate',getattr(self,'streaming_first_chunk_params',{}).get('streaming_read_gate'))]
            for name,g in gates:
                if isinstance(g,torch.Tensor):
                    for l,v in enumerate(g.detach().tanh()):
                        losses[f'streaming/{name}_{l}']=v.reshape(1)
            st=self.conf.streaming.learnable_state
            if st.read_gate_floor:
                losses['streaming/read_gate_floor']=torch.tensor([self._read_gate_floor()],device=total.device)
            if st.read_gate_min>0 and self.training:
                gate=self.streaming_read_gate.tanh()+self._read_gate_floor()
                penalty=F.relu(st.read_gate_min-gate).mean()
                losses['total']=losses['total']+st.read_gate_min_weight*penalty.reshape(1)
                losses['streaming/read_gate_min']=penalty.detach().reshape(1)
            for key,v in pred.get('streaming_dropout',{}).items():
                losses[f'streaming/{key}']=v.reshape(1)
            # Feature norm ratios of the state read/write (see _record_state_ratios).
            for key,v in pred.get('streaming_state_stats',{}).items():
                losses[f'streaming/{key}']=v.reshape(1)
        if not self.training:
            metrics={**metrics,**{f'streaming/{k}':v.reshape(1) for k,v in pred.get('streaming_state_stats',{}).items()}}
        if not self.training and self.conf.streaming.chunk_metrics:
            metrics={**metrics,**self._chunk_metrics(pred,data)}
        return losses,metrics

    @torch.no_grad()
    def _chunk_metrics(self,pred,data):
        """Validation quality of every accumulated chunk map, as in the legacy streaming eval.

        streaming/chunk_i/* for i = 0..N-1 (scenes with fewer chunks leave the key out):
          span_target_*   targets inside chunk i's index span (chunks without span targets are left out)
          seen_target_*   targets up to chunk i's last index (prefix holdout)
          all_target_psnr every target, including views not observed yet
          seen_context_psnr / current_context_psnr  context [:end] / chunk i's own context
          new_context_psnr chunk i's context rendered with its new Gaussians only
          count, means_*, opacity_*  stats of chunk i's new Gaussians; accumulated_count
        streaming/span_target_* is the mean over chunks that have span targets.
        legacy/{psnr,lpips} reproduce the old repository's validation psnr/lpips exactly:
        the mean over ALL chunks, a chunk without span targets contributing 0.
        """
        from splatfactory.models.metrics import calculate_lpips, calculate_psnr, calculate_ssim
        chunks,ranges=pred.get('streaming_chunk_predictions'),pred.get('streaming_chunk_ranges')
        if not chunks or not ranges:
            return {}
        ctx,tgt=data['context'],data.get('target')
        individual=pred.get('streaming_individual_gaussians',[])
        n=ctx['image'].shape[1]

        def views(group,ids):
            return {k:v[:,ids] for k,v in group.items() if hasattr(v,'shape') and len(v.shape)>=2 and v.shape[1]==group['image'].shape[1]}

        def quality(scene,group,ids,full=False):
            if ids is None or len(ids)==0:
                return {}
            g=views(group,ids)
            with torch.autocast('cuda',enabled=False):
                rgb=scene.render_view(g['camera'],g['pose'],rendering_mode='RGB')['rendering']
            rgb,gt=rgb.flatten(0,1).float().clamp(0,1),g['image'].flatten(0,1).float()
            out={'psnr':calculate_psnr(rgb,gt).mean()}
            if full:
                out['ssim']=calculate_ssim(rgb,gt).mean()
                out['lpips']=calculate_lpips(rgb,gt,batch_size=8).mean()
            return out

        metrics={};span=collections.defaultdict(list);legacy=collections.defaultdict(list)
        device=ctx['image'].device
        ctx_idx=ctx['index'][0,:,0] if 'index' in ctx else None
        tgt_idx=tgt['index'][0,:,0] if tgt is not None and 'index' in tgt else None
        for i,(chunk,(s,e)) in enumerate(zip(chunks,ranges)):
            scene=chunk['gaussians'];p=f'streaming/chunk_{i}/'
            groups={'seen_context':(ctx,torch.arange(e,device=device),False),
                    'current_context':(ctx,torch.arange(s,e,device=device),False)}
            if tgt is not None:
                groups['all_target']=(tgt,torch.arange(tgt['image'].shape[1],device=device),False)
                if tgt_idx is not None and ctx_idx is not None:
                    lo,hi=ctx_idx[s:e].min(),ctx_idx[s:e].max()
                    groups['span_target']=(tgt,((tgt_idx>=lo)&(tgt_idx<=hi)).nonzero().flatten(),True)
                    groups['seen_target']=(tgt,(tgt_idx<=hi).nonzero().flatten(),True)
            for name,(group,ids,full) in groups.items():
                for key,value in quality(scene,group,ids,full).items():
                    metrics[p+f'{name}_{key}']=value.reshape(1)
                    if name=='span_target':
                        span[key].append(value)
            if tgt is not None and 'span_target' in groups:
                # Legacy ZipSplat validation psnr/lpips: head target render, span-masked view
                # mean with clamp(min=1), so a chunk without span targets counts as 0.
                with torch.autocast('cuda',enabled=False):
                    rgb=self.gaussian_head._render_view_pair(scene,tgt,'target')[0]['target_rgb']
                rgb,gt=rgb.flatten(0,1).float(),tgt['image'].flatten(0,1).float()
                w=torch.zeros(rgb.shape[0],device=device)
                w[groups['span_target'][1]]=1
                legacy['psnr'].append((calculate_psnr(rgb,gt)*w).sum()/w.sum().clamp(min=1))
                lp=self.gaussian_head.lpips({'rendering':rgb},{'image':gt}).reshape(-1)
                legacy['lpips'].append((lp*w).sum()/w.sum().clamp(min=1))
            metrics[p+'accumulated_count']=scene.means.new_full((1,),float(scene.num_gaussians))
            if i<len(individual):
                new=individual[i]
                metrics[p+'count']=new.means.new_full((1,),float(new.num_gaussians))
                if new.num_gaussians:
                    for key,value in quality(new,ctx,torch.arange(s,e,device=device)).items():
                        metrics[p+f'new_context_{key}']=value.reshape(1)
                    metrics[p+'means_mean']=new.means.float().mean().reshape(1)
                    metrics[p+'means_std']=new.means.float().std().reshape(1)
                    metrics[p+'opacity_mean']=new.opacities.float().mean().reshape(1)
                    metrics[p+'opacity_max']=new.opacities.float().max().reshape(1)
        for key,values in span.items():
            metrics[f'streaming/span_target_{key}']=torch.stack(values).mean().reshape(1)
        for key,values in legacy.items():
            metrics[f'legacy/{key}']=torch.stack(values).mean().reshape(1)
        metrics['streaming/chunk_count']=ctx['image'].new_full((1,),float(len(ranges)))
        metrics['streaming/context_views']=ctx['image'].new_full((1,),float(n))
        return metrics

    def visualize(self,pred,data,**kwargs):
        # Keep native plotting; no cluster ids from different chunks are mixed.
        from splatfactory.visualization.visualize_batch import visualize_batch
        figures=visualize_batch(pred,data,**kwargs)
        if self.conf.streaming.chunk_plots:
            figures|=self._chunk_figures(pred,data,dpi=kwargs.get('dpi',50))
        return figures

    @torch.no_grad()
    def _chunk_figures(self,pred,data,dpi=50):
        """Legacy-style streaming plots, one figure per chunk i: chunk i's own Gaussians next to
        the accumulated map of chunks 1..i, on chunk i's first/last context view (with its
        novelty mask) and on every target."""
        from splatfactory.visualization.visualize_batch import make_streaming_chunk_figure
        chunks,ranges=pred.get('streaming_chunk_predictions'),pred.get('streaming_chunk_ranges')
        individual=pred.get('streaming_individual_gaussians') or []
        masks=pred.get('streaming_novelty_masks') or []
        if not chunks or not ranges or len(individual)<len(chunks):
            return {}
        # The trainer plots with the CPU batch; render on the device of the Gaussians.
        from splatfactory.utils.mappings import batch_to_device
        data=batch_to_device({k:data[k] for k in ('context','target') if k in data},chunks[0]['gaussians'].device)
        ctx,tgt=data['context'],data.get('target');n=ctx['image'].shape[1]
        novelty=any(m is not None for m in masks)
        figures={}
        for i,((s,e),accumulated,own) in enumerate(zip(ranges,chunks,individual)):
            groups=[('context',ctx,sorted({s,e-1}))]
            if tgt is not None:
                groups.append(('target',tgt,list(range(tgt['image'].shape[1]))))
            mask=masks[i] if i<len(masks) else None
            rows=[]
            for split,group,ids in groups:
                cam,pose=group['camera'][:,ids],group['pose'][:,ids]
                with torch.autocast('cuda',enabled=False):
                    total=accumulated['gaussians'].render_view(cam,pose,rendering_mode='RGB')['rendering'][0]
                    alone=(own.render_view(cam,pose,rendering_mode='RGB')['rendering'][0] if own.num_gaussians
                           else torch.zeros_like(total))
                for k,v in enumerate(ids):
                    m=None
                    if split=='context' and novelty:
                        # Chunk 1 has no previous map: an explicit all-zero mask, as before.
                        m=(group['image'].new_zeros(group['image'].shape[-2:]) if mask is None
                           else mask[0,v if mask.shape[1]==n else v-s])
                    label=f"{split.capitalize()} ID: {int(group['index'][0,v,0]) if 'index' in group else v}"
                    rows.append(dict(label=label,gt=group['image'][0,v],own=alone[k],accumulated=total[k],novelty=m))
            figures[f'streaming_chunk_{i+1}']=make_streaming_chunk_figure(rows,i,dpi)
        return figures


__main_model__ = ZipSplatStreaming
