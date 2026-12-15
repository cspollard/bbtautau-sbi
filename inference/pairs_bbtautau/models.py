"""PAIRS neural architectures.

* ``PerEventEmbedder`` t_omega: jets -> Linear+SiLU -> ``jet_num_layers`` masked self-attention
  blocks (``SetTransformerJetBlock``: residual MHA + FFN, no normalisation layers) -> masked mean
  over jets -> concat with event invariants -> Linear+SiLU -> ``event_num_blocks``
  ``ResidualMLPBlock`` -> SiLU -> unconstrained ``Linear`` to R^l (no output activation, as required
  by Assumption A3 of Theorem 1 in arXiv:2605.07972).
* ``ConditionalSplineFlow2D`` q_phi(theta | context): a small context MLP followed by alternating
  ``RationalQuadraticCoupling2D`` layers (mu then kl, ...) over a standard Gaussian base on
  ``[-flow_tail_bound, flow_tail_bound]`` with linear tails, or over Uniform(-1, 1)^2 with
  ``tail_bound = 1`` and free boundary derivatives (``uniform_base=True``).
* ``PairsModel``: embedder + masked mean-pool aggregator T_omega(X_N) + flow head. Context for the
  head is ``[standardised T_bar, N_enc]`` with ``N_enc = N / M`` in Stage 1 (``configure_stage1``)
  and standardised log(N + 1) in Stage 3 (``configure_stage3``). Targets theta = (mu, kl) are
  standardised by the prior moments (optionally a logit transform of mu); ``log_prob_*`` /
  ``nll_*`` include all Jacobians so they are exact densities in physical units.

Shapes: B sets, J jets per event, N events per set, l = ``cfg.embed_dim``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .physics import mu_tilt_log_weight


class ResidualMLPBlock(nn.Module):
    """Residual MLP block x + MLP(x) with SiLU activations (no normalisation), width ``dim``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SetTransformerJetBlock(nn.Module):
    """Permutation-equivariant Transformer block over jets within one event."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.SiLU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x: torch.Tensor, jet_mask: torch.Tensor) -> torch.Tensor:
        """Apply masked self-attention and FFN.

        Args:
            x: (B_ev, J, D)
            jet_mask: (B_ev, J) bool, True for valid jets.
        """
        # Guard against all-False rows causing NaN in softmax without GPU->CPU host sync
        safe_mask = jet_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~jet_mask.any(dim=1))

        key_padding_mask = ~safe_mask
        attn_out, _ = self.attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.ffn(x)
        return x * jet_mask.unsqueeze(-1).to(x.dtype)


class PerEventEmbedder(nn.Module):
    """Permutation-invariant (over jets) per-event embedder t_omega: X -> R^l.

    Encodes the padded jet list via masked Set Transformer layers + masked mean pooling,
    concatenates the event-level invariants, applies residual MLP blocks and terminates in an
    unconstrained linear projection to R^l (Assumption A3 of PAIRS Theorem 1). Input feature
    layout is given by ``data.JET_FEATURE_NAMES`` / ``data.EVENT_FEATURE_NAMES``.
    """

    def __init__(
        self,
        jet_feat_dim: int,
        evt_feat_dim: int,
        cfg: ModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d_jet = cfg.jet_hidden_dim
        self.jet_in = nn.Sequential(
            nn.Linear(jet_feat_dim, d_jet),
            nn.SiLU(),
        )
        self.jet_blocks = nn.ModuleList(
            [
                SetTransformerJetBlock(d_jet, cfg.jet_num_heads)
                for _ in range(cfg.jet_num_layers)
            ]
        )

        d_evt = cfg.event_hidden_dim
        self.evt_in = nn.Sequential(
            nn.Linear(d_jet + evt_feat_dim, d_evt),
            nn.SiLU(),
        )
        self.evt_blocks = nn.ModuleList(
            [ResidualMLPBlock(d_evt) for _ in range(cfg.event_num_blocks)]
        )
        # Unconstrained linear output layer (no activation / no softmax)
        self.out_proj = nn.Linear(d_evt, cfg.embed_dim)

    def forward(
        self,
        jet_feats: torch.Tensor,
        jet_mask: torch.Tensor,
        evt_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Embed a batch of single events.

        Args:
            jet_feats: (B_ev, J, F_jet)
            jet_mask:  (B_ev, J) bool
            evt_feats: (B_ev, F_evt)
        Returns:
            embeddings: (B_ev, embed_dim)
        """
        mask_f = jet_mask.unsqueeze(-1).to(jet_feats.dtype)
        h = self.jet_in(jet_feats) * mask_f
        for block in self.jet_blocks:
            h = block(h, jet_mask)

        denom = mask_f.sum(dim=1).clamp(min=1.0)
        pooled = (h * mask_f).sum(dim=1) / denom

        x = torch.cat([pooled, evt_feats], dim=-1)
        x = self.evt_in(x)
        for block in self.evt_blocks:
            x = block(x)
        x = F.silu(x)
        return self.out_proj(x)


def _rational_quadratic_spline(
    inputs: torch.Tensor,
    unnorm_widths: torch.Tensor,
    unnorm_heights: torch.Tensor,
    unnorm_derivatives: torch.Tensor,
    inverse: bool = False,
    tail_bound: float = 3.5,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_derivative: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Elementwise monotonic rational-quadratic spline (Durkan et al., 2019).

    Uses linear identity tails outside [-tail_bound, tail_bound] and MPS-safe
    tensor operations (strictly float32, no torch.searchsorted dependency).
    """
    num_bins = unnorm_widths.shape[-1]
    if min_bin_width * num_bins > 1.0:
        raise ValueError("min_bin_width * num_bins must be <= 1.0")
    if min_bin_height * num_bins > 1.0:
        raise ValueError("min_bin_height * num_bins must be <= 1.0")

    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    x_clamped = inputs.clamp(-tail_bound, tail_bound)

    # Compute normalized widths, heights, and positive interior knot derivatives
    widths = F.softmax(unnorm_widths, dim=-1)
    widths = min_bin_width + (1.0 - min_bin_width * num_bins) * widths
    widths = widths * (2.0 * tail_bound)
    cumwidths = F.pad(torch.cumsum(widths, dim=-1), (1, 0), value=0.0) - tail_bound
    cumwidths[..., 0] = -tail_bound
    cumwidths[..., -1] = tail_bound

    heights = F.softmax(unnorm_heights, dim=-1)
    heights = min_bin_height + (1.0 - min_bin_height * num_bins) * heights
    heights = heights * (2.0 * tail_bound)
    cumheights = F.pad(torch.cumsum(heights, dim=-1), (1, 0), value=0.0) - tail_bound
    cumheights[..., 0] = -tail_bound
    cumheights[..., -1] = tail_bound

    # Shift softplus so zero raw parameter initializes derivative = 1.0
    deriv_shift = math.log(math.expm1(1.0 - min_derivative))
    knot_d = min_derivative + F.softplus(unnorm_derivatives + deriv_shift)
    if unnorm_derivatives.shape[-1] == num_bins + 1:
        derivatives = knot_d
    elif unnorm_derivatives.shape[-1] == num_bins - 1:
        ones = torch.ones(*knot_d.shape[:-1], 1, dtype=knot_d.dtype, device=knot_d.device)
        derivatives = torch.cat([ones, knot_d, ones], dim=-1)
    else:
        raise ValueError(
            f"unnorm_derivatives last dim must be num_bins-1 ({num_bins - 1}) "
            f"or num_bins+1 ({num_bins + 1}), got {unnorm_derivatives.shape[-1]}"
        )

    knots = cumheights if inverse else cumwidths
    # Bin lookup via comparison sum (static shapes, no host sync on MPS)
    bin_idx = ((x_clamped.unsqueeze(-1) >= knots[..., :-1]).sum(dim=-1) - 1).clamp(0, num_bins - 1)
    idx_col = bin_idx.unsqueeze(-1)

    input_cumwidths = torch.gather(cumwidths, -1, idx_col).squeeze(-1)
    input_bin_widths = torch.gather(widths, -1, idx_col).squeeze(-1)
    input_cumheights = torch.gather(cumheights, -1, idx_col).squeeze(-1)
    input_bin_heights = torch.gather(heights, -1, idx_col).squeeze(-1)

    input_delta = input_bin_heights / input_bin_widths
    dk = torch.gather(derivatives, -1, idx_col).squeeze(-1)
    dkp1 = torch.gather(derivatives, -1, idx_col + 1).squeeze(-1)
    deriv_sum_m2 = dkp1 + dk - 2.0 * input_delta

    if inverse:
        dy = x_clamped - input_cumheights
        a = input_bin_heights * (input_delta - dk) + dy * deriv_sum_m2
        b = input_bin_heights * dk - dy * deriv_sum_m2
        c = -input_delta * dy
        discriminant = torch.clamp(b * b - 4.0 * a * c, min=0.0)
        sqrt_disc = torch.sqrt(discriminant)

        # Branch on sign of b to eliminate floating-point cancellation
        root_citardauq = (-2.0 * c) / torch.clamp(b + sqrt_disc, min=1e-12)
        root_direct = (-b + sqrt_disc) / torch.where(a.abs() > 1e-12, 2.0 * a, torch.ones_like(a))
        xi = torch.where((b >= 0.0) | (a.abs() <= 1e-12), root_citardauq, root_direct)
        xi = xi.clamp(0.0, 1.0)

        out_in = xi * input_bin_widths + input_cumwidths
        xi_1mxi = xi * (1.0 - xi)
        denom = input_delta + deriv_sum_m2 * xi_1mxi
        deriv_num = (input_delta * input_delta) * (
            dkp1 * (xi * xi) + 2.0 * input_delta * xi_1mxi + dk * ((1.0 - xi) * (1.0 - xi))
        )
        logdet_in = -(torch.log(torch.clamp(deriv_num, min=1e-18)) - 2.0 * torch.log(torch.clamp(denom, min=1e-18)))
    else:
        xi = ((x_clamped - input_cumwidths) / input_bin_widths).clamp(0.0, 1.0)
        xi_1mxi = xi * (1.0 - xi)
        denom = input_delta + deriv_sum_m2 * xi_1mxi
        numer = input_delta * (xi * xi) + dk * xi_1mxi
        out_in = input_cumheights + input_bin_heights * (numer / denom)

        deriv_num = (input_delta * input_delta) * (
            dkp1 * (xi * xi) + 2.0 * input_delta * xi_1mxi + dk * ((1.0 - xi) * (1.0 - xi))
        )
        logdet_in = torch.log(torch.clamp(deriv_num, min=1e-18)) - 2.0 * torch.log(torch.clamp(denom, min=1e-18))

    outputs = torch.where(inside, out_in, inputs)
    logabsdet = torch.where(inside, logdet_in, torch.zeros_like(inputs))
    return outputs, logabsdet


class RationalQuadraticCoupling2D(nn.Module):
    """2D coupling layer: transforms coordinate ``transform_dim`` with a rational-quadratic spline.

    Spline parameters come from a small residual MLP of (the other coordinate, context). The
    output layer is initialised near zero so the layer starts close to the identity. With
    ``free_boundary_derivatives`` the spline has learned boundary slopes (3K+1 outputs instead of
    3K-1), needed for the Uniform(-1, 1)^2 base.
    """

    def __init__(
        self,
        transform_dim: int,
        context_dim: int,
        hidden_dim: int,
        num_blocks: int,
        num_bins: int,
        tail_bound: float,
        free_boundary_derivatives: bool = False,
    ) -> None:
        super().__init__()
        if transform_dim not in (0, 1):
            raise ValueError("transform_dim must be 0 or 1 for 2D coupling layer")
        self.transform_dim = transform_dim
        self.cond_dim = 1 - transform_dim
        self.num_bins = num_bins
        self.tail_bound = tail_bound
        self.free_boundary_derivatives = bool(free_boundary_derivatives)

        out_dim = 3 * num_bins + 1 if self.free_boundary_derivatives else 3 * num_bins - 1
        self.in_proj = nn.Sequential(
            nn.Linear(1 + context_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_dim) for _ in range(num_blocks)]
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        # Near-identity initialization for stable early flow optimization
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out_proj.bias)

    def _spline_params(
        self,
        x_cond: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = torch.cat([x_cond.unsqueeze(-1), context], dim=-1)
        h = self.in_proj(inp)
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(F.silu(h))
        k = self.num_bins
        return raw[..., :k], raw[..., k : 2 * k], raw[..., 2 * k :]

    def _transform(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        inverse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_cond = x[..., self.cond_dim]
        x_trans = x[..., self.transform_dim]
        w, h, d = self._spline_params(x_cond, context)
        y_trans, logabsdet = _rational_quadratic_spline(
            x_trans,
            w,
            h,
            d,
            inverse=inverse,
            tail_bound=self.tail_bound,
        )
        out = x.clone()
        out[..., self.transform_dim] = y_trans
        return out, logabsdet

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._transform(x, context, inverse=False)

    def inverse(self, z: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._transform(z, context, inverse=True)


class ConditionalSplineFlow2D(nn.Module):
    """2D conditional normalizing flow with Gaussian or Uniform(-1, 1)^2 base distribution.

    Works in standardised theta space; ``cond`` (B, cond_in_dim) is first mapped by a context MLP.
    ``log_prob`` returns -1e6 for points that map outside the support of the uniform base.
    """

    def __init__(self, cond_in_dim: int, cfg: ModelConfig, uniform_base: bool = False) -> None:
        super().__init__()
        self.uniform_base = bool(uniform_base)
        tail_bound = 1.0 if self.uniform_base else cfg.flow_tail_bound
        self.context_net = nn.Sequential(
            nn.Linear(cond_in_dim, cfg.context_hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.context_hidden_dim, cfg.context_hidden_dim),
            nn.SiLU(),
        )
        self.transforms = nn.ModuleList(
            [
                RationalQuadraticCoupling2D(
                    transform_dim=i % 2,
                    context_dim=cfg.context_hidden_dim,
                    hidden_dim=cfg.flow_hidden_dim,
                    num_blocks=cfg.flow_num_blocks,
                    num_bins=cfg.flow_num_bins,
                    tail_bound=tail_bound,
                    free_boundary_derivatives=self.uniform_base,
                )
                for i in range(cfg.flow_num_transforms)
            ]
        )

    def log_prob(self, theta_std: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Compute exact log q(theta_std | cond), shape (B,)."""
        ctx = self.context_net(cond)
        z = theta_std
        total_logdet = torch.zeros(theta_std.shape[:-1], dtype=theta_std.dtype, device=theta_std.device)
        for transform in self.transforms:
            z, ld = transform.forward(z, ctx)
            total_logdet = total_logdet + ld
        if self.uniform_base:
            in_bounds = (z.abs() <= 1.0 + 1e-5).all(dim=-1)
            base_logp = torch.where(
                in_bounds,
                torch.full_like(total_logdet, -math.log(4.0)),
                torch.full_like(total_logdet, -1e6),
            )
        else:
            base_logp = -0.5 * (z.pow(2).sum(dim=-1) + 2.0 * math.log(2.0 * math.pi))
        return base_logp + total_logdet

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Draw samples in standardized theta space, shape (B, num_samples, 2)."""
        batch_size = cond.shape[0]
        ctx = self.context_net(cond)
        ctx_rep = ctx.unsqueeze(1).expand(batch_size, num_samples, -1)
        if self.uniform_base:
            z = torch.rand(batch_size, num_samples, 2, dtype=cond.dtype, device=cond.device) * 2.0 - 1.0
        else:
            z = torch.randn(batch_size, num_samples, 2, dtype=cond.dtype, device=cond.device)
        x = z
        for transform in reversed(self.transforms):
            x, _ = transform.inverse(x, ctx_rep)
        return x


class RationalQuadraticTransform1D(nn.Module):
    """1D rational-quadratic spline whose parameters come from a residual MLP of the context only."""

    def __init__(self, context_dim: int, hidden_dim: int, num_blocks: int, num_bins: int, tail_bound: float,
                 free_boundary_derivatives: bool = False) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.tail_bound = tail_bound
        out_dim = 3 * num_bins + 1 if free_boundary_derivatives else 3 * num_bins - 1
        self.in_proj = nn.Sequential(nn.Linear(context_dim, hidden_dim), nn.SiLU())
        self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out_proj.bias)

    def _transform(self, x: torch.Tensor, context: torch.Tensor, inverse: bool) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(context)
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(F.silu(h))
        k = self.num_bins
        return _rational_quadratic_spline(x, raw[..., :k], raw[..., k : 2 * k], raw[..., 2 * k :],
                                          inverse=inverse, tail_bound=self.tail_bound)


class ConditionalSplineFlow1D(nn.Module):
    """1D conditional flow over a scalar (mu only): ``theta_dims = 1`` ablation (no kappa_lambda in theta).

    Same interface as ``ConditionalSplineFlow2D`` with theta_std of shape (..., 1).
    """

    def __init__(self, cond_in_dim: int, cfg: ModelConfig, uniform_base: bool = False) -> None:
        super().__init__()
        self.uniform_base = bool(uniform_base)
        tail_bound = 1.0 if self.uniform_base else cfg.flow_tail_bound
        self.context_net = nn.Sequential(
            nn.Linear(cond_in_dim, cfg.context_hidden_dim), nn.SiLU(),
            nn.Linear(cfg.context_hidden_dim, cfg.context_hidden_dim), nn.SiLU(),
        )
        self.transforms = nn.ModuleList([
            RationalQuadraticTransform1D(cfg.context_hidden_dim, cfg.flow_hidden_dim, cfg.flow_num_blocks,
                                         cfg.flow_num_bins, tail_bound, free_boundary_derivatives=self.uniform_base)
            for _ in range(cfg.flow_num_transforms)
        ])

    def log_prob(self, theta_std: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        ctx = self.context_net(cond)
        z = theta_std[..., 0]
        total = torch.zeros_like(z)
        for t in self.transforms:
            z, ld = t._transform(z, ctx, inverse=False)
            total = total + ld
        if self.uniform_base:
            base = torch.where((z.abs() <= 1.0 + 1e-5), torch.full_like(total, -math.log(2.0)), torch.full_like(total, -1e6))
        else:
            base = -0.5 * (z.pow(2) + math.log(2.0 * math.pi))
        return base + total

    @torch.no_grad()
    def sample(self, num_samples: int, cond: torch.Tensor) -> torch.Tensor:
        b = cond.shape[0]
        ctx = self.context_net(cond).unsqueeze(1).expand(b, num_samples, -1)
        if self.uniform_base:
            x = torch.rand(b, num_samples, dtype=cond.dtype, device=cond.device) * 2.0 - 1.0
        else:
            x = torch.randn(b, num_samples, dtype=cond.dtype, device=cond.device)
        for t in reversed(self.transforms):
            x, _ = t._transform(x, ctx, inverse=True)
        return x.unsqueeze(-1)


def make_flow_head(cond_in_dim: int, cfg: ModelConfig, uniform_base: bool = False) -> nn.Module:
    """Flow head for ``cfg.theta_dims`` (2: mu and kappa_lambda; 1: mu only)."""
    if cfg.theta_dims == 1:
        return ConditionalSplineFlow1D(cond_in_dim, cfg, uniform_base=uniform_base)
    return ConditionalSplineFlow2D(cond_in_dim, cfg, uniform_base=uniform_base)


class PairsModel(nn.Module):
    """Complete PAIRS model combining per-event embedder, mean-pool aggregator, and NF head."""

    def __init__(
        self,
        jet_feat_dim: int,
        evt_feat_dim: int,
        theta_mean: torch.Tensor,
        theta_std: torch.Tensor,
        cfg: ModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.jet_feat_dim = jet_feat_dim
        self.evt_feat_dim = evt_feat_dim

        self.embedder = PerEventEmbedder(jet_feat_dim, evt_feat_dim, cfg)
        self.flow_head = make_flow_head(cfg.embed_dim + 1, cfg)

        self.register_buffer("theta_mean", theta_mean.clone().float())
        self.register_buffer("theta_std", theta_std.clone().float())
        log_std_sum = torch.log(theta_std.float()[: cfg.theta_dims]).sum()
        self.register_buffer("log_theta_std_sum", log_std_sum)

        # Conditioning standardization stats (identity for Stage 1; fitted for Stage 3)
        self.register_buffer("tbar_mean", torch.zeros(cfg.embed_dim, dtype=torch.float32))
        self.register_buffer("tbar_std", torch.ones(cfg.embed_dim, dtype=torch.float32))
        self.register_buffer("logn_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("logn_std", torch.ones(1, dtype=torch.float32))
        self.register_buffer("logit_mu_enabled", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("mu_bounds", torch.tensor([0.0, 10.0], dtype=torch.float32))
        # Stage 3 training-prior tilt (frac, scale); frac = 0 means the head was trained under the target prior.
        self.register_buffer("mu_tilt", torch.tensor([0.0, 1.5], dtype=torch.float32))
        self.n_encoding_mode: str = "linear"
        self.stage1_n_max: float = 2.0

    def reset_flow_head(self, uniform_base: bool = False) -> None:
        """Re-initialize the conditional normalizing flow head (used before Stage 3)."""
        device = self.theta_mean.device
        self.flow_head = make_flow_head(self.cfg.embed_dim + 1, self.cfg, uniform_base=uniform_base).to(device)

    def set_theta_stats(
        self,
        theta_mean: torch.Tensor,
        theta_std: torch.Tensor,
        logit_mu: bool = False,
        mu_min: float = 0.0,
        mu_max: float = 10.0,
    ) -> None:
        """Update target standardization mean/std and optional logit transform on mu_HH."""
        self.logit_mu_enabled.fill_(bool(logit_mu))
        self.mu_bounds[0] = float(mu_min)
        self.mu_bounds[1] = float(mu_max)
        self.theta_mean.copy_(theta_mean.to(self.theta_mean.device).float())
        self.theta_std.copy_(theta_std.to(self.theta_std.device).float())
        self.log_theta_std_sum.copy_(torch.log(self.theta_std[: self.cfg.theta_dims]).sum())

    def configure_stage1(self, n_max: float = 2.0) -> None:
        """Stage 1 conditioning: N_enc = N / n_max, identity T_bar / log N standardisation."""
        self.n_encoding_mode = "linear"
        self.stage1_n_max = float(n_max)
        self.tbar_mean.zero_()
        self.tbar_std.fill_(1.0)
        self.logn_mean.zero_()
        self.logn_std.fill_(1.0)

    def configure_stage3(
        self,
        tbar_mean: torch.Tensor,
        tbar_std: torch.Tensor,
        logn_mean: torch.Tensor,
        logn_std: torch.Tensor,
    ) -> None:
        """Stage 3 conditioning: standardise T_bar (per-dim) and log(N + 1) with the given train statistics."""
        self.n_encoding_mode = "standardized_log"
        self.tbar_mean.copy_(tbar_mean.to(self.tbar_mean.device))
        self.tbar_std.copy_(tbar_std.clamp(min=1e-6).to(self.tbar_std.device))
        self.logn_mean.copy_(logn_mean.reshape(1).to(self.logn_mean.device))
        self.logn_std.copy_(logn_std.clamp(min=1e-6).reshape(1).to(self.logn_std.device))

    def encode_n(self, counts: torch.Tensor) -> torch.Tensor:
        """Non-learnable scalar encoding of set size N, shape (B, 1)."""
        c_f = counts.float().unsqueeze(-1)
        if self.n_encoding_mode == "linear":
            return c_f / self.stage1_n_max
        if self.n_encoding_mode == "standardized_log":
            return (torch.log(c_f + 1.0) - self.logn_mean) / self.logn_std
        raise ValueError(f"Unknown n_encoding_mode: {self.n_encoding_mode}")

    def build_context(self, t_bar: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """Flow-head conditioning vector [standardised T_bar, N_enc], shape (B, l + 1)."""
        t_norm = (t_bar - self.tbar_mean) / self.tbar_std
        n_enc = self.encode_n(counts)
        return torch.cat([t_norm, n_enc], dim=-1)

    def aggregate_sets(
        self,
        jet_feats: torch.Tensor,
        jet_mask: torch.Tensor,
        evt_feats: torch.Tensor,
        evt_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute masked mean-pool embedding T_omega(X_N) and event count N.

        Args:
            jet_feats: (B, N_max, J, F_jet); jet_mask: (B, N_max, J); evt_feats: (B, N_max, F_evt);
            evt_mask: (B, N_max) bool, True for real (non-padding) events.

        The embedder is evaluated at fixed shape on all B x N_max slots (no boolean-mask gather, so no
        host sync / dynamic shapes); padded slots are zeroed with ``torch.where`` (not a multiply, so a
        non-finite padded embedding can never leak) before the sum. Exact because the embedder has no
        cross-event interaction (attention is over the jets of one event only). Returns
        ``(T_bar (B, l), N (B,))``; T_bar is zero for N = 0.
        """
        batch_size, max_n = evt_mask.shape
        counts = evt_mask.sum(dim=1)
        emb = self.embedder(
            jet_feats.reshape(-1, jet_feats.shape[2], jet_feats.shape[3]),
            jet_mask.reshape(-1, jet_mask.shape[2]),
            evt_feats.reshape(-1, evt_feats.shape[2]),
        ).view(batch_size, max_n, self.cfg.embed_dim)
        emb = torch.where(evt_mask.unsqueeze(-1), emb, torch.zeros((), dtype=emb.dtype, device=emb.device))
        t_bar = emb.sum(dim=1) / counts.clamp(min=1).unsqueeze(-1).to(emb.dtype)
        return t_bar, counts

    def standardize_theta(self, theta_phys: torch.Tensor) -> torch.Tensor:
        """Physical (mu, kl) -> flow coordinates (optionally logit(mu) first), shape (..., 2)."""
        if bool(self.logit_mu_enabled.item()):
            w = (self.mu_bounds[1] - self.mu_bounds[0]).clamp(min=1e-6)
            u = ((theta_phys[..., 0] - self.mu_bounds[0]) / w).clamp(1e-4, 1.0 - 1e-4)
            y0 = torch.log(u) - torch.log1p(-u)
            z0 = (y0 - self.theta_mean[0]) / self.theta_std[0]
            if self.cfg.theta_dims == 1:
                return z0.unsqueeze(-1)
            z1 = (theta_phys[..., 1] - self.theta_mean[1]) / self.theta_std[1]
            return torch.stack([z0, z1], dim=-1)
        if self.cfg.theta_dims == 1:
            return ((theta_phys[..., 0] - self.theta_mean[0]) / self.theta_std[0]).unsqueeze(-1)
        return (theta_phys - self.theta_mean) / self.theta_std

    def unstandardize_theta(self, theta_std: torch.Tensor) -> torch.Tensor:
        """Inverse of ``standardize_theta``."""
        if bool(self.logit_mu_enabled.item()):
            w = (self.mu_bounds[1] - self.mu_bounds[0]).clamp(min=1e-6)
            y0 = theta_std[..., 0] * self.theta_std[0] + self.theta_mean[0]
            mu = self.mu_bounds[0] + w * torch.sigmoid(y0)
            kl = (theta_std[..., 1] * self.theta_std[1] + self.theta_mean[1]) if self.cfg.theta_dims == 2 \
                else torch.full_like(mu, 0.0) + self.theta_mean[1]
            return torch.stack([mu, kl], dim=-1)
        if self.cfg.theta_dims == 1:
            mu = theta_std[..., 0] * self.theta_std[0] + self.theta_mean[0]
            return torch.stack([mu, torch.zeros_like(mu) + self.theta_mean[1]], dim=-1)
        return theta_std * self.theta_std + self.theta_mean

    def log_prob_from_aggregates(
        self,
        theta_phys: torch.Tensor,
        t_bar: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Exact log q(theta | T_bar, N) in physical parameter units (Jacobian included)."""
        ctx = self.build_context(t_bar, counts)
        return self.log_prob_theta(theta_phys, ctx)

    def set_mu_tilt(self, frac: float, scale: float, mu_min: float, mu_max: float) -> None:
        """Record the Stage 3 training-prior tilt (``TiltedMuPrior``) and the target mu range."""
        self.mu_tilt.copy_(torch.tensor([float(frac), float(scale)]))
        self.mu_bounds.copy_(torch.tensor([float(mu_min), float(mu_max)]))

    @property
    def is_mu_tilted(self) -> bool:
        return float(self.mu_tilt[0].item()) > 0.0

    def log_mu_tilt_weight(self, theta_phys: torch.Tensor) -> torch.Tensor:
        """log pi_target(theta) - log pi_train(theta), shape theta_phys.shape[:-1] (zero when untilted)."""
        mu = theta_phys[..., 0]
        if not self.is_mu_tilted:
            return torch.zeros_like(mu)
        lo, hi = float(self.mu_bounds[0].item()), float(self.mu_bounds[1].item())
        return mu_tilt_log_weight(mu, lo, hi, float(self.mu_tilt[0].item()), float(self.mu_tilt[1].item()))

    def log_prob_theta(self, theta_phys: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """log posterior under the target prior, in physical units (all Jacobians included).

        Exact when the head was trained under the target prior. With a training-prior tilt this is
        log q_train + log(pi_target / pi_train), i.e. the target posterior up to a per-context constant
        (fine for ratios, q0, HPD ranks and grid-normalised quantities; ``sample_from_aggregates``
        with ``return_log_z=True`` gives the constant).

        theta_phys: (..., 2); ctx broadcastable to theta_phys.shape[:-1] + (ctx_dim,).
        """
        lp = self.log_prob_theta_train(theta_phys, ctx)
        if self.is_mu_tilted:
            lp = lp + self.log_mu_tilt_weight(theta_phys)
        return lp

    def log_prob_theta_train(self, theta_phys: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """log q(theta | ctx) of the flow itself (the posterior under the training prior)."""
        theta_std = self.standardize_theta(theta_phys)
        logp_std = self.flow_head.log_prob(theta_std, ctx)
        if bool(self.logit_mu_enabled.item()):
            w = (self.mu_bounds[1] - self.mu_bounds[0]).clamp(min=1e-6)
            u = ((theta_phys[..., 0] - self.mu_bounds[0]) / w).clamp(1e-4, 1.0 - 1e-4)
            log_jac_logit = -torch.log(w) - torch.log(u) - torch.log1p(-u)
            return logp_std + log_jac_logit - self.log_theta_std_sum
        return logp_std - self.log_theta_std_sum

    def nll_from_aggregates(
        self,
        theta_phys: torch.Tensor,
        t_bar: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Per-set negative log-density of the flow (training objective) in physical units, shape (B,)."""
        return -self.log_prob_theta_train(theta_phys, self.build_context(t_bar, counts))

    def nll_from_sets(
        self,
        theta_phys: torch.Tensor,
        jet_feats: torch.Tensor,
        jet_mask: torch.Tensor,
        evt_feats: torch.Tensor,
        evt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Embed + mean-pool raw sets (see ``aggregate_sets`` for shapes) and return the per-set NLL (B,)."""
        t_bar, counts = self.aggregate_sets(jet_feats, jet_mask, evt_feats, evt_mask)
        return self.nll_from_aggregates(theta_phys, t_bar, counts)

    @torch.no_grad()
    def sample_from_aggregates(
        self,
        t_bar: torch.Tensor,
        counts: torch.Tensor,
        num_samples: int,
        return_log_z: bool = False,
        oversample: int = 4,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Draw target-posterior samples in physical units, shape (B, num_samples, 2).

        With a training-prior tilt, draws ``oversample * num_samples`` flow samples per set and
        resamples them with weights pi_target / pi_train (bounded by 1 / (1 - frac)). With
        ``return_log_z`` also returns log Z (B,), the log mean weight, so that
        ``log_prob_theta - log Z`` is the normalised target log-density (0 when untilted).
        """
        ctx = self.build_context(t_bar, counts)
        if not self.is_mu_tilted:
            samples = self.unstandardize_theta(self.flow_head.sample(num_samples=num_samples, cond=ctx))
            if return_log_z:
                return samples, torch.zeros(samples.shape[0], device=samples.device)
            return samples
        n_raw = oversample * num_samples
        raw = self.unstandardize_theta(self.flow_head.sample(num_samples=n_raw, cond=ctx))  # (B, n_raw, 2)
        logw = self.log_mu_tilt_weight(raw)
        log_z = torch.logsumexp(logw, dim=1) - math.log(n_raw)
        idx = torch.multinomial(torch.softmax(logw, dim=1), num_samples, replacement=True)
        samples = torch.gather(raw, 1, idx.unsqueeze(-1).expand(-1, -1, 2))
        if return_log_z:
            return samples, log_z
        return samples
