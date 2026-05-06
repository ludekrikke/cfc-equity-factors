"""
loss.py
───────
Hybrid ranking + turnover-penalty loss for equity factor models.

Motivation
──────────
Standard MSE treats every (stock, month) sample as independent.  That
works well for maximising predictive accuracy of individual scores, but
it ignores a real-world constraint: every change in a stock's predicted
rank triggers portfolio turnover, which triggers transaction costs.

A model trained purely on MSE will generate whatever predicted ranks
minimise squared errors, with no regard for whether those ranks are
stable from one month to the next.  The CfC's higher expressivity leads
to more volatile predictions → more turnover → more TC drag (58% vs 26%
for LSTM in the base experiment).

The hybrid loss adds a temporal regularisation term:

    L = (1 − α) · RankingLoss(pred_T, target_T)
        + α    · TurnoverPenalty(pred_T, pred_{T-1})

where:
  • RankingLoss   = −Spearman(pred, target) approximated differentiably
                   via the Pearson correlation of soft ranks
  • TurnoverPenalty = mean squared soft-rank change between consecutive
                     months for stocks present in both cross-sections
  • α (alpha)      = weight on turnover term (default 0.3)

Soft-rank implementation
────────────────────────
We use the pairwise sigmoid approximation:

    softrank_i(x) = Σ_j  σ( (x_i − x_j) / τ )

where σ is the logistic sigmoid and τ (temperature) controls sharpness.
This is O(n²) in the cross-section size but negligible for n ≈ 400.

Properties:
  • Fully differentiable — gradients flow through the ranking operation
  • No external packages (no torchsort dependency)
  • Monotone with respect to x — a higher prediction → higher soft rank
  • Soft ranks lie in [0, n]; we normalise to [0, 1] for scale invariance

Why normalise ranks to [0, 1]?
  Turnover penalty compares soft ranks across months.  Without
  normalisation, a cross-section with n=450 stocks would produce larger
  rank values than one with n=380, making the penalty non-stationary.
  Dividing by n makes the penalty independent of universe size.

Usage
─────
    from training.loss import HybridRankingLoss

    loss_fn = HybridRankingLoss(alpha=0.3, temperature=1.0)

    # During training — first date of an epoch (no prior predictions):
    loss, info = loss_fn(pred, target)

    # Subsequent dates — prior month's predictions available:
    loss, info = loss_fn(pred, target, pred_prev=prev_tensor)

    # info: dict with keys 'ranking_loss', 'turnover_penalty', 'total_loss'
"""

from __future__ import annotations

import torch
import torch.nn as nn


class HybridRankingLoss(nn.Module):
    """
    Differentiable ranking loss + soft-rank turnover penalty.

    Parameters
    ──────────
    alpha       : float in [0, 1]
                  Weight on the turnover penalty.
                  0.0 = pure ranking loss (no turnover regularisation)
                  1.0 = pure turnover penalty (ignores target IC entirely)
                  Recommended range: 0.1 – 0.5  (default 0.3)
    temperature : float > 0
                  Soft-rank sigmoid temperature.  Lower = sharper ranking,
                  higher = smoother (less saturated) gradients.
                  Default 1.0 works well for z-scored cross-sectional
                  predictions where |x_i − x_j| is typically O(1).
    min_common  : int
                  Minimum number of stocks required to have previous-month
                  predictions before the turnover penalty is activated.
                  Default 10 — below this, only the ranking loss is used.
    """

    def __init__(
        self,
        alpha:       float = 0.3,
        temperature: float = 1.0,
        min_common:  int   = 10,
    ) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        self.alpha       = alpha
        self.temperature = temperature
        self.min_common  = min_common

    # ─────────────────────────────────────────────────────────────────────────
    # Core primitives
    # ─────────────────────────────────────────────────────────────────────────

    def soft_rank(self, x: torch.Tensor) -> torch.Tensor:
        """
        Differentiable rank approximation via pairwise sigmoid.

        Parameters
        ──────────
        x : (n,)  — 1-D prediction vector for one cross-section

        Returns
        ───────
        (n,)  — soft ranks in (0, n), normalised to (0, 1) by dividing by n
        """
        # diff[i, j] = (x_i − x_j) / temperature
        diff  = (x.unsqueeze(0) - x.unsqueeze(1)) / self.temperature  # (n, n)
        ranks = torch.sigmoid(diff).sum(dim=1)                         # (n,)
        return ranks / x.shape[0]                                      # → (0, 1)

    def ranking_loss(
        self,
        pred:   torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Negative approximate Spearman correlation.

        Computed as the negative Pearson correlation between the soft ranks
        of predictions and the soft ranks of targets.  Minimising this is
        equivalent to maximising the IC.

        Parameters
        ──────────
        pred   : (n,)
        target : (n,)

        Returns
        ───────
        scalar tensor in approximately [−1, 1]; lower is better.
        """
        r_pred = self.soft_rank(pred)    # (n,)
        r_targ = self.soft_rank(target)  # (n,)

        r_pred_c = r_pred - r_pred.mean()
        r_targ_c = r_targ - r_targ.mean()

        num   = (r_pred_c * r_targ_c).sum()
        denom = (r_pred_c.norm() * r_targ_c.norm()).clamp(min=1e-8)

        return -(num / denom)   # negate → minimise = maximise Spearman

    def turnover_penalty(
        self,
        pred_curr: torch.Tensor,
        pred_prev: torch.Tensor,
    ) -> torch.Tensor:
        """
        Mean squared soft-rank change between consecutive months.

        Parameters
        ──────────
        pred_curr : (n,)  — current month's predictions (with grad)
        pred_prev : (n,)  — previous month's predictions (should be detached)

        Both tensors are for the SAME n stocks that appear in both months.

        Returns
        ───────
        scalar tensor ≥ 0; zero when ranks are identical across months.
        """
        ranks_curr = self.soft_rank(pred_curr)           # (n,) — with grad
        ranks_prev = self.soft_rank(pred_prev.detach())  # (n,) — no grad

        return ((ranks_curr - ranks_prev) ** 2).mean()

    # ─────────────────────────────────────────────────────────────────────────
    # Forward
    # ─────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        pred:      torch.Tensor,
        target:    torch.Tensor,
        pred_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute the hybrid loss.

        Parameters
        ──────────
        pred      : (n,)    predictions for the current cross-section
        target    : (n,)    realised z-scored returns for the same stocks
        pred_prev : (n,) or None
                    Previous month's predictions for the same n stocks,
                    already aligned so pred[i] and pred_prev[i] refer to
                    the same stock.  Must be detached (no gradient).
                    If None (first month) or fewer than min_common stocks
                    are available, only the ranking loss is used.

        Returns
        ───────
        (loss_tensor, info_dict)
          loss_tensor : scalar, the total loss to backprop
          info_dict   : {
              'ranking_loss':     float,
              'turnover_penalty': float,   (0.0 if pred_prev is None)
              'total_loss':       float,
              'n_common':         int,     (0 if pred_prev is None)
          }
        """
        rank_loss = self.ranking_loss(pred, target)

        use_turnover = (
            self.alpha > 0
            and pred_prev is not None
            and pred_prev.shape[0] >= self.min_common
        )

        if use_turnover:
            to_pen   = self.turnover_penalty(pred, pred_prev)
            total    = (1.0 - self.alpha) * rank_loss + self.alpha * to_pen
            n_common = int(pred_prev.shape[0])
        else:
            to_pen   = torch.zeros(1, device=pred.device).squeeze()
            total    = rank_loss
            n_common = 0

        return total, {
            "ranking_loss":     float(rank_loss.detach()),
            "turnover_penalty": float(to_pen.detach()),
            "total_loss":       float(total.detach()),
            "n_common":         n_common,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("HybridRankingLoss — smoke test")
    print("─" * 50)

    loss_fn = HybridRankingLoss(alpha=0.3, temperature=1.0)
    n = 400   # typical cross-section size

    # ── Test 1: perfect vs random ranking ────────────────────────────────────
    target       = torch.randn(n)
    pred_perfect = target.clone() + torch.randn(n) * 0.05
    pred_random  = torch.randn(n)

    loss_perfect, _ = loss_fn(pred_perfect, target)
    loss_random,  _ = loss_fn(pred_random,  target)

    print(f"  Ranking loss (near-perfect): {float(loss_perfect):.4f}  (should be ≈ −1)")
    print(f"  Ranking loss (random):       {float(loss_random):.4f}   (should be ≈  0)")
    assert float(loss_perfect) < float(loss_random), "Near-perfect should have lower loss"

    # ── Test 2: turnover penalty ──────────────────────────────────────────────
    pred_curr        = torch.randn(n, requires_grad=True)
    pred_prev_stable = pred_curr.detach().clone()
    pred_prev_random = torch.randn(n)

    _, info_s = loss_fn(pred_curr, target, pred_prev=pred_prev_stable)
    _, info_r = loss_fn(pred_curr, target, pred_prev=pred_prev_random)

    print(f"\n  Turnover penalty (stable prev):  {info_s['turnover_penalty']:.6f}  (≈ 0)")
    print(f"  Turnover penalty (random prev):  {info_r['turnover_penalty']:.6f}  (> 0)")
    assert info_s["turnover_penalty"] < info_r["turnover_penalty"]

    # ── Test 3: gradient flows ────────────────────────────────────────────────
    pred_g = torch.randn(n, requires_grad=True)
    loss_v, _ = loss_fn(pred_g, target, pred_prev=torch.randn(n))
    loss_v.backward()
    assert pred_g.grad is not None and not torch.isnan(pred_g.grad).any()
    print(f"\n  Gradient norm: {pred_g.grad.norm():.4f}  (should be finite and nonzero)")

    # ── Test 4: no prev (first month) ────────────────────────────────────────
    pred_g2 = torch.randn(n, requires_grad=True)
    _, info_np = loss_fn(pred_g2, target)
    assert info_np["n_common"] == 0 and info_np["turnover_penalty"] == 0.0
    print(f"\n  No prev_pred: n_common={info_np['n_common']}  "
          f"turnover_penalty={info_np['turnover_penalty']:.4f}")

    print("\n✅  loss.py smoke-test passed.")
