"""Dense reconstruction: ridge regression token -> pixels, fit exactly from streamed
sufficient statistics (X^T X, X^T Y), so no activations are ever stored."""

import torch
from torch import Tensor


class Ridge:
    """One site's probe. Memory: (d+1)^2 float64, i.e. 134 MB at d=4096."""

    def __init__(self, d_in: int, d_out: int, lambdas: tuple[float, ...], device):
        self.lambdas = lambdas
        self.xtx = torch.zeros(d_in + 1, d_in + 1, dtype=torch.float64, device=device)
        self.xty = torch.zeros(d_in + 1, d_out, dtype=torch.float64, device=device)
        self.n = 0
        self._y_mean: Tensor | None = None
        self.W: Tensor | None = None  # [L, d+1, d_out] float32 after solve()
        self.val_sse = torch.zeros(len(lambdas), dtype=torch.float64, device=device)
        self.best = 0

    @staticmethod
    def _bias(x: Tensor, dtype) -> Tensor:
        return torch.cat([x.to(dtype), x.new_ones(x.shape[0], 1, dtype=dtype)], 1)

    def update(self, x: Tensor, y: Tensor, w: Tensor | None = None) -> None:
        """w [n]: optional per-row weights (weighted least squares)."""
        x = self._bias(x, torch.float64)
        xw = x if w is None else x * w.double()[:, None]
        self.xtx += xw.T @ x
        self.xty += xw.T @ y.double()
        self.n += x.shape[0]

    @property
    def y_mean(self) -> Tensor:
        if self._y_mean is not None:
            return self._y_mean
        return (self.xty[-1] / max(self.n, 1)).float()

    def restore(self, W: Tensor, y_mean: Tensor) -> None:
        self.W, self.xtx, self._y_mean = W, None, y_mean.float()

    def solve(self) -> None:
        """Fit one W per lambda. lambda is relative to the mean feature second moment;
        the bias is not penalized. Frees the statistics."""
        d = self.xtx.shape[0] - 1
        scale = self.xtx.diagonal()[:d].mean().clamp(min=1e-12)  # all-zero features (ablated site) stay solvable
        reg = torch.ones(d + 1, dtype=torch.float64, device=self.xtx.device)
        reg[-1] = 0
        self.W = torch.stack(
            [torch.linalg.solve(self.xtx + torch.diag(reg * lam * scale), self.xty).float() for lam in self.lambdas]
        )
        self.xtx = None

    def val_update(self, x: Tensor, y: Tensor) -> None:
        pred = torch.einsum("nd,ldo->lno", self._bias(x, torch.float32), self.W)
        self.val_sse += ((pred - y.float()) ** 2).sum((1, 2)).double()

    def select(self) -> None:
        self.best = int(self.val_sse.argmin())

    def predict(self, x: Tensor) -> Tensor:
        return self._bias(x, torch.float32) @ self.W[self.best]
