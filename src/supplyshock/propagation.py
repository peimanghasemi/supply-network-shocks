"""Shock propagation and the Economic Systemic Risk Index (ESRI).

The algorithm follows the approach of Diem, Borsos, Reisch, Kertész and Thurner
(2022, Scientific Reports 12, 7719). After a shock, every firm i has a production
level h_i between 0 (no production) and 1 (normal). In each round

* downstream: a firm can only produce as much as its inputs allow. Missing
  essential inputs limit production in a Leontief way (the scarcest essential
  input decides), missing non-essential inputs reduce production linearly
  (generalized Leontief production function);
* upstream: a firm sells less when its customers buy less, while final demand
  stays unchanged;

and a firm's production level is the minimum of what it can supply and what is
demanded from it.
ESRI of firm k is the share of total output that is lost when k defaults.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .network import ProductionNetwork


class Propagator:
    """Precomputes the sector-level aggregation so that many shocks can be simulated quickly."""

    def __init__(self, net: ProductionNetwork, ne_sensitivity: float = 0.5):
        self.net = net
        W = net.W.tocsc()
        n, S = net.n, net.n_sectors
        # A[k, j] = 1 if supplier j is in sector k; P(h)[k, i] = sum_j in k  W[j, i] h_j
        self.A = sp.csr_matrix((np.ones(n), (net.sector, np.arange(n))), shape=(S, n))
        self.W = W
        self.P0 = np.asarray((self.A @ W).todense())          # baseline input of sector k into firm i
        used = self.P0 > 0
        es = net.essential[:, net.sector] & used               # essential input k for firm i
        ne = (~net.essential[:, net.sector]) & used
        self.output = net.output
        self.es = es
        # A missing non-essential input lowers production by its share of the firm's
        # output, scaled by how much of it the firm cannot do without in the short run.
        # Losing all non-essential inputs keeps production at beta_i = 1 - sum of weights.
        self.ne_weight = np.where(ne, ne_sensitivity * self.P0 / self.output[None, :], 0.0)
        self.sales_to_firms = np.asarray(W.sum(axis=1)).ravel()

    def _supply_levels(self, h: np.ndarray, W) -> np.ndarray:
        """Production level each firm can reach given its suppliers' levels (generalized Leontief).

        Inputs are compared with the original requirements P0, so a firm that found a
        new supplier after a shock gets its input back.
        """
        P = (self.A.multiply(h[None, :]).tocsr() @ W).toarray()
        ratio = np.where(self.P0 > 0, np.minimum(P / np.where(self.P0 > 0, self.P0, 1), 1.0), 1.0)
        es_level = np.where(self.es, ratio, 1.0).min(axis=0)
        ne_level = 1.0 - (self.ne_weight * (1.0 - ratio)).sum(axis=0)
        return np.minimum(es_level, ne_level)

    def run(self, shock: np.ndarray, W=None, ceiling=1.0, return_capacity: bool = False,
            max_iter: int = 200, tol: float = 1e-7):
        """shock: remaining capacity of every firm (1 = unaffected). Returns final production levels.

        Two cascades are computed. The downstream cascade gives each firm's production
        capacity when suppliers fail; a supplier that sells less only because its
        customers order less can still deliver, so demand losses do not feed back into
        supply. The upstream cascade then lets firms that produce less order less from
        their suppliers, while final demand stays fixed.

        ceiling > 1 lets firms with spare capacity produce more than before the shock
        when they win new customers (used in the agent-based recovery model).
        """
        W = self.W if W is None else W
        cap = shock.astype(float).copy()
        hd = cap.copy()
        for _ in range(max_iter):
            new = np.minimum(cap, self._supply_levels(hd, W))
            done = np.abs(new - hd).max() < tol
            hd = new
            if done:
                break
        h = hd.copy()
        for _ in range(max_iter):
            up = (W @ h + self.net.final_demand) / self.output
            # only firms that are not short of inputs can use spare capacity
            limit = np.where(hd >= 1 - 1e-9, ceiling, hd)
            new = np.minimum(limit, up)
            done = np.abs(new - h).max() < tol
            h = new
            if done:
                break
        return (hd, h) if return_capacity else h

    def loss(self, h: np.ndarray) -> float:
        return float((self.output * (1 - h)).sum() / self.output.sum())

    def esri(self, firms: np.ndarray | None = None) -> np.ndarray:
        """ESRI for the given firms (all firms by default)."""
        firms = np.arange(self.net.n) if firms is None else np.asarray(firms)
        out = np.empty(len(firms))
        for m, k in enumerate(firms):
            shock = np.ones(self.net.n)
            shock[k] = 0.0
            out[m] = self.loss(self.run(shock))
        return out


def sector_level_esri(net: ProductionNetwork, firms: np.ndarray) -> np.ndarray:
    """Estimate of the same firm defaults using only sector-level (input-output) data.

    A firm's default is treated as a proportional loss of its sector, which spreads
    evenly over all firms in the sector. This is what aggregate input-output data
    allows, and it ignores who supplies whom.
    """
    prop = Propagator(net)
    out = prop.output
    sector_out = np.bincount(net.sector, weights=out, minlength=net.n_sectors)
    res = np.empty(len(firms))
    for m, k in enumerate(firms):
        s = net.sector[k]
        shock = np.ones(net.n)
        shock[net.sector == s] = 1.0 - out[k] / sector_out[s]
        res[m] = prop.loss(prop.run(shock))
    return res
