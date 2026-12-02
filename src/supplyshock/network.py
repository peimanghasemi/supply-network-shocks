"""Synthetic firm-level production network.

Real firm-to-firm data (VAT records, payment data) is confidential, so the network
is generated with the features that matter for shock propagation:

* firms belong to sectors, and each sector needs inputs from a few other sectors
  (a sparse input-output structure),
* firm sizes are heavy-tailed,
* buyers prefer large suppliers, so a few firms supply very many customers,
* some inputs are essential in the short run (production stops without them),
  others are not (e.g. services).

W[j, i] is the yearly value that firm j sells to firm i.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class ProductionNetwork:
    W: sp.csr_matrix              # W[j, i] = sales from supplier j to buyer i
    sector: np.ndarray            # sector of every firm
    final_demand: np.ndarray      # sales to households, exports etc.
    essential: np.ndarray         # essential[k, s] = True if sector k is an essential input for sector s
    n_sectors: int

    @property
    def n(self) -> int:
        return self.W.shape[0]

    @property
    def output(self) -> np.ndarray:
        return np.asarray(self.W.sum(axis=1)).ravel() + self.final_demand


def generate(n_firms: int = 2000, n_sectors: int = 12, inputs_per_sector: int = 4,
             essential_share: float = 0.6, min_suppliers: int = 1, max_suppliers: int = 8,
             input_share: float = 0.4, service_share: float = 0.35,
             seed: int = 1) -> ProductionNetwork:
    rng = np.random.default_rng(seed)

    # sector sizes and firm sizes (Pareto tail)
    sector = rng.choice(n_sectors, size=n_firms, p=rng.dirichlet(np.full(n_sectors, 3.0)))
    size = rng.pareto(1.3, n_firms) + 1.0

    # sector-level recipe: which sectors each sector buys from, and which of them are essential
    uses = np.zeros((n_sectors, n_sectors), bool)
    essential = np.zeros((n_sectors, n_sectors), bool)
    # Sectors are ordered from upstream (raw materials, energy) to downstream (final
    # goods, services). Essential inputs only come from further upstream, so there are
    # no closed loops of essential dependencies, as in real production; non-essential
    # inputs (services, maintenance, consulting) can come from any sector.
    service = rng.random(n_sectors) < service_share   # service sectors have no essential inputs
    service[0] = False
    for s in range(n_sectors):
        k = rng.choice([x for x in range(n_sectors) if x != s], size=inputs_per_sector, replace=False)
        uses[k, s] = True
        if service[s] or s == 0:
            continue
        up = k[k < s]
        essential[up, s] = rng.random(len(up)) < essential_share
        if len(up) and not essential[up, s].any():     # goods producers need at least one essential input
            essential[up[0], s] = True

    rows, cols, vals = [], [], []
    by_sector = [np.flatnonzero(sector == k) for k in range(n_sectors)]
    for i in range(n_firms):
        s = sector[i]
        for k in np.flatnonzero(uses[:, s]):
            pool = by_sector[k]
            if len(pool) == 0:
                continue
            # larger buyers spread a purchase over more suppliers
            m_max = min_suppliers + int(np.clip(2 * np.log1p(size[i]), 0, max_suppliers - min_suppliers))
            m = min(len(pool), int(rng.integers(min_suppliers, m_max + 1)))
            p = size[pool] / size[pool].sum()          # preferential attachment to large suppliers
            sup = rng.choice(pool, size=m, replace=False, p=p)
            share = rng.dirichlet(np.ones(m))
            spend = size[i] * input_share / inputs_per_sector * rng.uniform(0.5, 1.5)
            for j, w in zip(sup, share):
                rows.append(j); cols.append(i); vals.append(spend * w)

    W = sp.csr_matrix((vals, (rows, cols)), shape=(n_firms, n_firms))
    sales = np.asarray(W.sum(axis=1)).ravel()
    # what a firm does not sell to other firms goes to final demand (households, exports)
    final_demand = np.maximum(size - sales, 0.3 * size)
    return ProductionNetwork(W=W, sector=sector, final_demand=final_demand,
                             essential=essential, n_sectors=n_sectors)


def add_redundancy(net: ProductionNetwork, firms, shift: float = 0.3,
                   min_share: float = 0.5) -> ProductionNetwork:
    """Policy experiment: customers that depend on one of `firms` for more than
    `min_share` of an essential input move `shift` of that volume to the largest other
    supplier in the same sector. Returns a new network, the original is unchanged."""
    W = net.W.tolil(copy=True)
    out = net.output
    for k in firms:
        s = net.sector[k]
        alternatives = np.flatnonzero((net.sector == s) & (np.arange(net.n) != k))
        if len(alternatives) == 0:
            continue
        alt = alternatives[np.argsort(-out[alternatives])]
        for i in net.W[k].indices:
            if not net.essential[s, net.sector[i]]:
                continue
            col = net.W[:, i].toarray().ravel()
            total = col[net.sector == s].sum()
            if total <= 0 or col[k] / total < min_share:
                continue
            j = next((a for a in alt if a != i), None)
            if j is None:
                continue
            moved = shift * col[k]
            W[k, i] = col[k] - moved
            W[j, i] = W[j, i] + moved
    return ProductionNetwork(W=W.tocsr(), sector=net.sector, final_demand=net.final_demand,
                             essential=net.essential, n_sectors=net.n_sectors)
