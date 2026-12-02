"""Agent-based recovery after a firm default (Mesa).

The ESRI calculation is a short-run picture: nobody reacts. In reality firms that
lose a supplier search for a new one, and suppliers with spare capacity take over
part of the lost volume (supply network rewiring). Here every firm is a Mesa agent.
Each week a firm that is short of an input looks, with some probability, for a
replacement in the same sector among firms that are still running and have spare
capacity. The production levels of the whole economy are then recomputed with the
propagation model, so the recovery of one firm helps its customers and suppliers.
"""
from __future__ import annotations

import mesa
import numpy as np

from .network import ProductionNetwork
from .propagation import Propagator


class Firm(mesa.Agent):
    def __init__(self, model: "SupplyNetworkModel", idx: int):
        super().__init__(model)
        self.idx = idx
        self.sector = model.net.sector[idx]
        self.taken = 0.0                      # new orders accepted in the current week

    def available(self) -> float:
        """Capacity a supplier can still offer: spare capacity plus volume freed by lost customers."""
        m = self.model
        j = self.idx
        return (m.ceiling - m.h[j]) * m.prop.output[j] - self.taken

    def step(self) -> None:
        m = self.model
        i = self.idx
        if m.h[i] == 0.0 or m.rng.random() > m.search_prob:
            return
        need = m.missing_inputs(i)
        for k, amount in need.items():
            # candidates: running firms in sector k with spare capacity, larger ones are easier to find
            cand = [f for f in m.by_sector[k] if f.idx != i and m.hd[f.idx] > 0.99]
            free = np.array([max(f.available(), 0.0) for f in cand])
            if free.sum() <= 1e-9:
                continue
            supplier = cand[m.rng.choice(len(cand), p=free / free.sum())]
            take = min(amount, free[cand.index(supplier)])
            m.W[supplier.idx, i] += take
            supplier.taken += take
            m.new_links += 1


class SupplyNetworkModel(mesa.Model):
    def __init__(self, net: ProductionNetwork, defaulted: list[int], search_prob: float = 0.3,
                 spare_capacity: float = 0.1, rewiring: bool = True, seed: int | None = None):
        super().__init__(rng=seed)
        self.net = net
        self.prop = Propagator(net)
        self.W = net.W.tolil(copy=True)
        self.search_prob = search_prob if rewiring else 0.0
        self.rng = np.random.default_rng(seed)
        self.shock = np.ones(net.n)
        self.shock[defaulted] = 0.0
        for j in defaulted:                    # a defaulted firm delivers nothing
            self.W[j, :] = 0.0
        self.new_links = 0
        self.ceiling = 1.0 + spare_capacity
        self.by_sector = {k: [] for k in range(net.n_sectors)}
        for i in range(net.n):
            self.by_sector[net.sector[i]].append(Firm(self, i))
        self._recompute()
        self.datacollector = mesa.DataCollector(model_reporters={
            "output_loss": lambda m: m.prop.loss(m.h),
            "new_links": lambda m: m.new_links,
        })
        self.datacollector.collect(self)

    def missing_inputs(self, i: int) -> dict[int, float]:
        """Value of each input sector that firm i is short of compared with before the shock."""
        col = self.W.getcol(i).toarray().ravel() * self.h
        have = np.bincount(self.net.sector, weights=col, minlength=self.net.n_sectors)
        gap = self.prop.P0[:, i] - have
        return {k: g for k, g in enumerate(gap) if g > 1e-9 and self.prop.P0[k, i] > 0}

    def _recompute(self) -> None:
        self.hd, self.h = self.prop.run(self.shock, W=self.W.tocsr(), ceiling=self.ceiling,
                                        return_capacity=True)

    def step(self) -> None:
        for f in self.agents:
            f.taken = 0.0
        self.agents.shuffle_do("step")
        self._recompute()
        self.datacollector.collect(self)
