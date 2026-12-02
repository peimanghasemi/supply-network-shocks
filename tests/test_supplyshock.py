import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from supplyshock import abm, network, propagation  # noqa: E402


def chain():
    """Three firms in a line: 0 -> 1 -> 2, essential inputs, sectors 0, 1, 2."""
    W = sp.csr_matrix(np.array([[0, 4.0, 0], [0, 0, 4.0], [0, 0, 0]]))
    essential = np.zeros((3, 3), bool)
    essential[0, 1] = essential[1, 2] = True
    return network.ProductionNetwork(W=W, sector=np.array([0, 1, 2]),
                                     final_demand=np.array([1.0, 1.0, 10.0]),
                                     essential=essential, n_sectors=3)


def test_no_shock_no_loss():
    net = network.generate(n_firms=300, seed=2)
    prop = propagation.Propagator(net)
    h = prop.run(np.ones(net.n))
    assert np.allclose(h, 1.0)
    assert abs(prop.loss(h)) < 1e-9


def test_essential_input_stops_downstream_production():
    prop = propagation.Propagator(chain())
    h = prop.run(np.array([0.0, 1.0, 1.0]))
    assert np.allclose(h, 0.0)


def test_customer_default_only_reduces_demand_upstream():
    net = chain()
    prop = propagation.Propagator(net)
    h = prop.run(np.array([1.0, 1.0, 0.0]))
    # firm 1 loses the sales to firm 2 but keeps its final demand
    assert np.isclose(h[1], 1.0 / 5.0)
    assert h[0] < 1.0


def test_esri_between_own_size_and_one():
    net = network.generate(n_firms=300, seed=3)
    prop = propagation.Propagator(net)
    share = prop.output / prop.output.sum()
    e = prop.esri(np.arange(20))
    assert np.all(e >= share[:20] - 1e-9) and np.all(e <= 1 + 1e-9)


def test_redundancy_keeps_total_purchases():
    net = network.generate(n_firms=300, seed=4)
    prop = propagation.Propagator(net)
    top = np.argsort(-prop.esri())[:3]
    red = network.add_redundancy(net, top)
    assert np.allclose(red.W.sum(axis=0), net.W.sum(axis=0))


def test_rewiring_reduces_loss():
    net = network.generate(n_firms=300, seed=5)
    prop = propagation.Propagator(net)
    k = int(np.argmax(prop.esri()))
    static = abm.SupplyNetworkModel(net, [k], rewiring=False, seed=0)
    adapt = abm.SupplyNetworkModel(net, [k], rewiring=True, search_prob=0.5, seed=0)
    for _ in range(6):
        static.step()
        adapt.step()
    assert adapt.prop.loss(adapt.h) < static.prop.loss(static.h)
