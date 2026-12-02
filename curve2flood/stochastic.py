"""Stochastic flood maps: one flow event mapped many times, its flows perturbed, and each cell flooded in the
percentage of the simulations that flood it.

A flood map's largest uncertainties are in the flow and in the rating curves
that turn it into a water surface: the flow of a modelled event may be off by 
tens of percent, and ARC's rating curves rest on a
Manning's n, a slope and a channel shape that are themselves estimates.  Both
enter a rating curve the same way.  A wide channel carries
``Q = B h^(5/3) S^(1/2) / n``, so its depth goes as ``(n Q / S^(1/2))^(3/5)``:
a conveyance off by a factor raises the water as a flow off by that factor
does.  So each simulation multiplies each reach's flow, and reads the water
surface off the reach's own rating curves at that flow: a deep, narrow valley's 
water rises more than a wide floodplain's for the same error.

Reach ``r``'s flow in simulation ``s`` is its flow in the flow file times

    exp(Stochastic_Flow_Sigma * z[s] + Stochastic_Reach_Sigma * z[r, s])

a log-normal error, whose median is the flow file's flow:

- ``z[s]``, the flow's error, is the same for every reach of a simulation.
  The flows of one event are wrong together (one storm, one hydrological
  model), and a reach's flow is the sum of the flows above it: a shared factor
  keeps them so at every junction.
- ``z[r, s]``, the error of the reach's rating curves (its conveyance), is
  drawn for each reach on its own.

Each is a Latin hypercube sample (McKay et al. 1979): the standard normal's
quantiles at the middles of ``Stochastic_Simulations`` equally likely strata,
each used once, ``z[s]`` in order and each reach's ``z[r, s]`` in an order of
its own.  So every simulation's flows are as likely as each other's, the
tails are sampled however few the simulations, and with
``Stochastic_Reach_Sigma`` 0 and an odd number of simulations the middle one
is the deterministic map.  A reach's order is drawn from ``Stochastic_Seed``
and its own id, not from its place in the flow file: a reach crossing two
tiles' runs has the same flows in both.

The flood raster is each cell's percentage of the simulations that flood it,
rounded down, but at least 1 in a cell any simulation floods: 100 where
every simulation floods, 0 where none does.  The depth, WSE and velocity
rasters are the largest of the simulations', as they are of the flow events
of a deterministic run with several.
"""
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numba import njit, prange

# splitmix64's constants (Steele et al. 2014)
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX_2 = np.uint64(0x94D049BB133111EB)


def normal_quantiles(n: int) -> np.ndarray:
    """The standard normal's quantiles at the middles of ``n`` equally likely strata, ``(i + 0.5) / n``, ascending:
    a Latin hypercube sample of one variable, with its median in the middle (float64)."""
    distribution = NormalDist()
    return np.array([distribution.inv_cdf((i + 0.5) / n) for i in range(n)])


def _splitmix64(values: np.ndarray) -> np.ndarray:
    """splitmix64's mix of each uint64, an array's: a different, evenly spread number for each."""
    with np.errstate(over="ignore"):
        values = values + _GOLDEN
        values = (values ^ (values >> np.uint64(30))) * _MIX_1
        values = (values ^ (values >> np.uint64(27))) * _MIX_2
    return values ^ (values >> np.uint64(31))


def reach_strata(reach_ids: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Each reach's stratum in each of ``n`` simulations, ``(reaches, n)``: a permutation of ``0 .. n - 1`` a
    reach, drawn from ``seed`` and the reach's id alone, so the same in every run with that reach."""
    ids = np.asarray(reach_ids, dtype=np.int64).reshape(-1, 1).view(np.uint64)
    seed_key = _splitmix64(np.array([seed % (1 << 64)], dtype=np.uint64))
    keys = _splitmix64(_splitmix64(seed_key ^ ids) ^ np.arange(n, dtype=np.uint64)[None, :])
    strata = np.empty((ids.shape[0], n), dtype=np.int64)
    np.put_along_axis(strata, np.argsort(keys, axis=1, kind="stable"), np.arange(n)[None, :], axis=1)
    return strata


def flow_multipliers(reach_ids: np.ndarray, n: int, flow_sigma: float, reach_sigma: float, seed: int) -> np.ndarray:
    """What each reach's flow is multiplied by in each of ``n`` simulations, ``(reaches, n)`` float64 (see the
    module's doc): ``exp(flow_sigma * z[s] + reach_sigma * z[r, s])``."""
    z = normal_quantiles(n)
    exponent = np.broadcast_to(flow_sigma * z, (len(reach_ids), n)).copy()
    if reach_sigma > 0:
        exponent += reach_sigma * z[reach_strata(reach_ids, n, seed)]
    return np.exp(exponent)


@dataclass(frozen=True)
class SimulatedFlows:
    """Each simulation's flows: ``flows[r, s]`` is reach ``reach_ids[r]``'s flow in simulation ``s`` (float64)."""
    reach_ids: np.ndarray
    flows: np.ndarray

    def __len__(self) -> int:
        return self.flows.shape[1]

    def event(self, simulation: int) -> dict:
        """Simulation ``simulation``'s flows as a flow event's, ``{reach id: flow}``."""
        return dict(zip(self.reach_ids.tolist(), self.flows[:, simulation].tolist()))


def simulation_flows(flows: dict, n: int, flow_sigma: float, reach_sigma: float, seed: int) -> SimulatedFlows:
    """The flow event ``flows`` (``{reach id: flow}``) perturbed for each of ``n`` simulations (see
    ``flow_multipliers``)."""
    ids = np.array(list(flows), dtype=np.int64)
    base = np.array(list(flows.values()), dtype=np.float64)
    return SimulatedFlows(ids, base[:, None] * flow_multipliers(ids, n, flow_sigma, reach_sigma, seed))


def percent_of_simulations(counts: np.ndarray, n: int) -> np.ndarray:
    """Each cell's percentage of the ``n`` simulations that flooded it, from how many did (``counts``, a uint8 or
    uint16 raster): rounded down, but at least 1 where any did, as uint8.  So 100 is every simulation, and 0
    none."""
    percent = np.empty(counts.shape, dtype=np.uint8)
    _percent(counts.reshape(-1), n, percent.reshape(-1))
    return percent


@njit(cache=True, parallel=True)
def _percent(counts, n, percent):
    for i in prange(counts.size):
        count = np.int64(counts[i])
        share = count * 100 // n
        percent[i] = 1 if count > 0 and share == 0 else share
