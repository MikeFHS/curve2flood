# Stochastic Mapping

`Model_Type: Stochastic`. A deterministic run maps each flow event once. A stochastic run maps the flow file's single
event many times (`Stochastic_Simulations`), each simulation's flows perturbed, and the flood raster gives each cell
the percentage of the simulations that flood it: 100 where every one does, 0 where none does, and between them how
likely the cell is to flood given how uncertain the flows and the rating curves are.

## What is varied

A flood map's largest uncertainties are in the flow, and in the rating curves that turn it into a water surface. The
flow of a modelled event (a forecast, a return period) may be off by tens of percent, and ARC's rating curves rest on a
Manning's n, a slope and a channel shape that are estimates themselves. Both enter a rating curve the same way: a wide
channel carries

$$
Q = \frac{1}{n} \, B \, h^{5/3} S^{1/2}
\quad\Longrightarrow\quad
h \propto \left( \frac{n \, Q}{S^{1/2}} \right)^{3/5}
$$

so a Manning's n off by some factor raises the water just as a flow off by that factor does. Each simulation
therefore multiplies each reach's flow by a factor, and reads every stream cell's water surface and top width off its
own rating curves (the VDT database or curve file) at that flow, exactly as a flow event's are read. The water surface
varies as the rating curves say it does: a narrow valley's water rises more than a wide floodplain's for the same
error, which an error added to the water surface itself would miss.

Reach $r$'s flow in simulation $s$ is its flow in the flow file times

$$
\exp\left( \sigma_Q \, z_s + \sigma_r \, z_{r,s} \right)
$$

a log-normal factor whose median is 1, so the flow file's flow is every reach's median flow:

- $z_s$, with $\sigma_Q$ = `Stochastic_Flow_Sigma`, is the flow's error, the same for every reach of a simulation. The
  flows of one event are wrong together (one storm, one hydrological model), and a reach's flow is the sum of the
  flows above it: a shared factor keeps them so at every junction.
- $z_{r,s}$, with $\sigma_r$ = `Stochastic_Reach_Sigma`, is the error of the reach's own rating curves (its Manning's
  n, slope and channel), drawn for each reach on its own.

$\sigma$ is the standard deviation of the factor's natural log: 95% of the factors are within
$e^{\pm 1.96 \sigma}$, so 0.3 is within a factor of 1.8 either way, and 0.2 within 1.5. Even measured discharges at
high flows, read off extrapolated rating curves, are far from exact (Di Baldassarre and Montanari, 2009), and modelled
ones are less so; probabilistic flood maps commonly sample Manning's n over a range of this size (Papaioannou et al.,
2017). The defaults, 0.3 and 0.2, are a judgement for a modelled flow and an estimated roughness: set them from what is
known of the flows being mapped. With both at 0 every simulation is the deterministic map.

## Sampling

Both $z$s are Latin hypercube samples (McKay et al., 1979): the standard normal's quantiles at the middles of
`Stochastic_Simulations` equally likely strata, each used once. $z_s$ takes them in order, and each reach's $z_{r,s}$
in an order of its own. So every simulation is as likely as the others, the tails are sampled however few the
simulations, and with $\sigma_r = 0$ and an odd number of simulations the middle one is the deterministic map. A
reach's order comes from `Stochastic_Seed` and the reach's id alone, not from its place in the flow file: a reach
crossing two tiles' runs gets the same flows in both, and the same seed always gives the same map.

## Outputs

- `OutFLD`: each cell's percentage of the simulations that flood it, rounded down but at least 1 where any does.
  Each simulation's flood keeps only the patches that touch a stream cell, as a flow event's does (see
  [Outputs](outputs.md#flood-extent)).
- `OutDEP`, `OutWSE` and `OutVEL`: the largest of the simulations', as for the flow events of a deterministic run
  with several: an upper envelope, deeper and wider than the median map.

The flow file must hold a single event. `Set_Depth` and `LocalFloodOption` can't be used with a stochastic run.

## How the simulations are mapped

A stochastic run's rasters are, to the last bit, those of a deterministic run whose flow file held the simulations'
flows as its events. But rather than mapping them one at a time, the kernel-weighted and FLDPLN mappers map them
together:

- **Rating curves.** Every stream cell's rating curves are read at every simulation's flow at once, and each
  simulation's outlying cells dropped as for a flow event (see [Key Concepts](key_concepts.md#rating-curves)).
- **Kernel-weighted mapper.** The grid is spread a band of a few rows at a time, a simulation at a time, in sums of
  the band's rows alone, with the stream cells in the order a flow event takes them. Each simulation's flood is kept
  as one bit of each cell, and the largest depth and slope as they are found; no simulation has a raster of sums.
- **FLDPLN mapper.** Each simulation's segment depths come from one walk of the reaches for all of them, and the
  library is read once for all of them. A library row floods its cell in the simulations whose depth for its segment
  is at least the cell's DTF plus the least water that floods it (`FLDPLN_Min_Flood_Depth`, less the cell's fill):
  with each segment's simulations sorted by depth, they are found by bisection and set as one mask of bits. The
  largest depth over the simulations is that of each segment's deepest simulation, so it takes no more than one
  event's.
- **Patches.** Every simulation's patches touching a stream cell are traced at once, from the stream cells, a cell's
  bits together, touching only the cells reached.

The multi-point mapper maps its simulations one at a time, as flow events.

With 100 simulations, on a 20-core machine (28 threads), the runs took (warm, the median of three):

| Run | Grid | Deterministic | Simulations as flow events | Stochastic |
| --- | --- | --- | --- | --- |
| Karnali, FLDPLN (45M-row library) | 1964 × 1804 | 0.66 s, 380 MB | 7.1 s, 1.5 GB | 0.93 s, 430 MB |
| US tile, FLDPLN | 4320 × 4320 | 0.89 s, 640 MB | 21.4 s, 2.0 GB | 1.22 s, 720 MB |
| US tile, kernel-weighted | 4320 × 4320 | 0.80 s, 700 MB | 11.0 s, 920 MB | 1.50 s, 740 MB |
| Karnali, kernel-weighted (top widths up to 6 km) | 1964 × 1804 | 0.27 s, 320 MB | 3.9 s, 390 MB | 1.19 s, 400 MB |

(Windows 11; Linux took about as long.) The kernel-weighted mapper's time is mostly its spreading, which grows with
the simulations and with the square of the top widths; the FLDPLN mapper's is mostly reading the library, which it
does once whatever the simulations.

## References

- Di Baldassarre, G. and Montanari, A. (2009). Uncertainty in river discharge observations: a quantitative analysis.
  *Hydrology and Earth System Sciences*, 13, 913–921.
- McKay, M. D., Beckman, R. J. and Conover, W. J. (1979). A comparison of three methods for selecting values of input
  variables in the analysis of output from a computer code. *Technometrics*, 21(2), 239–245.
- Papaioannou, G., Vasiliades, L., Loukas, A. and Aronica, G. T. (2017). Probabilistic flood inundation mapping at
  ungauged streams due to roughness coefficient uncertainty in hydraulic modelling. *Advances in Geosciences*, 44,
  23–34.
