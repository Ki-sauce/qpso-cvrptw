# V3 Bilinear-Neural Hybrid: Technical and Resume Guide

This guide documents the `v3-billinear-neural-hybrid` branch (the branch name
uses “billinear”; the conventional spelling in this document is **bilinear**).
It is a branch-specific engineering narrative for understanding, presenting,
reproducing, and extending the neural-warm-started QPSO solver.

## Executive summary

V3 combines a learned customer-to-customer edge prior with a classical,
constraint-aware vehicle-routing optimizer. An edge-prediction Transformer
encodes customer features and scores ordered customer pairs. Its probabilities
are decoded into a customer ordering, converted to continuous random keys, and
used to initialize part or all of a Quantum-behaved Particle Swarm Optimization
(QPSO) population. A Numba-compiled decoder and evaluator then assign stops to
vehicles, score capacity and time-window behavior, and refine routes with
bounded local search.

The hybrid is deliberately **neural-guided, not neural-determined**: the model
provides a promising search bias; QPSO and the route evaluator remain
responsible for optimization and operational scoring. The repository also
contains a staged API path in which neural edge scores bias a greedy A* route,
then that route seeds QPSO and the Genetic Algorithm.

## Why the hybrid exists

CVRPTW couples three decisions: which vehicle serves each customer, the visit
order for each vehicle, and the timing consequences of travel, waiting, service,
and lateness. A permutation search alone has a huge space (`N!` customer
orders), while a constructive heuristic can make locally good decisions that
are globally poor.

V3 addresses this with two complementary components:

1. **Learned structure:** use customer attributes to estimate which directed
   customer-to-customer transitions are promising.
2. **Combinatorial refinement:** initialize a search population near a decoded
   learned ordering, then let QPSO explore, evaluate, and improve solutions
   using the actual instance objective and constraints.

The model's edge probabilities are a prior, not a feasibility certificate and
not a proof of optimality. Vehicle capacity and time-window outcomes are
handled downstream by the routing decoder and evaluator.

## Architecture and data flow

```text
Customer coordinates, demand, ready/due times
                    |
                    v
      8-feature customer representation
                    |
                    v
   4-layer Transformer encoder (128 hidden)
                    |
              learned Q and K
                    |
       scaled pairwise QK^T scores
                    |
          sigmoid edge probabilities
                    |
        greedy chain / route decoding
                    |
           random-key initialization
                    |
                    v
      QPSO population in [0, 1]^N
                    |
      Numba route decoder + objective
                    |
     capacity, time-window, 2-opt search
                    |
         best route and metrics
```

In the service API, there is an additional explicit hand-off:

```text
Transformer edge scores
        -> probability-biased A* construction
        -> complete route order
        -> QPSO initial particle and GA initial permutation
        -> parallel metaheuristic refinement
```

The principal implementation files are:

| File | Role in V3 |
| --- | --- |
| `core/ml_warmstart.py` | Transformer, feature construction, edge inference, and neural-to-random-key decoding |
| `models/edge_predictor.pt` | Bundled model state dictionary loaded for inference |
| `core/engine.py` | Optimizer orchestration, API solver entry points, and benchmark-array conversion |
| `core/qpso.py` | Random-key swarm initialization, QPSO update, rank projection, diversity recovery, and convergence history |
| `core/jit_eval.py` | Numba vehicle decoder, objective/metric evaluation, and bounded route refinement |
| `core/heuristics.py` | Constructive A*/Dijkstra baseline; consumes neural edge priors when supplied |
| `core/api.py` | End-to-end API flow and neural route hand-off to QPSO/GA |
| `run_v3_benchmarks.py` | Solomon/Homberger benchmark runner and PyVRP comparison |
| `v3_benchmark_results.csv` | Checked-in snapshot of benchmark output |

## The bilinear-Transformer warm start

### Input representation

For each customer, `extract_features` builds an eight-element vector:

1. projected customer x coordinate divided by 100;
2. projected customer y coordinate divided by 100;
3. x offset from the depot divided by 100;
4. y offset from the depot divided by 100;
5. demand divided by vehicle capacity;
6. ready time divided by 86,400 seconds;
7. due time divided by 86,400 seconds;
8. Euclidean depot distance divided by 100.

The 8-dimensional input is projected to a 128-dimensional representation and
processed by a four-layer, batch-first Transformer encoder. Each encoder layer
uses eight attention heads, a feed-forward width of 512, and dropout of 0.1.
No positional encoding is added, so the encoder processes customers as a set:
permuting the input customer order permutes the corresponding outputs rather
than adding an input-position signal.
The output heads produce query and key vectors:

```text
Q = W_q H
K = W_k H
logit(i, j) = Q_i · K_j / sqrt(128)
p(i -> j) = sigmoid(logit(i, j))
```

This is a **bilinear-style pairwise compatibility scorer**: the learned query
and key projections make each directed pair's score depend on both encoded
customer representations. In the current implementation the score is the
scaled dot product `QKᵀ`; there is no separate learned full bilinear matrix
between Q and K. The sigmoid yields independent pair scores rather than a
row-normalized categorical distribution, and the diagonal is explicitly zeroed
to suppress self-transitions.

Inference uses the device selected by `core/device.py` (CUDA, then Apple MPS,
then CPU), runs in evaluation mode without gradients, and caches the model in
process. `get_model()` loads `models/edge_predictor.pt` when present. The branch
does not include a model-training pipeline or dataset provenance, so the
checkpoint's training procedure and generalization should not be inferred from
the inference code alone.

### From pair scores to an initial swarm

`generate_warm_keys` turns the `N x N` matrix into an ordering:

1. Start at the customer with the largest outgoing probability sum.
2. Repeatedly choose the highest-probability unvisited successor.
3. If the selected successor is already visited, append an unvisited fallback
   customer so the result remains a complete permutation.
4. Assign each customer a rank in `[0, 1]`, with rank representing its position
   in the chain.
5. Add small Gaussian noise (`sigma = 0.05`) to copies of this base key and
   clip the results to `[0, 1]`.

The resulting key is decoded by sorting its coordinates: lower key means an
earlier customer. This preserves the learned ordering while letting nearby
particles explore alternate permutations. By default, half the requested
particle count is warm-started (at least one particle); QPSO fills the remaining
particles with uniform random keys. For a one-customer instance, the generator
returns random keys directly.

The implementation calls its decoder “optimal topological” in a docstring, but
it is a **greedy chain heuristic**, not an exact optimizer over all possible
permutations or a formal topological sort. The fallback path and noisy key
perturbations are practical safeguards/exploration mechanisms, not guarantees
that the neural ordering is feasible or best.

### Two warm-start entry paths

There are two distinct ways the branch uses the model; they should not be
conflated when describing or modifying the system:

**Direct population warm start (benchmark and default solver path).** The
benchmark calls `generate_warm_keys` and passes the returned matrix as
`initial_population` to `QPSO.optimize`. `core/engine.py` also generates warm
keys by default when `use_ml_warmstart=True` and no explicit initial position is
provided. QPSO copies as many supplied keys as fit into the swarm.

**Neural-A* hand-off (FastAPI path).** `core/api.py` calls
`predict_edge_probabilities`, passes the matrix to the constructive heuristic,
and flattens the resulting A* vehicle routes into one customer permutation.
That permutation seeds QPSO as `initial_position` and seeds GA as
`initial_permutation`. In this API route, QPSO is explicitly called with
`use_ml_warmstart=False`: the neural information has already entered through
the Neural-A* ordering, so QPSO is not also generating a separate noisy warm
population. If model inference raises an exception, the API logs a warning and
continues with the non-neural constructive path.

The heuristic converts an edge probability to an additive bias using
`-neural_beta * log(max(1e-4, probability))` (default beta 1200), which it
combines with candidate route costs. The model therefore influences both
constructive sequencing and, through the hand-off, the local-search starting
point.

## QPSO search and route scoring

Each particle is a real-valued random-key vector with one coordinate per
customer. Sorting gives a permutation. QPSO maintains personal bests and a
global best, computes the mean personal-best vector `mbest`, and updates each
coordinate around a stochastic attractor:

```text
p = phi * pbest + (1 - phi) * gbest
x_new = p +/- alpha * |mbest - x| * ln(1/u)
```

The contraction-expansion coefficient decreases linearly from 1.0 to 0.2
across the configured iterations in this branch. After each update, a
double-argsort projection maps coordinates to rank-spaced values. If swarm
diversity drops below 0.008 during the first 80% of iterations, approximately
20% of particles are randomly restarted, excluding the current global-best
particle where possible.

`evaluate_detailed_jit` sorts each particle's keys and greedily assigns
customers to active vehicles or dispatches a new vehicle. It checks capacity
while choosing a vehicle and considers travel distance, waiting, and SLA
lateness for the insertion decision. It closes each used route at the depot,
applies bounded 2-opt improvement, then computes aggregate metrics. An
infeasible assignment receives an infinite score.

The benchmark evaluator's objective is:

```text
objective =
    time_weight * (travel_time + waiting_time + service_time)
  + distance_weight * distance
  + (total_lateness_seconds / 60) * lateness_penalty
```

The benchmark configuration uses `time_weight=0`, `distance_weight=1`, and a
lateness penalty of 10,000 per minute; it starts dispatch at the depot's ready
time. Consequently, its principal objective is total Euclidean distance when
all time windows are met, while lateness contributes a large penalty. This
benchmark setup is distinct from the road-network API's default time-oriented
objective.

## Benchmark protocol and current checked-in evidence

Run the benchmark from the repository root:

```bash
python run_v3_benchmarks.py
```

The script defaults to ML warm start, 40 particles, and 200 QPSO iterations.
It compiles/warm-ups the Numba kernels before timing V3. It reads Solomon files
and Gehring-Homberger folders, solves V3 first, and compares with PyVRP under a
dimension-dependent runtime cap (5 seconds for 100 customers, 10 seconds up to
400, and 15 seconds above that). Each completed row is appended to
`v3_benchmark_results.csv`, allowing a run to skip instances already present in
that file.

At the checked-in snapshot, the CSV contains 217 rows: 56 Solomon instances at
100 customers, 60 Homberger instances at 200, 60 at 400, and 41 at 600. No
800- or 1000-customer result rows are present in this snapshot. The recorded
mean V3 runtime is about 0.26 seconds for 100-customer Solomon cases and about
1.24 seconds for the available 600-customer cases. The CSV's average reported
V3-vs-PyVRP gap is about 97% across these rows; the gap rises with the larger
Homberger groups in this snapshot.

These are **observed outputs from the checked-in CSV, not universal performance
claims**. Interpret the comparison carefully:

- The reported gap is `(V3 distance - PyVRP cost) / PyVRP cost`; it is not an
  optimality gap because PyVRP is run with a time limit, not as an exact solver.
- The V3 objective can include lateness penalties, while the gap specifically
  compares V3 distance with PyVRP cost. Several larger-instance rows have
  non-zero lateness, so those rows do not represent fully time-window-feasible
  solutions.
- PyVRP and V3 are configured with the same Euclidean coordinate data and
  time-window inputs, but they use different solver implementations and
  stopping criteria. Validate the benchmark's unit/scaling assumptions before
  making a scientific comparison.
- Only 41 of the expected 60 Homberger 600-customer cases are represented;
  results at 800 and 1000 customers are not in the checked-in CSV.
- `v3_tactical_s` includes warm-key generation, while `v3_strategic_s` measures
  QPSO. Graph parsing and setup are outside these tactical/strategic values.

### Reproducibility notes

QPSO's iterative RNG is seeded, but `generate_warm_keys` uses NumPy's global
random generator for Gaussian noise (and for the one-customer special case).
The benchmark does not seed that global generator. Thus setting the QPSO seed
alone does **not** make the complete neural-warm-start pipeline bit-for-bit
reproducible. Record the model checkpoint, software versions, benchmark inputs,
and environment as well as the QPSO seed when reporting results.

The CSV resume check uses the `instance` basename, not a dataset-plus-instance
key. If two input directories contain the same basename, one can be skipped
after the other has been recorded. For robust multi-dataset resumability,
identify rows by their dataset and instance together.

## Resume/interview-ready project narrative

### Concise project description

> Built a neural-guided QPSO solver for capacitated vehicle routing with time
> windows. A Transformer encodes customer geography, demand, and service
> windows; a learned pairwise query/key scorer proposes customer transitions;
> greedy decoding converts those scores into randomized random-key swarm
> seeds. A Numba-accelerated route decoder then evaluates fleet capacity,
> waiting, service, distance, and lateness while QPSO explores and locally
> refines candidate routes. Integrated the pipeline with A*/GA baselines and a
> resumable Solomon/Homberger benchmark against time-limited PyVRP.

### Defensible resume bullets

- Designed and integrated a Transformer-based directed edge prior to warm-start
  random-key QPSO for CVRPTW, connecting learned customer-pair scores to
  population-based combinatorial search.
- Implemented a hybrid inference-to-optimization flow with feature
  normalization, pairwise Q/K scoring, greedy permutation decoding, noisy
  population seeding, and a Neural-A* hand-off to QPSO/GA.
- Accelerated repeated route evaluation with Numba kernels for capacity-aware
  vehicle assignment, time-window metrics, and bounded local route improvement.
- Built a resumable benchmark runner for Solomon and Homberger instances with
  separate warm-start/search timings and a runtime-bounded PyVRP comparison.

When presenting quantitative outcomes, quote the dataset split, hardware,
configuration, and exact metric definition. In particular, do not claim global
optimality, claim the model was trained by this repository, or report the
checked-in gap as a proven optimality gap.

## Limitations and extension priorities

- The branch contains inference and a checkpoint, but no visible training or
  validation pipeline, labels, or checkpoint provenance. Establish these
  before making claims about learned quality or generalization.
- The model scores customer transitions without explicitly modeling vehicle
  capacity, route boundaries, road-network travel costs, or route-level time
  feasibility. The downstream solver must validate and optimize those effects.
- Greedy pair-score decoding is not a globally optimal tour decoder. Better
  matching/beam-search decoders or learned constructive policies could be
  evaluated against this baseline.
- Warm-start noise is not controlled by the QPSO seed. Injecting an explicit
  `numpy.random.Generator` into warm-start creation would make experiments more
  reproducible.
- The checked-in benchmark is incomplete at 600 customers and has no 800/1000
  customer output rows. Complete runs and report multiple seeds before
  characterizing scaling or general performance.
- The model's absolute coordinate scaling is tailored to projected metric
  coordinates. Confirm coordinate reference units and feature distributions
  when using a new graph source.

## Related documentation

- [Project guide](project_guide.md) — broader application architecture and
  algorithm descriptions.
- [Run instructions](run.md) — application setup and startup.
- [Parameter reference](Parameters.md) — principal optimizer and environment
  parameters.
