"""Simulate observational and do-interventional additive Gaussian-noise DAG SEMs.

A total of p structural variables Z_0, ..., Z_{p-1} are generated via
    Z_i = mean[i] + sum_j Coeff[i, j] * f_ij(Z_j) + epsilon_i,
where f_ij is the identity for linear or unspecified edges.
with mutually independent epsilon_i ~ N(0, Variance[i]). Hidden nodes are
simulated but not observed, and cannot be directly intervened on.
"""

from collections.abc import Mapping
import numpy as np

try:  # When imported as src.SEM_Simulation
    from .InterventionData import InterventionData
except ImportError:  # When the files are on the same Python import path
    from InterventionData import InterventionData


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _prepare_sem(p, Coeff, mean, Variance, target):
    """Validate inputs and find a topological ordering of the DAG."""
    p = _positive_integer(p, "p")
    if not isinstance(target, (int, np.integer)) or isinstance(target, (bool, np.bool_)):
        raise TypeError("target must be a 0-based integer index.")
    target = int(target)
    if not 0 <= target < p:
        raise ValueError("target must be between 0 and p - 1.")

    coeff = np.asarray(Coeff, dtype=float)
    means = np.asarray(mean, dtype=float)
    variances = np.asarray(Variance, dtype=float)

    if coeff.shape != (p, p):
        raise ValueError(f"Coeff must have shape ({p}, {p}).")
    if means.shape != (p,):
        raise ValueError(f"mean must have shape ({p},).")
    if variances.ndim == 0:
        variances = np.full(p, float(variances))
    elif variances.shape != (p,):
        raise ValueError(f"Variance must be a scalar or have shape ({p},).")

    if not (np.isfinite(coeff).all() and np.isfinite(means).all()
            and np.isfinite(variances).all()):
        raise ValueError("Coeff, mean and Variance must contain finite values.")
    if np.any(variances < 0):
        raise ValueError("Noise variances must be nonnegative.")
    if np.any(np.diag(coeff) != 0):
        raise ValueError("Coeff must have a zero diagonal (no self-loops).")

    # Coeff[i,j] != 0 represents an edge j -> i.
    indegree = np.count_nonzero(coeff, axis=1).astype(int)
    ready = list(np.flatnonzero(indegree == 0))
    order = []
    while ready:
        j = ready.pop(0)
        order.append(int(j))
        for child in np.flatnonzero(coeff[:, j] != 0):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(int(child))

    if len(order) != p:
        raise ValueError("Coeff contains a directed cycle; the SEM must be a DAG.")
    return coeff, means, np.sqrt(variances), target, order


def _validate_hidden(p, target, hidden):
    """Validate hidden indices in the full SEM."""
    if hidden is None:
        return ()
    if isinstance(hidden, (str, bytes)):
        raise TypeError("hidden must be an iterable of 0-based integer indices.")
    try:
        nodes = tuple(hidden)
    except TypeError as exc:
        raise TypeError("hidden must be an iterable of 0-based integer indices.") from exc
    if any(not isinstance(j, (int, np.integer)) or isinstance(j, (bool, np.bool_))
           for j in nodes):
        raise TypeError("hidden must contain integer SEM indices.")
    nodes = tuple(int(j) for j in nodes)
    if len(set(nodes)) != len(nodes):
        raise ValueError("hidden cannot contain duplicate indices.")
    if any(j < 0 or j >= p for j in nodes):
        raise ValueError("hidden indices must be between 0 and p - 1.")
    if target in nodes:
        raise ValueError("The target variable cannot be hidden.")
    return nodes


def _predictor_nodes(p, target, hidden=()):
    """Map predictor-column indices to full SEM indices, in SEM order."""
    excluded = set(hidden) | {target}
    return [j for j in range(p) if j not in excluded]


# Each transformation acts elementwise on a vector of observations.
# "exp" uses the scaled, centered exponential discussed in the model design.
_FUNCTIONS = {
    "linear": lambda x: x,
    "quadratic": np.square,
    "cubic": lambda x: x ** 3,
    "exp": lambda x: np.expm1(0.5 * x),
    "log": np.log,
    "log1p": np.log1p,
    "abs": np.abs,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
}


def _prepare_functions(coeff, functions):
    """Validate edge transformations and normalize them to ordered tuples."""
    if functions is None:
        return {}
    if not isinstance(functions, Mapping):
        raise TypeError("Functions must be a mapping from (child, parent) to names.")
    p = coeff.shape[0]
    result = {}
    for edge, spec in functions.items():
        if (not isinstance(edge, tuple) or len(edge) != 2
                or any(not isinstance(j, (int, np.integer))
                       or isinstance(j, (bool, np.bool_)) for j in edge)):
            raise TypeError("Each Functions key must be a pair of integer SEM indices.")
        child, parent = map(int, edge)
        if not (0 <= child < p and 0 <= parent < p):
            raise ValueError(f"Functions edge {edge} has an index outside 0 to {p - 1}.")
        if coeff[child, parent] == 0:
            raise ValueError(f"Functions edge {edge} must have a nonzero Coeff entry.")
        if isinstance(spec, str):
            names = (spec,)
        elif isinstance(spec, (list, tuple)) and spec:
            names = tuple(spec)
        else:
            raise ValueError(f"Functions edge {edge} requires a name or nonempty list/tuple of names.")
        for name in names:
            if not isinstance(name, str) or name not in _FUNCTIONS:
                raise ValueError(f"Unknown transformation {name!r} on edge {edge}. "
                                 f"Available names: {', '.join(_FUNCTIONS)}.")
        result[(child, parent)] = names
    return result


def _transform(values, names, child, parent, environment):
    """Apply an ordered composition, checking every intermediate result."""
    for name in names:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            values = _FUNCTIONS[name](values)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Environment {environment}: transformation {name!r} on edge "
                f"({child}, {parent}) produced NaN or infinity. Check its domain "
                "and the magnitude of the input."
            )
    return values


def _simulate(n, coeff, means, noise_sds, order, do_values=None,
              functions=None, environment=1, rng=None):
    """Generate n iid samples of all p structural variables."""
    rng = np.random if rng is None else rng
    p = len(means)
    z = np.empty((n, p), dtype=float)
    do_values = {} if do_values is None else do_values
    functions = {} if functions is None else functions

    for j in order:
        if j in do_values:
            # Perfect intervention: delete incoming edges and replace the noise.
            z[:, j] = do_values[j]
        else:
            parents = np.flatnonzero(coeff[j, :] != 0)
            z[:, j] = means[j] + rng.normal(0, noise_sds[j], size=n)
            if len(parents):
                if any((j, k) in functions for k in parents):
                    transformed = np.column_stack([
                        _transform(z[:, k], functions.get((j, k), ()),
                                   j, k, environment)
                        for k in parents
                    ])
                    with np.errstate(over="ignore", invalid="ignore"):
                        z[:, j] += transformed @ coeff[j, parents]
                else:
                    # Preserve the original linear calculation.
                    z[:, j] += z[:, parents] @ coeff[j, parents]
        if functions and not np.isfinite(z[:, j]).all():
            raise ValueError(f"Environment {environment}: SEM node {j} "
                             "produced NaN or infinity.")
    return z


def _split_target(z, target, hidden=()):
    """Return observed predictors and target after full SEM simulation."""
    return z[:, _predictor_nodes(z.shape[1], target, hidden)], z[:, target].copy()


def _causal_indices(coeff, target, hidden=()):
    """Return observed direct parents in predictor-column indexing."""
    predictor_nodes = _predictor_nodes(coeff.shape[0], target, hidden)
    return tuple(k for k, j in enumerate(predictor_nodes) if coeff[target, j] != 0)


def _gaussian_sem(n, p, Coeff, mean, Variance, target, hidden=None, functions=None):
    """Return an observational InterventionData object (environment e=1).

    p is the total number of SEM variables, including target and hidden nodes.
    Coeff[i,j] is the effect of variable j on variable i.
    mean contains structural intercepts, not necessarily marginal means.
    Variance is a scalar or p-vector of noise variances.
    hidden is an optional iterable of 0-based full SEM indices. Hidden nodes
    are generated normally but excluded from X. Causals contains only observed
    direct parents in predictor-column indexing.
    """
    n = _positive_integer(n, "n")
    coeff, means, noise_sds, target, order = _prepare_sem(
        p, Coeff, mean, Variance, target
    )
    hidden = _validate_hidden(len(means), target, hidden)
    functions = _prepare_functions(coeff, functions)
    z = _simulate(n, coeff, means, noise_sds, order, functions=functions)
    x, y = _split_target(z, target, hidden)
    return InterventionData(
        X=x,
        Y=y,
        environments=np.ones(n, dtype=int),
        Causals=_causal_indices(coeff, target, hidden),
        intervention_targets={1: set()},
    )


def _gaussian_do(size, p, Coeff, mean, Variance, target, intervention,
                 hidden=None, functions=None):
    """Return observational and perfect-do interventional environments.

    size: lengths for all environments, including observational e=1.
        Accepts a vector with length E = 1 + len(intervention), or an
        (E, 1) column array. size[e-1] is the sample size of environment e.
        A positive integer scalar is also supported for backward compatibility
        and assigns the same sample size to every environment.
    p: Total number of variables, including target and hidden nodes.
    Coeff: A (p, p) coefficient matrix; Coeff[i,j] is the effect of j on i.
    mean: A (p,) vector of structural intercepts.
    Variance: A (p,) vector or scalar of nonnegative noise variances.
    target: The target's 0-based index in the full SEM.
    intervention: a list of (indices, values) pairs; each pair defines a
        separate environment, e.g. [([0], [4.0]), ([0,2], [1.0,-3.0])].
    hidden: Optional iterable of 0-based full SEM indices of hidden variables.
        Hidden nodes may occur anywhere in the DAG and are simulated normally.
    Intervention indices refer to the full SEM, not columns of returned X.
    Do-interventions on the target and hidden variables are prohibited.
    X contains observed predictors in original SEM order, and Causals contains
    only observed direct parents in predictor-column indexing.
    Returned intervention_targets maps each environment label to the set of
    directly intervened predictor-column indices (environment 1 is empty).
    """
    coeff, means, noise_sds, target, order = _prepare_sem(
        p, Coeff, mean, Variance, target
    )
    hidden = _validate_hidden(len(means), target, hidden)

    functions = _prepare_functions(coeff, functions)

    # Validate all interventions before starting any random sampling.
    interventions = []
    for env, specification in enumerate(intervention, start=2):
        if not isinstance(specification, (list, tuple)) or len(specification) != 2:
            raise ValueError(f"Intervention {env} must be (indices, values).")

        indices, values = specification
        indices = np.asarray(indices)
        values = np.asarray(values, dtype=float)

        if indices.ndim != 1 or values.ndim != 1 or len(indices) != len(values):
            raise ValueError(f"Intervention {env} requires two equal-length 1D arrays.")

        if any(not isinstance(j, (int, np.integer)) or isinstance(j, (bool, np.bool_))
               for j in indices):
            raise TypeError(f"Intervention {env} indices must be integers.")

        if len(set(indices.tolist())) != len(indices):
            raise ValueError(f"Intervention {env} repeats an index.")

        if any(j < 0 or j >= len(means) for j in indices):
            raise ValueError(f"Intervention {env} indices must be between 0 and p-1.")

        if target in indices:
            raise ValueError(f"Intervention {env} cannot intervene on target {target}.")

        hidden_targets = set(indices.tolist()).intersection(hidden)
        if hidden_targets:
            raise ValueError(f"Intervention {env} cannot intervene on hidden nodes "
                             f"{sorted(hidden_targets)}.")

        if not np.isfinite(values).all():
            raise ValueError(f"Intervention {env} values must be finite.")

        interventions.append(dict(zip(map(int, indices), map(float, values))))

    # There are E environments: 1 observational plus one per do-intervention.
    E = len(interventions) + 1

    if isinstance(size, (int, np.integer)) and not isinstance(size, (bool, np.bool_)):
        # Preserve the original scalar-size API.
        sizes = [_positive_integer(size, "size")] * E
    else:
        sizes_array = np.asarray(size, dtype=object)

        if sizes_array.ndim == 2 and sizes_array.shape[1] == 1:
            sizes_array = sizes_array[:, 0]

        if sizes_array.ndim != 1 or len(sizes_array) != E:
            raise ValueError(f"size must contain {E} entries (one per environment).")

        sizes = [
            _positive_integer(count, f"size[{e - 1}]")
            for e, count in enumerate(sizes_array, start=1)
        ]

    # Generate observational data (e = 1).
    z_obs = _simulate(sizes[0], coeff, means, noise_sds, order, functions=functions)
    blocks = {1: _split_target(z_obs, target, hidden)}

    # Generate each interventional environment (e = 2, 3, ...).
    for env, do_values in enumerate(interventions, start=2):
        z_int = _simulate(
            sizes[env - 1], coeff, means, noise_sds, order, do_values,
            functions=functions, environment=env
        )
        blocks[env] = _split_target(z_int, target, hidden)

    # Translate full SEM indices to the returned predictor-column indices.
    # This matters when the original target or a hidden node is not last.
    node_to_column = {
        node: column
        for column, node in enumerate(_predictor_nodes(len(means), target, hidden))
    }
    intervention_targets = {1: set()}
    for env, do_values in enumerate(interventions, start=2):
        intervention_targets[env] = {node_to_column[node] for node in do_values}

    return InterventionData.from_environment_blocks(
        blocks,
        Causals=_causal_indices(coeff, target, hidden),
        intervention_targets=intervention_targets,
    )



def Linear_Gaussian_SEM(n, p, Coeff, mean, Variance, target, hidden=None):
    """Generate observational linear Gaussian SEM data.

    p counts all SEM nodes (including target and hidden nodes).
    Coeff[i,j] is the coefficient of parent j in node i's equation.
    mean and Variance are structural intercepts and noise variances.
    target and hidden use full, 0-based SEM indexing. Returned Causals
    contains observed direct parents in predictor-column indexing.
    """
    return _gaussian_sem(n, p, Coeff, mean, Variance, target, hidden=hidden)


def Linear_Gaussian_DO(size, p, Coeff, mean, Variance, target, intervention, hidden=None):
    """Generate observational and perfect-do linear Gaussian SEM data.

    size is a scalar or a vector of sizes, observational environment first.
    intervention is a list of (indices, values) pairs, one per environment.
    target, hidden and intervention indices use full, 0-based SEM indexing.
    Interventions on target and hidden nodes are prohibited.
    """
    return _gaussian_do(size, p, Coeff, mean, Variance, target,
                        intervention, hidden=hidden)


def Nonlinear_Gaussian_SEM(n, p, Coeff, mean, Variance, target,
                           Functions=None, hidden=None):
    """Generate observational data from an additive nonlinear SEM.

    Each node is its intercept plus the weighted sum of transformed parents
    plus independent Gaussian noise. Coeff[i,j] != 0 specifies j -> i.
    Functions maps (child, parent) in full SEM indexing to a transformation
    name or an ordered list/tuple of names, applied left to right. Unspecified
    edges are linear. For example, {(1, 0): ["abs", "log"]} gives log(abs(Z_0)).
    Available names: linear, quadratic, cubic, exp (expm1(0.5*x)),
    log, log1p, abs, sqrt, sin, cos, tanh.
    Hidden nodes are generated but not returned. Causals contains observed
    direct parents in predictor-column indexing.
    Invalid domains and nonfinite transformation results raise ValueError.
    """
    return _gaussian_sem(n, p, Coeff, mean, Variance, target,
                         hidden=hidden, functions=Functions)


def Nonlinear_Gaussian_DO(size, p, Coeff, mean, Variance, target, intervention,
                          Functions=None, hidden=None):
    """Generate observational and perfect-do additive nonlinear SEM data.

    Uses the same Functions specification as Nonlinear_Gaussian_SEM.
    Functions, coefficients, intercepts and noise variances stay fixed across
    environments, except that a do-intervention replaces the intervened
    node's structural equation with its specified constant value.
    size is a scalar or a vector (one entry per environment, including e=1).
    intervention is a list of (indices, values) pairs in full SEM indexing.
    Interventions on target and hidden nodes are prohibited.
    """
    return _gaussian_do(size, p, Coeff, mean, Variance, target,
                        intervention, hidden=hidden, functions=Functions)



def Linear_Gaussian_Noise(
    size, p, Coeff, mean, Variance, target,
    Type, Noise, hidden=None
):
    """
    Generate observational and noise-interventional
    data from a linear Gaussian SEM. More detail see
    Peter's 2016, 4.2.2. "Sum" coorsponds to adding a
    independent gussian noise to the existing noise.

    Type = "Sum":
        Noise = (index, (mean, variance))
        or a list of such tuples, one per environment.

    Type = "Scale":
        Noise = a p-dimensional scaling vector
        or a list of scaling vectors, one per environment.

    Environment 1 is always observational.
    Intervention indices use full, 0-based SEM indexing.
    Interventions on target and hidden nodes are prohibited.
    """

    coeff, means, noise_sds, target, order = _prepare_sem(
        p, Coeff, mean, Variance, target
    )

    hidden = _validate_hidden(p, target, hidden)
    variances = noise_sds ** 2

    forbidden = set(hidden) | {target}
    interventions = []

    # --------------------------------------------
    # 1. Prepare additive noise interventions
    # --------------------------------------------

    if Type == "Sum":

        # Allow a single intervention tuple
        if (
            isinstance(Noise, (tuple, list))
            and len(Noise) == 2
            and isinstance(Noise[0], (int, np.integer))
        ):
            Noise = [Noise]

        for j, (m, v) in Noise:

            if (
                not isinstance(j, (int, np.integer))
                or isinstance(j, (bool, np.bool_))
                or not 0 <= j < p
            ):
                raise ValueError("Invalid intervention index.")

            if j in forbidden:
                raise ValueError(
                    "Cannot intervene on target or hidden nodes."
                )

            if not np.isfinite([m, v]).all() or v < 0:
                raise ValueError(
                    "Invalid additive noise parameters."
                )

            # Each environment starts from the original SEM
            mean_e = means.copy()
            var_e = variances.copy()

            mean_e[j] += m
            var_e[j] += v

            targets = {j} if m != 0 or v != 0 else set()

            interventions.append(
                (mean_e, var_e, targets)
            )

    # --------------------------------------------
    # 2. Prepare multiplicative noise interventions
    # --------------------------------------------

    elif Type == "Scale":

        scales = np.asarray(Noise, dtype=float)

        # Allow a single scaling vector
        if scales.ndim == 1:
            scales = scales.reshape(1, -1)

        if scales.ndim != 2 or scales.shape[1] != p:
            raise ValueError(
                "Each scaling vector must have length p."
            )

        if not np.isfinite(scales).all():
            raise ValueError("Scaling factors must be finite.")

        for a in scales:

            targets = set(np.flatnonzero(a != 1))

            if targets & forbidden:
                raise ValueError(
                    "Cannot intervene on target or hidden nodes."
                )

            mean_e = a * means
            var_e = a**2 * variances

            interventions.append(
                (mean_e, var_e, targets)
            )

    else:
        raise ValueError('Type must be "Sum" or "Scale".')

    # --------------------------------------------
    # 3. Determine sample sizes
    # --------------------------------------------

    E = len(interventions) + 1

    if isinstance(size, (int, np.integer)):
        sizes = [_positive_integer(size, "size")] * E

    else:
        sizes = np.asarray(size, dtype=object)

        if sizes.shape == (E, 1):
            sizes = sizes[:, 0]

        if sizes.shape != (E,):
            raise ValueError(
                f"size must contain {E} entries."
            )

        sizes = [
            _positive_integer(n, "size") for n in sizes
        ]

    # --------------------------------------------
    # 4. Generate observational data
    # --------------------------------------------

    z_obs = _simulate(
        sizes[0], coeff, means, noise_sds, order
    )

    blocks = {
        1: _split_target(z_obs, target, hidden)
    }

    intervention_targets = {1: set()}

    # Map SEM indices to observed predictor indices
    node_to_column = {
        node: column
        for column, node in enumerate(
            _predictor_nodes(p, target, hidden)
        )
    }

    # --------------------------------------------
    # 5. Generate interventional data
    # --------------------------------------------

    for e, (mean_e, var_e, targets) in enumerate(
        interventions, start=2
    ):

        z_int = _simulate(
            sizes[e - 1],
            coeff,
            mean_e,
            np.sqrt(var_e),
            order,
            environment=e
        )

        blocks[e] = _split_target(
            z_int, target, hidden
        )

        intervention_targets[e] = {
            node_to_column[j] for j in targets
        }

    # --------------------------------------------
    # 6. Return InterventionData
    # --------------------------------------------

    return InterventionData.from_environment_blocks(
        blocks,
        Causals=_causal_indices(coeff, target, hidden),
        intervention_targets=intervention_targets
    )






"""                       Work in progress                  """

#def Linear_Gaussian_Noise()


#def


def make_gaussian_environment_simulator(
    p, Coeff, mean, Variance, target, *, n_obs=200, n_int=200,
    intervention_type="shift", intervention_mean=2.0,
    intervention_variance=1.0, hidden=None, Functions=None,
    random_state=None,
):
    """Return sample(j=None), a single-environment Gaussian SEM simulator.

    j=None produces observational data; j is otherwise an observed predictor
    column index (NOT a full SEM node index). The returned InterventionData
    has one environment, labeled 1. AICP assigns its accumulated label.
    Each call uses the original structural equations and fresh noise.

    "shift": add independent N(intervention_mean, intervention_variance)
        to the target node's structural noise (same semantics as Noise Sum).
    "do": replace the node by N(intervention_mean, intervention_variance);
        variance 0 gives a deterministic do intervention.
    Functions optionally specifies the nonlinear edge transformations used
    by the existing nonlinear simulator. Statistical validity of a linear
    ICP test is not implied by nonlinear/hidden-node simulator support.
    """
    n_obs = _positive_integer(n_obs, "n_obs")
    n_int = _positive_integer(n_int, "n_int")
    coeff, means, noise_sds, target, order = _prepare_sem(
        p, Coeff, mean, Variance, target
    )
    coeff, means, noise_sds = coeff.copy(), means.copy(), noise_sds.copy()
    hidden = _validate_hidden(len(means), target, hidden)
    functions = _prepare_functions(coeff, Functions)
    nodes = _predictor_nodes(len(means), target, hidden)
    truth = _causal_indices(coeff, target, hidden)
    if intervention_type not in {"shift", "do"}:
        raise ValueError("intervention_type must be 'shift' or 'do'.")
    m, v = float(intervention_mean), float(intervention_variance)
    if not np.isfinite([m, v]).all() or v < 0:
        raise ValueError("Intervention mean must be finite and variance nonnegative.")
    if intervention_type == "shift" and m == 0 and v == 0:
        raise ValueError("A shift intervention must change the noise distribution.")
    rng = np.random.default_rng(random_state)

    def sample(j=None):
        means_e, sds_e = means.copy(), noise_sds.copy()
        do_values = None
        targets = set()
        n = n_obs if j is None else n_int
        if j is not None:
            if (not isinstance(j, (int, np.integer))
                    or isinstance(j, (bool, np.bool_)) or not 0 <= j < len(nodes)):
                raise ValueError("j must be an observed predictor-column index.")
            j = int(j)
            node = nodes[j]
            targets = {j}
            if intervention_type == "shift":
                means_e[node] += m
                sds_e[node] = np.sqrt(sds_e[node] ** 2 + v)
            else:
                do_values = {node: rng.normal(m, np.sqrt(v), size=n)}
        z = _simulate(n, coeff, means_e, sds_e, order, do_values,
                      functions=functions, rng=rng)
        x, y = _split_target(z, target, hidden)
        return InterventionData.from_environment_blocks(
            {1: (x, y)}, Causals=truth, intervention_targets={1: targets}
        )

    return sample
