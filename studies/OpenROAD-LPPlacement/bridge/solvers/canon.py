from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


SCHEMA_LP_V1 = "gpu-boyd.lp.v1"
SCHEMA_QP_V1 = "gpu-boyd.qp.v1"
SCHEMA_CONIC_V1 = "gpu-boyd.conic.v1"


@dataclass(frozen=True)
class LPProblem:
    """Linear program in scipy/HiGHS form.

    Minimize c'x subject to:
      A_ub x <= b_ub
      A_eq x == b_eq
      lb <= x <= ub
    """

    name: str
    c: np.ndarray
    a_ub: sparse.csr_matrix | None = None
    b_ub: np.ndarray | None = None
    a_eq: sparse.csr_matrix | None = None
    b_eq: np.ndarray | None = None
    lb: np.ndarray | None = None
    ub: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = int(np.asarray(self.c).shape[0])
        object.__setattr__(self, "c", np.asarray(self.c, dtype=float).reshape(n))
        if self.a_ub is not None:
            object.__setattr__(self, "a_ub", sparse.csr_matrix(self.a_ub, dtype=float))
            if self.a_ub.shape[1] != n:
                raise ValueError("A_ub column count does not match c")
            object.__setattr__(self, "b_ub", np.asarray(self.b_ub, dtype=float).reshape(self.a_ub.shape[0]))
        if self.a_eq is not None:
            object.__setattr__(self, "a_eq", sparse.csr_matrix(self.a_eq, dtype=float))
            if self.a_eq.shape[1] != n:
                raise ValueError("A_eq column count does not match c")
            object.__setattr__(self, "b_eq", np.asarray(self.b_eq, dtype=float).reshape(self.a_eq.shape[0]))
        if self.lb is None:
            object.__setattr__(self, "lb", np.zeros(n, dtype=float))
        else:
            object.__setattr__(self, "lb", np.asarray(self.lb, dtype=float).reshape(n))
        if self.ub is None:
            object.__setattr__(self, "ub", np.full(n, np.inf, dtype=float))
        else:
            object.__setattr__(self, "ub", np.asarray(self.ub, dtype=float).reshape(n))

    @property
    def n_vars(self) -> int:
        return int(self.c.shape[0])

    @property
    def n_rows(self) -> int:
        rows = 0
        if self.a_ub is not None:
            rows += int(self.a_ub.shape[0])
        if self.a_eq is not None:
            rows += int(self.a_eq.shape[0])
        return rows

    @property
    def nnz(self) -> int:
        count = 0
        if self.a_ub is not None:
            count += int(self.a_ub.nnz)
        if self.a_eq is not None:
            count += int(self.a_eq.nnz)
        return count

    def summary(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_LP_V1,
            "name": self.name,
            "n_vars": self.n_vars,
            "n_rows": self.n_rows,
            "nnz": self.nnz,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class QPProblem:
    """Quadratic program in OSQP form.

    Minimize 0.5 x'Px + q'x subject to:
      l <= A x <= u
    """

    name: str
    p: sparse.csc_matrix
    q: np.ndarray
    a: sparse.csc_matrix
    l: np.ndarray
    u: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        q = np.asarray(self.q, dtype=float).reshape(-1)
        p = sparse.csc_matrix(self.p, dtype=float)
        a = sparse.csc_matrix(self.a, dtype=float)
        if p.shape != (q.shape[0], q.shape[0]):
            raise ValueError("P must be square with size matching q")
        if a.shape[1] != q.shape[0]:
            raise ValueError("A column count does not match q")
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "l", np.asarray(self.l, dtype=float).reshape(a.shape[0]))
        object.__setattr__(self, "u", np.asarray(self.u, dtype=float).reshape(a.shape[0]))

    @property
    def n_vars(self) -> int:
        return int(self.q.shape[0])

    @property
    def n_rows(self) -> int:
        return int(self.a.shape[0])

    @property
    def nnz(self) -> int:
        return int(self.p.nnz + self.a.nnz)

    def summary(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_QP_V1,
            "name": self.name,
            "n_vars": self.n_vars,
            "n_rows": self.n_rows,
            "nnz": self.nnz,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ConicProblem:
    """Conic problem in Clarabel/SCS standard form.

    Minimize 0.5 x'Px + q'x subject to:
      A x + s = b, s in K
    """

    name: str
    p: sparse.csc_matrix
    q: np.ndarray
    a: sparse.csc_matrix
    b: np.ndarray
    cone: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        q = np.asarray(self.q, dtype=float).reshape(-1)
        p = sparse.csc_matrix(self.p, dtype=float)
        a = sparse.csc_matrix(self.a, dtype=float)
        b = np.asarray(self.b, dtype=float).reshape(-1)
        if p.shape != (q.shape[0], q.shape[0]):
            raise ValueError("P must be square with size matching q")
        if a.shape[1] != q.shape[0]:
            raise ValueError("A column count does not match q")
        if a.shape[0] != b.shape[0]:
            raise ValueError("A row count does not match b")
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)

    @property
    def n_vars(self) -> int:
        return int(self.q.shape[0])

    @property
    def n_rows(self) -> int:
        return int(self.a.shape[0])

    @property
    def nnz(self) -> int:
        return int(self.p.nnz + self.a.nnz)

    def summary(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_CONIC_V1,
            "name": self.name,
            "n_vars": self.n_vars,
            "n_rows": self.n_rows,
            "nnz": self.nnz,
            "cone": self.cone,
            "metadata": self.metadata,
        }


def make_transport_lp(n_sources: int = 10, n_sinks: int = 10, seed: int = 7) -> LPProblem:
    """Create a deterministic balanced transportation LP with n_sources*n_sinks variables."""

    if n_sources <= 0 or n_sinks <= 0:
        raise ValueError("n_sources and n_sinks must be positive")

    rng = np.random.default_rng(seed)
    supply = rng.integers(5, 30, size=n_sources).astype(float)
    demand_weights = rng.random(n_sinks)
    demand = demand_weights / demand_weights.sum() * supply.sum()
    demand[-1] = supply.sum() - demand[:-1].sum()
    cost = rng.uniform(0.1, 5.0, size=(n_sources, n_sinks)).astype(float)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []
    row = 0
    for i in range(n_sources):
        for j in range(n_sinks):
            rows.append(row)
            cols.append(i * n_sinks + j)
            data.append(1.0)
        rhs.append(float(supply[i]))
        row += 1
    for j in range(n_sinks):
        for i in range(n_sources):
            rows.append(row)
            cols.append(i * n_sinks + j)
            data.append(1.0)
        rhs.append(float(demand[j]))
        row += 1

    a_eq = sparse.csr_matrix((data, (rows, cols)), shape=(n_sources + n_sinks, n_sources * n_sinks))
    return LPProblem(
        name=f"transport_{n_sources}x{n_sinks}",
        c=cost.reshape(-1),
        a_eq=a_eq,
        b_eq=np.asarray(rhs, dtype=float),
        lb=np.zeros(n_sources * n_sinks),
        ub=np.full(n_sources * n_sinks, np.inf),
        metadata={"type": "transportation", "seed": seed, "total_supply": float(supply.sum())},
    )


def make_box_qp(n_vars: int = 100, n_extra_rows: int = 50, seed: int = 19) -> QPProblem:
    """Create a deterministic convex box-constrained sparse QP."""

    if n_vars <= 0 or n_extra_rows < 0:
        raise ValueError("n_vars must be positive and n_extra_rows must be nonnegative")

    rng = np.random.default_rng(seed)
    density = min(0.08, max(0.02, 8.0 / n_vars))
    random_state = np.random.default_rng(seed + 1)
    m = sparse.random(n_vars, n_vars, density=density, random_state=random_state, format="csc")
    p = (m.T @ m + sparse.eye(n_vars, format="csc") * 1e-2).tocsc()
    q = rng.normal(size=n_vars)
    if n_extra_rows:
        r = sparse.random(n_extra_rows, n_vars, density=density, random_state=seed + 2, format="csc")
        a = sparse.vstack([sparse.eye(n_vars, format="csc"), r], format="csc")
        l = np.concatenate([np.zeros(n_vars), np.full(n_extra_rows, -2.0)])
        u = np.concatenate([np.ones(n_vars), np.full(n_extra_rows, 2.0)])
    else:
        a = sparse.eye(n_vars, format="csc")
        l = np.zeros(n_vars)
        u = np.ones(n_vars)
    return QPProblem(
        name=f"box_qp_{n_vars}v_{a.shape[0]}r",
        p=p,
        q=q,
        a=a,
        l=l,
        u=u,
        metadata={"type": "box_qp", "seed": seed, "n_extra_rows": n_extra_rows},
    )


def make_socp(n_groups: int = 20, group_dim: int = 4, seed: int = 23) -> ConicProblem:
    """Create a deterministic SOCP with (group_dim + 1) * n_groups variables."""

    if n_groups <= 0 or group_dim <= 0:
        raise ValueError("n_groups and group_dim must be positive")

    rng = np.random.default_rng(seed)
    block = group_dim + 1
    n = n_groups * block
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    b: list[float] = []
    q = np.zeros(n, dtype=float)
    centers = []
    for group in range(n_groups):
        base = group * block
        q[base] = 1.0
        q[base + 1 : base + block] = rng.uniform(-0.1, 0.1, size=group_dim)
        rows.append(base)
        cols.append(base)
        data.append(-1.0)
        b.append(0.0)
        center = rng.normal(scale=0.3, size=group_dim)
        centers.append(center.tolist())
        for dim in range(group_dim):
            row = base + 1 + dim
            rows.append(row)
            cols.append(base + 1 + dim)
            data.append(-1.0)
            b.append(-float(center[dim]))
    a = sparse.csc_matrix((data, (rows, cols)), shape=(n, n))
    return ConicProblem(
        name=f"socp_{n_groups}x{block}",
        p=sparse.csc_matrix((n, n)),
        q=q,
        a=a,
        b=np.asarray(b, dtype=float),
        cone={"soc": [block] * n_groups, "zero": 0, "nonnegative": 0},
        metadata={"type": "socp", "seed": seed, "group_dim": group_dim, "centers": centers},
    )


def make_exp_epigraph() -> ConicProblem:
    """Create a one-variable exponential-cone problem: minimize z subject to z >= exp(0)."""

    p = sparse.csc_matrix((1, 1))
    q = np.asarray([1.0], dtype=float)
    rows = [2]
    cols = [0]
    data = [-1.0]
    a = sparse.csc_matrix((data, (rows, cols)), shape=(3, 1))
    b = np.asarray([0.0, 1.0, 0.0], dtype=float)
    return ConicProblem(
        name="exp_epigraph",
        p=p,
        q=q,
        a=a,
        b=b,
        cone={"exp": 1, "soc": [], "zero": 0, "nonnegative": 0},
        metadata={
            "type": "exp_epigraph",
            "expected_objective": 1.0,
            "form": "minimize z subject to (0, 1, z) in the exponential cone",
        },
    )


def _pack_csr(prefix: str, matrix: sparse.csr_matrix | None, arrays: dict[str, Any]) -> None:
    if matrix is None:
        arrays[f"{prefix}_shape"] = np.asarray([0, 0], dtype=np.int64)
        arrays[f"{prefix}_data"] = np.asarray([], dtype=float)
        arrays[f"{prefix}_indices"] = np.asarray([], dtype=np.int64)
        arrays[f"{prefix}_indptr"] = np.asarray([0], dtype=np.int64)
        return
    csr = sparse.csr_matrix(matrix)
    arrays[f"{prefix}_shape"] = np.asarray(csr.shape, dtype=np.int64)
    arrays[f"{prefix}_data"] = csr.data
    arrays[f"{prefix}_indices"] = csr.indices
    arrays[f"{prefix}_indptr"] = csr.indptr


def _unpack_csr(prefix: str, arrays: dict[str, Any]) -> sparse.csr_matrix | None:
    shape = tuple(int(v) for v in arrays[f"{prefix}_shape"])
    if shape == (0, 0):
        return None
    return sparse.csr_matrix(
        (arrays[f"{prefix}_data"], arrays[f"{prefix}_indices"], arrays[f"{prefix}_indptr"]),
        shape=shape,
    )


def save_lp(problem: LPProblem, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "schema": np.asarray(SCHEMA_LP_V1),
        "name": np.asarray(problem.name),
        "c": problem.c,
        "b_ub": np.asarray([] if problem.b_ub is None else problem.b_ub, dtype=float),
        "b_eq": np.asarray([] if problem.b_eq is None else problem.b_eq, dtype=float),
        "lb": problem.lb,
        "ub": problem.ub,
        "metadata_json": np.asarray(json.dumps(problem.metadata, sort_keys=True)),
    }
    _pack_csr("a_ub", problem.a_ub, arrays)
    _pack_csr("a_eq", problem.a_eq, arrays)
    np.savez_compressed(out, **arrays)


def load_lp(path: str | Path) -> LPProblem:
    with np.load(Path(path), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    schema = str(arrays["schema"])
    if schema != SCHEMA_LP_V1:
        raise ValueError(f"Unsupported LP schema {schema!r}")
    a_ub = _unpack_csr("a_ub", arrays)
    a_eq = _unpack_csr("a_eq", arrays)
    return LPProblem(
        name=str(arrays["name"]),
        c=np.asarray(arrays["c"], dtype=float),
        a_ub=a_ub,
        b_ub=None if a_ub is None else np.asarray(arrays["b_ub"], dtype=float),
        a_eq=a_eq,
        b_eq=None if a_eq is None else np.asarray(arrays["b_eq"], dtype=float),
        lb=np.asarray(arrays["lb"], dtype=float),
        ub=np.asarray(arrays["ub"], dtype=float),
        metadata=json.loads(str(arrays["metadata_json"])),
    )


def save_qp(problem: QPProblem, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "schema": np.asarray(SCHEMA_QP_V1),
        "name": np.asarray(problem.name),
        "q": problem.q,
        "l": problem.l,
        "u": problem.u,
        "metadata_json": np.asarray(json.dumps(problem.metadata, sort_keys=True)),
    }
    _pack_csr("p", problem.p.tocsr(), arrays)
    _pack_csr("a", problem.a.tocsr(), arrays)
    np.savez_compressed(out, **arrays)


def load_qp(path: str | Path) -> QPProblem:
    with np.load(Path(path), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    schema = str(arrays["schema"])
    if schema != SCHEMA_QP_V1:
        raise ValueError(f"Unsupported QP schema {schema!r}")
    p = _unpack_csr("p", arrays)
    a = _unpack_csr("a", arrays)
    if p is None or a is None:
        raise ValueError("QP artifact is missing P or A")
    return QPProblem(
        name=str(arrays["name"]),
        p=p.tocsc(),
        q=np.asarray(arrays["q"], dtype=float),
        a=a.tocsc(),
        l=np.asarray(arrays["l"], dtype=float),
        u=np.asarray(arrays["u"], dtype=float),
        metadata=json.loads(str(arrays["metadata_json"])),
    )


def save_conic(problem: ConicProblem, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "schema": np.asarray(SCHEMA_CONIC_V1),
        "name": np.asarray(problem.name),
        "q": problem.q,
        "b": problem.b,
        "cone_json": np.asarray(json.dumps(problem.cone, sort_keys=True)),
        "metadata_json": np.asarray(json.dumps(problem.metadata, sort_keys=True)),
    }
    _pack_csr("p", problem.p.tocsr(), arrays)
    _pack_csr("a", problem.a.tocsr(), arrays)
    np.savez_compressed(out, **arrays)


def load_conic(path: str | Path) -> ConicProblem:
    with np.load(Path(path), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    schema = str(arrays["schema"])
    if schema != SCHEMA_CONIC_V1:
        raise ValueError(f"Unsupported conic schema {schema!r}")
    p = _unpack_csr("p", arrays)
    a = _unpack_csr("a", arrays)
    if p is None or a is None:
        raise ValueError("Conic artifact is missing P or A")
    return ConicProblem(
        name=str(arrays["name"]),
        p=p.tocsc(),
        q=np.asarray(arrays["q"], dtype=float),
        a=a.tocsc(),
        b=np.asarray(arrays["b"], dtype=float),
        cone=json.loads(str(arrays["cone_json"])),
        metadata=json.loads(str(arrays["metadata_json"])),
    )
