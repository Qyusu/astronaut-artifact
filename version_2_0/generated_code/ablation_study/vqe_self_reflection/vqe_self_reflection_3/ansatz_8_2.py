from typing import Dict, List, Tuple, Optional, cast

import math
import warnings
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

# Silence NumPy 2.0 deprecation warning originating from upstream libraries
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class L1EdgeEchoUntiedPairEchoOVLightRefined(BaseVQEAnsatz):
    """L1 EDGE–ECHO + Untied Pair–Ring + On–Site U; add Minimal Pair Echo on NN and Optional OV‑Light in Layer‑2 (equivariance‑aware refinement).

    Layer order:
      |HF> -> fiber (local RY) -> core (global NN XX/YY)
      -> L1 XY-echo (untied per screened edge)
      -> L1 minimal pair echo on NN ring (untied DoubleExcitation with ZZ echo)
      -> on-site U (RZ on spin pair per spatial orbital; tying optional)
      -> L1 Jastrow (ZZ, tied per distance bin or fully tied)
      -> for l = 2..L: AXY(screened, tied by bins or fully) -> pair(tied) -> OV-light(optional) -> Jastrow(tied)

    Equivariance policy (simple, practical):
      - tie_diagonal controls tying for on-site U and Jastrow blocks
      - tie_screen_bins controls tying for screened AXY bins in layers >= 2
      - tie_ov_bins controls tying for OV-light bins

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian (accessed only via allowed getters)
        L (int): total number of layers (>=1). Default 2.
        mapping (str): fermion-to-qubit mapping label (metadata only). Default 'parity'.
        D_max_power (int|None): number of dyadic distance bins beyond 1. Default None -> min(3, ceil(log2 N)).
        degree_cap_xy (int|None): per-node cap for XY edges (screening). Default adaptive from electrons.
        degree_cap_pair (int): per-spatial cap for pair edges (kept for API). Default 2.
        m_min (int): min per-node degree to ensure coverage. Default 3 (reduced to 2 if N<=12).
        enable_ov_light (bool): include OV-light block in layers >=2 if possible. Default True.
        equivariance_policy (str): {'auto','none','irrep_tie_diagonal'} controlling tying defaults. Default 'auto'.
        tie_diagonal (bool|None): override tying for diagonal blocks (on-site U, Jastrow). Default None -> policy.
        tie_screen_bins (bool|None): override tying for screened AXY bins (l>=2). Default None -> policy.
        tie_ov_bins (bool|None): override tying for OV-light bins. Default None -> True.
        tau (float): screening percentile knob (kept for API). Default 0.8.
        seed (int|None): RNG seed for tiny jitters / echo asymmetry. Default None.
        beta_1 (float): base echo phase for distance 1 in L1 XY echo. Default 0.03.
        echo_delta (float): max magnitude of asymmetry for XY echo tilde phase. Default 0.002.
        zeta_1 (float): minimal pair-echo ZZ phase on NN ring. Default 0.02.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        mapping: str = "parity",
        D_max_power: Optional[int] = None,
        degree_cap_xy: Optional[int] = None,
        degree_cap_pair: int = 2,
        m_min: int = 3,
        enable_ov_light: bool = True,
        equivariance_policy: str = "auto",
        tie_diagonal: Optional[bool] = None,
        tie_screen_bins: Optional[bool] = None,
        tie_ov_bins: Optional[bool] = None,
        tau: float = 0.8,
        seed: Optional[int] = None,
        beta_1: float = 0.03,
        echo_delta: float = 0.002,
        zeta_1: float = 0.02,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
            if ne_act <= 0 or ne_act > self.n_qubits:
                ne_act = int(self.hamiltonian.get_electrons())
        except Exception:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(self.n_qubits, ne_act))

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.mapping: str = mapping
        self.tau: float = float(tau)
        self.degree_cap_pair: int = max(1, int(degree_cap_pair))
        self.enable_ov_light: bool = bool(enable_ov_light)
        self.beta_1: float = float(beta_1)
        self.echo_delta: float = float(echo_delta)
        self.zeta_1: float = float(zeta_1)

        # RNG
        self._rng = qml.numpy.random.default_rng(seed)

        # Distance bins (dyadic: 1,2,4,...) up to limit
        if self.n_qubits <= 1:
            eff_power = 0
        else:
            eff_power = int(math.ceil(math.log2(self.n_qubits)))
        if D_max_power is None:
            D_max_power = min(3, eff_power)
        bins: List[int] = [1]
        for k in range(1, int(D_max_power) + 1):
            d = 2**k
            if d < self.n_qubits:
                bins.append(d)
        self.distance_bins: List[int] = sorted(list({d for d in bins if 1 <= d < self.n_qubits}))
        self.nbins: int = len(self.distance_bins)

        # Adaptive caps
        if degree_cap_xy is None:
            cap = max(2, int(math.floor(self.n_electrons / 6)))
            cap = min(4, cap)
            if self.n_qubits <= 8:
                cap = max(cap, 2)
            degree_cap_xy = cap
        self.degree_cap_xy: int = max(1, int(degree_cap_xy))
        if self.n_qubits <= 12:
            m_min = min(m_min, 2)
        self.m_min: int = max(1, int(m_min))

        # Equivariance-aware tying choices (simple policy)
        if equivariance_policy not in {"auto", "none", "irrep_tie_diagonal"}:
            equivariance_policy = "auto"
        self.equivariance_policy: str = equivariance_policy
        if tie_diagonal is None:
            tie_diagonal = False if equivariance_policy in {"none", "auto"} else True
        if tie_screen_bins is None:
            tie_screen_bins = False if equivariance_policy in {"none", "auto"} else True
        if tie_ov_bins is None:
            tie_ov_bins = True
        self.tie_diagonal: bool = bool(tie_diagonal)
        self.tie_screen_bins: bool = bool(tie_screen_bins)
        self.tie_ov_bins: bool = bool(tie_ov_bins)

        # Build graphs
        self.edges_by_d: Dict[int, List[Tuple[int, int]]] = self._build_distance_edges(self.distance_bins)
        self.xy_edges: List[Tuple[int, int, int]] = self._screen_xy_edges()
        self.xy_edges_by_bin: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.distance_bins}
        for (i, j, d) in self.xy_edges:
            self.xy_edges_by_bin[d].append((i, j))

        # Pair ring over spatial orbitals
        self.n_spatial: int = self.n_qubits // 2
        self.pair_ring_edges: List[Tuple[int, int, int, int]] = self._build_pair_ring()

        # OV-light edges by bins (only distances 1 and 2 within available bins)
        self.ov_bins: List[int] = [d for d in self.distance_bins if d in {1, 2}]
        self.ov_edges_by_bin: Dict[int, List[Tuple[int, int]]] = self._build_ov_light_edges(self.ov_bins)
        self.has_ov: bool = self.enable_ov_light and any(len(v) > 0 for v in self.ov_edges_by_bin.values())

        # XY echo phases per bin with slight asymmetry
        self.beta_by_d: Dict[int, float] = {}
        self.beta_tilde_by_d: Dict[int, float] = {}
        for d in self.distance_bins:
            beta_d = self.beta_1 / math.sqrt(float(d))
            delta_d = float(self._rng.uniform(-self.echo_delta, self.echo_delta))
            self.beta_by_d[d] = beta_d
            self.beta_tilde_by_d[d] = -beta_d + delta_d

        # Parameter layout and counting
        idx = 0
        # fiber
        self.slice_fiber = slice(idx, idx + self.n_qubits)
        idx += self.n_qubits
        # core: two globals
        self.slice_core = slice(idx, idx + 2)
        idx += 2
        # L1 XY-echo untied per edge
        self.slice_xy1 = slice(idx, idx + len(self.xy_edges))
        idx += len(self.xy_edges)
        # L1 pair ring untied per link
        self.slice_pair1 = slice(idx, idx + len(self.pair_ring_edges))
        idx += len(self.pair_ring_edges)
        # on-site U: tied or per spatial
        self.uon_count = 1 if self.tie_diagonal else self.n_spatial
        self.slice_uon = slice(idx, idx + self.uon_count)
        idx += self.uon_count
        # L1 Jastrow: tied or per bin
        self.j1_count = 1 if self.tie_diagonal else self.nbins
        self.slice_jastrow1 = slice(idx, idx + self.j1_count)
        idx += self.j1_count

        # Extra layers (l >= 2)
        self.slices_xy_l: List[slice] = []
        self.slices_pair_l: List[slice] = []
        self.slices_ov_l: List[slice] = []
        self.slices_jastrow_l: List[slice] = []
        self.xy_l_count = 1 if self.tie_screen_bins else self.nbins
        self.ov_l_count = 0
        if self.has_ov:
            self.ov_l_count = 1 if self.tie_ov_bins else len(self.ov_bins)
        self.jl_count = 1 if self.tie_diagonal else self.nbins

        for _ in range(max(0, self.L - 1)):
            # XY screened block
            self.slices_xy_l.append(slice(idx, idx + self.xy_l_count))
            idx += self.xy_l_count
            # pair tied single angle
            self.slices_pair_l.append(slice(idx, idx + 1))
            idx += 1
            # OV-light block
            self.slices_ov_l.append(slice(idx, idx + self.ov_l_count))
            idx += self.ov_l_count
            # Jastrow
            self.slices_jastrow_l.append(slice(idx, idx + self.jl_count))
            idx += self.jl_count

        self.n_params = idx

    def _build_distance_edges(self, bins: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        edges_by_d: Dict[int, List[Tuple[int, int]]] = {d: [] for d in bins}
        N = self.n_qubits
        for d in bins:
            for i in range(0, N - d):
                j = i + d
                edges_by_d[d].append((i, j))
        return edges_by_d

    def _screen_xy_edges(self) -> List[Tuple[int, int, int]]:
        # Simple distance-biased screening with degree caps and m_min coverage
        N = self.n_qubits
        cands: List[Tuple[float, int, int, int]] = []  # (score, i, j, d)
        for d in self.distance_bins:
            for (i, j) in self.edges_by_d[d]:
                center_bias = 1.0 - abs((i + j) / 2.0 - (N - 1) / 2.0) / max(1.0, (N - 1) / 2.0)
                jitter = float(self._rng.uniform(-1e-3, 1e-3))
                score = (1.0 / float(d)) * (0.8 + 0.2 * center_bias) + jitter
                cands.append((score, i, j, d))
        cands.sort(key=lambda x: x[0], reverse=True)

        deg = {w: 0 for w in range(N)}
        chosen: List[Tuple[int, int, int]] = []
        for _, i, j, d in cands:
            if deg[i] < self.degree_cap_xy and deg[j] < self.degree_cap_xy:
                chosen.append((i, j, d))
                deg[i] += 1
                deg[j] += 1
        # ensure minimum degree
        for u in range(N):
            if deg[u] >= self.m_min:
                continue
            for d in self.distance_bins:
                nbrs = []
                v1 = u - d
                v2 = u + d
                if 0 <= v1 < N:
                    nbrs.append(v1)
                if 0 <= v2 < N:
                    nbrs.append(v2)
                for v in nbrs:
                    i, j = (u, v) if u < v else (v, u)
                    if deg[i] < self.degree_cap_xy and deg[j] < self.degree_cap_xy:
                        if (i, j, d) not in chosen:
                            chosen.append((i, j, d))
                            deg[i] += 1
                            deg[j] += 1
                        if deg[u] >= self.m_min:
                            break
                if deg[u] >= self.m_min:
                    break
        chosen.sort(key=lambda x: (x[2], x[0], x[1]))
        return chosen

    def _build_pair_ring(self) -> List[Tuple[int, int, int, int]]:
        P = self.n_spatial
        if P <= 1:
            return []
        edges: List[Tuple[int, int, int, int]] = []
        for s in range(P):
            t = (s + 1) % P
            a0, a1 = 2 * s, 2 * s + 1
            b0, b1 = 2 * t, 2 * t + 1
            edges.append((a0, a1, b0, b1))
        return edges

    def _build_ov_light_edges(self, ov_bins: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        edges: Dict[int, List[Tuple[int, int]]] = {d: [] for d in ov_bins}
        N = self.n_qubits
        occ = int(self.n_electrons)
        if occ <= 0 or occ >= N:
            return edges
        for d in ov_bins:
            for i in range(occ):
                j = i + d
                if j >= occ and j < N:
                    edges[d].append((i, j))
        return edges

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters, shape (n_params,).
        """
        N = self.n_qubits
        # Prepare HF with Ne ones on lowest wires
        for w in range(min(self.n_electrons, N)):
            qml.PauliX(wires=w)

        # Fiber: local RY per qubit
        for i, phi in enumerate(params[self.slice_fiber]):
            qml.RY(phi=phi, wires=i)

        # Core: global NN XX and YY chains
        theta_core_A = params[self.slice_core.start + 0]
        theta_core_B = params[self.slice_core.start + 1]
        for i in range(0, N - 1):
            qml.PauliRot(theta=theta_core_A, pauli_word="XX", wires=[i, i + 1])
        for i in range(0, N - 1):
            qml.PauliRot(theta=theta_core_B, pauli_word="YY", wires=[i, i + 1])

        # L1 XY-echo: untied per screened edge
        if self.slice_xy1.stop > self.slice_xy1.start:
            off = self.slice_xy1.start
            for k, (i, j, d) in enumerate(self.xy_edges):
                beta = self.beta_by_d[d]
                beta_tilde = self.beta_tilde_by_d[d]
                qml.PauliRot(theta=beta, pauli_word="ZZ", wires=[i, j])
                qml.SingleExcitation(phi=params[off + k], wires=[i, j])
                qml.PauliRot(theta=beta_tilde, pauli_word="ZZ", wires=[i, j])

        # L1 minimal pair echo on NN ring (untied), echo on alpha wires (a0,b0)
        if self.slice_pair1.stop > self.slice_pair1.start:
            off = self.slice_pair1.start
            for k, (a0, a1, b0, b1) in enumerate(self.pair_ring_edges):
                qml.PauliRot(theta=self.zeta_1, pauli_word="ZZ", wires=[a0, b0])
                qml.DoubleExcitation(phi=params[off + k], wires=[a0, a1, b0, b1])
                qml.PauliRot(theta=-self.zeta_1, pauli_word="ZZ", wires=[a0, b0])

        # On-site U: RZ on both spins; tied or untied
        if self.slice_uon.stop > self.slice_uon.start:
            if self.tie_diagonal:
                eta = params[self.slice_uon.start] if self.uon_count == 1 else 0.0
                for s in range(self.n_spatial):
                    qml.RZ(phi=eta, wires=2 * s)
                    qml.RZ(phi=eta, wires=2 * s + 1)
            else:
                off = self.slice_uon.start
                for s in range(self.n_spatial):
                    eta = params[off + s]
                    qml.RZ(phi=eta, wires=2 * s)
                    qml.RZ(phi=eta, wires=2 * s + 1)

        # L1 Jastrow ZZ
        if self.slice_jastrow1.stop > self.slice_jastrow1.start:
            if self.tie_diagonal:
                ang = params[self.slice_jastrow1.start] if self.j1_count == 1 else 0.0
                for d in self.distance_bins:
                    for (i, j) in self.edges_by_d[d]:
                        qml.PauliRot(theta=ang, pauli_word="ZZ", wires=[i, j])
            else:
                off = self.slice_jastrow1.start
                for b_idx, d in enumerate(self.distance_bins):
                    ang = params[off + b_idx]
                    for (i, j) in self.edges_by_d[d]:
                        qml.PauliRot(theta=ang, pauli_word="ZZ", wires=[i, j])

        # Screened layers l >= 2
        for l in range(max(0, self.L - 1)):
            # AXY screened: SingleExcitation tied per bin or globally
            s_xy = self.slices_xy_l[l]
            if self.tie_screen_bins:
                ang = params[s_xy.start] if self.xy_l_count == 1 else 0.0
                for d in self.distance_bins:
                    edges_d = self.xy_edges_by_bin.get(d, [])
                    for (i, j) in edges_d:
                        qml.SingleExcitation(phi=ang, wires=[i, j])
            else:
                for b_idx, d in enumerate(self.distance_bins):
                    ang = params[s_xy.start + b_idx]
                    edges_d = self.xy_edges_by_bin.get(d, [])
                    for (i, j) in edges_d:
                        qml.SingleExcitation(phi=ang, wires=[i, j])

            # Pair block tied single angle on ring
            s_pair = self.slices_pair_l[l]
            if s_pair.stop > s_pair.start:
                phi_pair = params[s_pair.start]
                for (a0, a1, b0, b1) in self.pair_ring_edges:
                    qml.DoubleExcitation(phi=phi_pair, wires=[a0, a1, b0, b1])

            # OV-light (optional)
            s_ov = self.slices_ov_l[l]
            if s_ov.stop > s_ov.start and self.has_ov:
                if self.tie_ov_bins:
                    phi_ov = params[s_ov.start] if self.ov_l_count == 1 else 0.0
                    for d in self.ov_bins:
                        for (i, j) in self.ov_edges_by_bin.get(d, []):
                            qml.SingleExcitation(phi=phi_ov, wires=[i, j])
                else:
                    for b_idx, d in enumerate(self.ov_bins):
                        phi_ov = params[s_ov.start + b_idx]
                        for (i, j) in self.ov_edges_by_bin.get(d, []):
                            qml.SingleExcitation(phi=phi_ov, wires=[i, j])

            # Jastrow block
            s_j = self.slices_jastrow_l[l]
            if self.tie_diagonal:
                ang = params[s_j.start] if self.jl_count == 1 else 0.0
                for d in self.distance_bins:
                    for (i, j) in self.edges_by_d[d]:
                        qml.PauliRot(theta=ang, pauli_word="ZZ", wires=[i, j])
            else:
                for b_idx, d in enumerate(self.distance_bins):
                    ang = params[s_j.start + b_idx]
                    for (i, j) in self.edges_by_d[d]:
                        qml.PauliRot(theta=ang, pauli_word="ZZ", wires=[i, j])
