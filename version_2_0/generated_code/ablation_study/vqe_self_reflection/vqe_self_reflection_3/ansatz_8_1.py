from typing import Dict, List, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class L1EdgeEchoUntiedPairSparseJastrowRefined(BaseVQEAnsatz):
    """L1 EDGE–ECHO + Untied Pair–Ring + On–Site U; then Sparse Jastrow and Screened Anisotropic Layers — refined.

    Layer order:
      |HF> -> fiber (local RY) -> core (global NN XX/YY) -> L1 XY-echo (untied per edge)
      -> untied pair ring (DoubleExcitation on spatial neighbors)
      -> on-site U (tied per spatial orbital: RZ on its two spin wires)
      -> sparse Jastrow ZZ (tied by distance bins)
      -> for l=2..L: screened XY (tied by distance bins) -> tied pair -> Jastrow (tied)

    Notes:
    - The ansatz auto-builds graphs from the number of qubits only (no direct integral access).
    - Distance bins use {1, 2, 4, 8, ...} up to a capped power; edges respect degree caps.
    - Echo phases are fixed hyperparameters (per distance bin) to avoid trivial cancellation.

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian (methods used only via get_* accessors)
        L (int, optional): total depth (>=1). Default 2.
        mapping (str, optional): mapping label (not used functionally, for metadata). Default 'parity'.
        D_max_power (int|None, optional): number of power-of-two distance bins beyond 1. Default None -> min(3, ceil(log2(N))).
        tau (float, optional): screening percentile (kept for API, fallback heuristic used). Default 0.8.
        degree_cap_xy (int|None, optional): max degree per node for XY edges. Default adaptive from electrons.
        degree_cap_pair (int, optional): max pair degree per spatial orbital (kept for API). Default 2.
        m_min (int, optional): min degree per node to ensure coverage. Default 3 (reduced to 2 if N<=12).
        density_K (int, optional): number of subpools for screened layers (deterministic compilation). Default 1.
        seed (int|None, optional): RNG seed for tiny jitters/echo asymmetry. Default None.
        beta_1 (float, optional): base echo phase for distance 1. Default 0.03.
        echo_delta (float, optional): max magnitude of asymmetry per bin for echo tilde phase. Default 0.002.

    Example:
        ansatz = L1EdgeEchoUntiedPairSparseJastrowRefined(device, hamiltonian)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        mapping: str = "parity",
        D_max_power: int | None = None,
        tau: float = 0.8,
        degree_cap_xy: int | None = None,
        degree_cap_pair: int = 2,
        m_min: int = 3,
        density_K: int = 1,
        seed: int | None = None,
        beta_1: float = 0.03,
        echo_delta: float = 0.002,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes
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
        self.density_K: int = max(1, int(density_K))
        self.beta_1: float = float(beta_1)
        self.echo_delta: float = float(echo_delta)

        # Jitter RNG for tiny asymmetries
        self._rng = qml.numpy.random.default_rng(seed)

        # Distance bins: {1, 2, 4, 8, ...}
        if self.n_qubits <= 1:
            eff_power = 0
        else:
            eff_power = int(math.ceil(math.log2(self.n_qubits)))
        if D_max_power is None:
            D_max_power = min(3, eff_power)
        self.distance_bins: List[int] = [1]
        for k in range(1, int(D_max_power) + 1):
            d = 2**k
            if d < self.n_qubits:
                self.distance_bins.append(d)
        # Ensure uniqueness and sorted
        self.distance_bins = sorted(list({d for d in self.distance_bins if 1 <= d < self.n_qubits}))

        # Adaptive defaults
        if degree_cap_xy is None:
            # Δ_XY ≈ min(4, max(2, floor(Ne/6))) with small-N guard
            cap = max(2, int(math.floor(self.n_electrons / 6)))
            cap = min(4, cap)
            if self.n_qubits <= 8:
                cap = max(cap, 2)
            degree_cap_xy = cap
        self.degree_cap_xy: int = max(1, int(degree_cap_xy))
        if self.n_qubits <= 12:
            m_min = min(m_min, 2)
        self.m_min: int = max(1, int(m_min))

        # Build graphs
        self.nn_edges_all: Dict[int, List[Tuple[int, int]]] = self._build_distance_edges(self.distance_bins)
        self.xy_edges: List[Tuple[int, int, int]] = self._screen_xy_edges()
        self.xy_edges_by_bin: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.distance_bins}
        for (i, j, d) in self.xy_edges:
            self.xy_edges_by_bin[d].append((i, j))

        # Pair ring over spatial orbitals (spin-locked pairs: (2k,2k+1))
        self.n_spatial: int = self.n_qubits // 2
        self.pair_edges_ring: List[Tuple[int, int, int, int]] = self._build_pair_ring()

        # Echo phases per bin
        self.beta_by_d: Dict[int, float] = {}
        self.beta_tilde_by_d: Dict[int, float] = {}
        for d in self.distance_bins:
            beta_d = self.beta_1 / math.sqrt(float(d))
            delta_d = float(self._rng.uniform(-self.echo_delta, self.echo_delta))
            self.beta_by_d[d] = beta_d
            self.beta_tilde_by_d[d] = -beta_d + delta_d

        # Parameter layout and counting
        #  - fiber: N
        #  - core: 2 (theta_core_A, theta_core_B)
        #  - L1 XY-echo: len(xy_edges)
        #  - L1 pair ring: len(pair_edges_ring)
        #  - U_on (on-site): n_spatial (tied per spatial orbital)
        #  - L1 Jastrow: len(distance_bins)
        #  - For each extra layer l>=2: XY (nbins) + pair (1) + Jastrow (nbins)
        idx = 0
        self.slice_fiber = slice(idx, idx + self.n_qubits)
        idx += self.n_qubits
        self.slice_core = slice(idx, idx + 2)
        idx += 2
        self.slice_xy1 = slice(idx, idx + len(self.xy_edges))
        idx += len(self.xy_edges)
        self.slice_pair1 = slice(idx, idx + len(self.pair_edges_ring))
        idx += len(self.pair_edges_ring)
        self.slice_uon = slice(idx, idx + self.n_spatial)
        idx += self.n_spatial
        self.nbins = len(self.distance_bins)
        self.slice_jastrow1 = slice(idx, idx + self.nbins)
        idx += self.nbins

        self.slices_xy_l: List[slice] = []
        self.slices_pair_l: List[slice] = []
        self.slices_jastrow_l: List[slice] = []
        for _ in range(max(0, self.L - 1)):
            # XY per bin
            self.slices_xy_l.append(slice(idx, idx + self.nbins))
            idx += self.nbins
            # pair 1 param
            self.slices_pair_l.append(slice(idx, idx + 1))
            idx += 1
            # Jastrow per bin
            self.slices_jastrow_l.append(slice(idx, idx + self.nbins))
            idx += self.nbins

        self.n_params = idx

    def _build_distance_edges(self, bins: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        """All candidate (i,j) pairs grouped by distance bins along a linear wire order."""
        edges_by_d: Dict[int, List[Tuple[int, int]]] = {d: [] for d in bins}
        N = self.n_qubits
        for d in bins:
            for i in range(0, N - d):
                j = i + d
                edges_by_d[d].append((i, j))
        return edges_by_d

    def _screen_xy_edges(self) -> List[Tuple[int, int, int]]:
        """Heuristic XY edge screening using distance priority, degree caps, and m_min coverage.
        Returns a list of (i,j,distance)."""
        N = self.n_qubits
        # Candidate list with simple scores favoring small distance and center connectivity
        cands: List[Tuple[float, int, int, int]] = []  # (score, i, j, d)
        for d in self.distance_bins:
            for (i, j) in self.nn_edges_all[d]:
                # score ~ 1/d with tiny jitter; prefer mid-chain nodes slightly
                center_bias = 1.0 - abs((i + j) / 2.0 - (N - 1) / 2.0) / max(1.0, (N - 1) / 2.0)
                jitter = float(self._rng.uniform(-1e-3, 1e-3))
                s = (1.0 / float(d)) * (0.8 + 0.2 * center_bias) + jitter
                cands.append((s, i, j, d))
        cands.sort(key=lambda x: x[0], reverse=True)

        deg = {w: 0 for w in range(N)}
        chosen: List[Tuple[int, int, int]] = []
        for _, i, j, d in cands:
            if deg[i] < self.degree_cap_xy and deg[j] < self.degree_cap_xy:
                chosen.append((i, j, d))
                deg[i] += 1
                deg[j] += 1
        # Ensure minimum degree for coverage
        if self.m_min > 0:
            for u in range(N):
                if deg[u] >= self.m_min:
                    continue
                # Try to add nearest edges for u
                for d in self.distance_bins:
                    # Prefer neighbors first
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
        # Stable order: by distance then lexicographic
        chosen.sort(key=lambda x: (x[2], x[0], x[1]))
        return chosen

    def _build_pair_ring(self) -> List[Tuple[int, int, int, int]]:
        """Build a ring over spatial orbitals; each spatial orbital is (2k, 2k+1)."""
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

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the refined ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
        """
        N = self.n_qubits
        # Prepare HF |1..1 0..0> with Ne ones on lowest wires
        for w in range(min(self.n_electrons, N)):
            qml.PauliX(wires=w)

        # Fiber: local RY (untied per wire)
        for i, phi in enumerate(params[self.slice_fiber]):
            qml.RY(phi=phi, wires=i)

        # Core: two global angles on NN XX and YY chains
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

        # Untied pair ring (DoubleExcitation per spatial neighbor)
        if self.slice_pair1.stop > self.slice_pair1.start:
            off = self.slice_pair1.start
            for k, (a0, a1, b0, b1) in enumerate(self.pair_edges_ring):
                qml.DoubleExcitation(phi=params[off + k], wires=[a0, a1, b0, b1])

        # On-site U: tie per spatial orbital (RZ on its two spin wires)
        if self.slice_uon.stop > self.slice_uon.start:
            off = self.slice_uon.start
            for s in range(self.n_spatial):
                eta = params[off + s]
                qml.RZ(phi=eta, wires=2 * s)
                qml.RZ(phi=eta, wires=2 * s + 1)

        # L1 Jastrow ZZ tied by distance bins
        if self.slice_jastrow1.stop > self.slice_jastrow1.start:
            off = self.slice_jastrow1.start
            for b_idx, d in enumerate(self.distance_bins):
                ang = params[off + b_idx]
                for (i, j) in self.nn_edges_all[d]:
                    qml.PauliRot(theta=ang, pauli_word="ZZ", wires=[i, j])

        # Screened layers l >= 2
        for l in range(max(0, self.L - 1)):
            # XY block (tied by distance bins)
            s_xy = self.slices_xy_l[l]
            for b_idx, d in enumerate(self.distance_bins):
                ang = params[s_xy.start + b_idx]
                # Deterministic subpooling (density_K) by striding
                edges_d = self.xy_edges_by_bin.get(d, [])
                if self.density_K > 1 and len(edges_d) > 0:
                    # Partition edges into K chunks; apply chunk index = l % K
                    k_idx = l % self.density_K
                    edges_d = edges_d[k_idx::self.density_K]
                for (i, j) in edges_d:
                    qml.SingleExcitation(phi=ang, wires=[i, j])

            # Pair block: single tied angle on the ring
            s_pair = self.slices_pair_l[l]
            if s_pair.stop > s_pair.start:
                phi_pair = params[s_pair.start]
                for (a0, a1, b0, b1) in self.pair_edges_ring:
                    qml.DoubleExcitation(phi=phi_pair, wires=[a0, a1, b0, b1])

            # Jastrow block (tied by distance bins)
            s_j = self.slices_jastrow_l[l]
            for b_idx, d in enumerate(self.distance_bins):
                ang = params[s_j.start + b_idx]
                for (i, j) in self.nn_edges_all[d]:
                    qml.PauliRot(theta=ang, pauli_word="ZZ", wires=[i, j])
