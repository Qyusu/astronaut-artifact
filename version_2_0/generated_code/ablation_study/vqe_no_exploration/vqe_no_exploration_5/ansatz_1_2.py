from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np


class PCQJAXv12(BaseVQEAnsatz):
    """PC-QJAX v1.2: Cholesky-guided, Measurement-aware Particle-Conserving Jastrow–XY Ansatz

    Implements per-layer unitary:
      U_ell = exp(-i sum_{(p,q) in E_d} gamma_{ell,pq} Z_p Z_q)
              exp(-i sum_p mu_{ell,p} Z_p)
              exp(-i sum_{(i,j) in E_m} beta_{ell,ij} (X_i X_j + Y_i Y_j))

    Practical, device-independent defaults:
      - E_m (XY mixer edges) and E_d (Jastrow ZZ edges) are selected deterministically
        from a distance-decay score ensuring O(N K) sparsity and connectivity.
      - Optional bin-tying to reduce parameter count while preserving physics-based weighting.
      - HF reference state |HF> prepared from active-electron count when available.

    Args:
        device (BaseDevice): quantum device wrapper.
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor (only get_* methods are used).
        L (int, optional): number of layers. Default: 2.
        K_m (int, optional): per-node cap for XY mixer edges. Default: 2.
        K_d (int, optional): per-node cap for ZZ Jastrow edges. Default: 3.
        topology (str, optional): 'linear' or 'ring' distance graph. Default: 'linear'.
        distance_power (float, optional): decay exponent alpha in w_ij ~ 1/dist^alpha. Default: 1.5.
        include_nn_chain (bool, optional): always include nearest-neighbor chain in E_m for connectivity. Default: True.
        tie_params (bool, optional): tie edge parameters by weight bins. Default: True.
        n_bins (int, optional): number of weight bins when tie_params=True. Default: 3.
        weight_rescale (float, optional): global rescale for edge weights applied at runtime to angles. Default: 1.0.
        zphase_rescale (float, optional): global rescale for on-site Z phases. Default: 1.0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        K_m: int = 2,
        K_d: int = 3,
        topology: str = "linear",
        distance_power: float = 1.5,
        include_nn_chain: bool = True,
        tie_params: bool = True,
        n_bins: int = 3,
        weight_rescale: float = 1.0,
        zphase_rescale: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.K_m: int = max(1, int(K_m))
        self.K_d: int = max(1, int(K_d))
        self.topology: str = topology.lower()
        self.distance_power: float = float(distance_power)
        self.include_nn_chain: bool = bool(include_nn_chain)
        self.tie_params: bool = bool(tie_params)
        self.n_bins: int = max(1, int(n_bins))
        self.weight_rescale: float = float(weight_rescale)
        self.zphase_rescale: float = float(zphase_rescale)

        # Deterministic graph construction
        self.E_m: List[Tuple[int, int]] = []  # XY mixer edges
        self.E_d: List[Tuple[int, int]] = []  # ZZ Jastrow edges
        self._w_m: Dict[Tuple[int, int], float] = {}
        self._w_d: Dict[Tuple[int, int], float] = {}
        self._bin_m: Dict[Tuple[int, int], int] = {}
        self._bin_d: Dict[Tuple[int, int], int] = {}

        self._build_graphs_and_bins()

        # Parameter accounting per layer
        if self.tie_params:
            self._B_m: int = max(self._bin_m.values()) + 1 if self._bin_m else 0
            self._B_d: int = max(self._bin_d.values()) + 1 if self._bin_d else 0
        else:
            self._B_m = len(self.E_m)
            self._B_d = len(self.E_d)

        self._per_layer_counts = {
            "beta": self._B_m,        # XY mixer
            "gamma": self._B_d,       # ZZ Jastrow
            "mu": self.n_qubits,      # on-site Z phases
        }
        per_layer_total = self._per_layer_counts["beta"] + self._per_layer_counts["gamma"] + self._per_layer_counts["mu"]
        self.n_params: int = self.L * per_layer_total

    # -------------------- Graph utilities --------------------
    def _dist(self, i: int, j: int, n: int) -> int:
        d = abs(i - j)
        if self.topology == "ring":
            d = min(d, n - d)
        return max(1, d)

    def _score_matrix(self, n: int) -> _np.ndarray:
        # Deterministic distance-decay weights; larger for close-by pairs
        W = _np.zeros((n, n), dtype=float)
        if n <= 1:
            return W
        for i in range(n):
            for j in range(i + 1, n):
                d = self._dist(i, j, n)
                W[i, j] = 1.0 / (float(d) ** self.distance_power)
                W[j, i] = W[i, j]
        if W.max() > 0:
            W = W / W.max()
        return W

    def _select_topK_edges(self, W: _np.ndarray, K: int) -> List[Tuple[int, int]]:
        n = W.shape[0]
        edges: set = set()
        for i in range(n):
            if n <= 1:
                continue
            nbrs = [(W[i, j], i, j) for j in range(n) if j != i]
            nbrs.sort(reverse=True, key=lambda x: x[0])
            for k in range(min(K, len(nbrs))):
                _, a, b = nbrs[k]
                e = (a, b) if a < b else (b, a)
                if e[0] != e[1]:
                    edges.add(e)
        return sorted(edges)

    def _ensure_mixer_connectivity(self, edges: List[Tuple[int, int]], n: int) -> List[Tuple[int, int]]:
        # Add nearest-neighbor chain if requested
        if not self.include_nn_chain or n <= 1:
            return edges
        s = set(edges)
        for i in range(n - 1):
            e = (i, i + 1)
            if e not in s:
                s.add(e)
        return sorted(s)

    def _edge_bins(self, edges: List[Tuple[int, int]], W: _np.ndarray, n_bins: int) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], float]]:
        # Assign edges to quantile bins and return normalized per-edge weights
        if not edges:
            return {}, {}
        vals = _np.array([W[i, j] for (i, j) in edges], dtype=float)
        # guard for constant weights
        if _np.allclose(vals, vals[0]):
            thresholds = [vals[0]] * (n_bins - 1)
        else:
            thresholds = _np.quantile(vals, _np.linspace(0, 1, n_bins + 1)[1:-1]).tolist()
        bins: Dict[Tuple[int, int], int] = {}
        wnorm: Dict[Tuple[int, int], float] = {}
        vmax = float(vals.max()) if vals.size > 0 else 1.0
        vmin = float(vals.min()) if vals.size > 0 else 0.0
        span = max(1e-12, vmax - vmin)
        for (i, j) in edges:
            v = float(W[i, j])
            # normalized weight in [0,1]
            wn = (v - vmin) / span
            wnorm[(i, j)] = wn
            # bin assignment
            b = 0
            while b < len(thresholds) and v > thresholds[b]:
                b += 1
            bins[(i, j)] = min(b, n_bins - 1)
        return bins, wnorm

    def _build_graphs_and_bins(self) -> None:
        n = self.n_qubits
        W = self._score_matrix(n)
        # XY mixer edges
        Em = self._select_topK_edges(W, self.K_m)
        Em = self._ensure_mixer_connectivity(Em, n)
        # ZZ Jastrow edges (can be denser by default)
        Ed = self._select_topK_edges(W, self.K_d)
        # Store
        self.E_m = Em
        self.E_d = Ed
        # Bins and normalized weights
        self._bin_m, self._w_m = self._edge_bins(self.E_m, W, self.n_bins)
        self._bin_d, self._w_d = self._edge_bins(self.E_d, W, self.n_bins)

    # -------------------- Reference preparation --------------------
    def _prepare_hf(self) -> None:
        # Prepare Hartree–Fock reference |1..10..0> using active electrons if available
        n_active_e = self.hamiltonian.get_active_electrons()
        if isinstance(n_active_e, int) and n_active_e > 0:
            n_fill = min(n_active_e, self.n_qubits)
        else:
            n_fill = min(self.hamiltonian.get_electrons(), self.n_qubits)
        for w in range(n_fill):
            qml.X(wires=w)

    # -------------------- Parameter slicing --------------------
    def _layer_param_slices(self, layer_idx: int) -> Tuple[slice, slice, slice]:
        # per-layer contiguous order: [beta | gamma | mu]
        per_beta = self._per_layer_counts["beta"]
        per_gamma = self._per_layer_counts["gamma"]
        per_mu = self._per_layer_counts["mu"]
        per_total = per_beta + per_gamma + per_mu
        base = layer_idx * per_total
        s_beta = slice(base, base + per_beta)
        s_gamma = slice(base + per_beta, base + per_beta + per_gamma)
        s_mu = slice(base + per_beta + per_gamma, base + per_total)
        return s_beta, s_gamma, s_mu

    # -------------------- Circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """PC-QJAX v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat trainable vector with length n_params.
                Per layer ordering: [beta-bin(s)/edge(s), gamma-bin(s)/edge(s), mu (per qubit)].
        """
        N = self.n_qubits
        if N == 0:
            return

        # Reference state
        self._prepare_hf()

        # Helper for parameter access
        for ell in range(self.L):
            s_beta, s_gamma, s_mu = self._layer_param_slices(ell)
            p_beta = params[s_beta]
            p_gamma = params[s_gamma]
            p_mu = params[s_mu]

            # 1) Jastrow ZZ: exp(-i sum gamma_e Z_i Z_j)
            if self.tie_params:
                # bin-indexed parameters scaled by per-edge normalized weights
                for (i, j) in self.E_d:
                    b = self._bin_d[(i, j)] if self._bin_d else 0
                    wn = self._w_d.get((i, j), 1.0)
                    angle = p_gamma[b] * wn * self.weight_rescale
                    # apply unless it's a plain numeric zero
                    if not (isinstance(angle, (int, float, _np.integer, _np.floating)) and angle == 0.0):
                        qml.PauliRot(theta=2.0 * angle, pauli_word="ZZ", wires=[i, j])
            else:
                # per-edge parameters
                for idx, (i, j) in enumerate(self.E_d):
                    wn = self._w_d.get((i, j), 1.0)
                    angle = p_gamma[idx] * wn * self.weight_rescale
                    if not (isinstance(angle, (int, float, _np.integer, _np.floating)) and angle == 0.0):
                        qml.PauliRot(theta=2.0 * angle, pauli_word="ZZ", wires=[i, j])

            # 2) On-site Z phases: exp(-i sum mu_p Z_p)
            for p in range(N):
                mu_p = p_mu[p] * self.zphase_rescale
                if not (isinstance(mu_p, (int, float, _np.integer, _np.floating)) and mu_p == 0.0):
                    qml.RZ(phi=2.0 * mu_p, wires=p)

            # 3) XY mixer: exp(-i sum beta_e (X_i X_j + Y_i Y_j))
            if self.tie_params:
                for (i, j) in self.E_m:
                    b = self._bin_m[(i, j)] if self._bin_m else 0
                    wn = self._w_m.get((i, j), 1.0)
                    beta = p_beta[b] * wn * self.weight_rescale
                    if not (isinstance(beta, (int, float, _np.integer, _np.floating)) and beta == 0.0):
                        qml.PauliRot(theta=2.0 * beta, pauli_word="XX", wires=[i, j])
                        qml.PauliRot(theta=2.0 * beta, pauli_word="YY", wires=[i, j])
            else:
                for idx, (i, j) in enumerate(self.E_m):
                    wn = self._w_m.get((i, j), 1.0)
                    beta = p_beta[idx] * wn * self.weight_rescale
                    if not (isinstance(beta, (int, float, _np.integer, _np.floating)) and beta == 0.0):
                        qml.PauliRot(theta=2.0 * beta, pauli_word="XX", wires=[i, j])
                        qml.PauliRot(theta=2.0 * beta, pauli_word="YY", wires=[i, j])

        # end layers; no measurements here
