import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple


class MSkZzPrbDdbFeatureMap(BaseFeatureMap):
    """MSk‑ZZ‑PRB‑DDB feature map.

    Rule-invariant multiscale ZZ with per-k budgets, deterministic tiler, incommensurate
    fixed-phase ZZ pre-block, and orthogonal single-qubit banks. Works for any number of
    qubits and any input dimension d=len(x).

    Defaults target high accuracy on n_qubits=10, d=80.

    Args:
        n_qubits (int): number of qubits.
        n_layers (Optional[int]): depth; if None, computed from ref_cycles via the
            canonical activation-truncation protocol. Defaults to None.
        ref_cycles (int): R in T_ref = d * R. Used only when n_layers is None. Defaults to 2.
        step_s (int): coprime step s for tiler (idx and starts). Defaults to 3.
        S_ZZ (float): total squared L2 budget for ZZ channel. Defaults to 1.0 (medium).
        per_k_values (Optional[Tuple[int, ...]]): multiscale block sizes k. Defaults to (2, 8, 20).
        per_k_weighting (str): how to distribute per-k energy. 'propto_k' or 'equal'. Defaults to 'propto_k'.
        gamma_rx (float): fixed RX mixer angle per layer. Defaults to 0.12.
        m_dense_z (int): rows in dense bank for Z-channel single-qubit signal. Defaults to 24.
        m_dense_y (int): rows in dense bank for Y-channel single-qubit signal. Defaults to 24.
        S_Z (float): squared L2 budget for Z-channel bank. Defaults to 0.25.
        S_Y (float): squared L2 budget for Y-channel bank. Defaults to 0.25.
        seed (Optional[int]): RNG seed for deterministic auxiliary choices. Defaults to 1337.
    """

    # Fixed angles for incommensurate pre-ZZ per layer
    _PHI_SET = (
        np.pi * (np.sqrt(2.0) - 1.0),
        0.5 * np.pi * (np.sqrt(3.0) - 1.0),
        2.0 * np.pi / (1.0 + np.sqrt(5.0)),
    )

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        ref_cycles: int = 2,
        step_s: int = 3,
        S_ZZ: float = 1.0,
        per_k_values: Optional[Tuple[int, ...]] = None,
        per_k_weighting: str = "propto_k",
        gamma_rx: float = 0.12,
        m_dense_z: int = 24,
        m_dense_y: int = 24,
        S_Z: float = 0.25,
        S_Y: float = 0.25,
        seed: Optional[int] = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers_in: Optional[int] = int(n_layers) if n_layers is not None else None
        self.ref_cycles: int = int(ref_cycles)
        self.step_s: int = int(step_s)
        self.S_ZZ: float = float(S_ZZ)
        self.per_k_values: Tuple[int, ...] = per_k_values if per_k_values is not None else (2, 8, 20)
        self.per_k_weighting: str = str(per_k_weighting)
        self.gamma_rx: float = float(gamma_rx)
        self.m_dense_z: int = int(m_dense_z)
        self.m_dense_y: int = int(m_dense_y)
        self.S_Z: float = float(S_Z)
        self.S_Y: float = float(S_Y)
        self.seed: Optional[int] = seed

        # Lazy init containers
        self._is_setup: bool = False
        self._d: Optional[int] = None
        self._n_layers: Optional[int] = None

        # Tiler and matching schedule
        self._k_cycle: Optional[List[int]] = None
        self._gate_list: Optional[List[Tuple[int, int, int]]] = None  # list of (layer, q, q_partner)
        self._layer_gate_indices: Optional[List[np.ndarray]] = None  # indices into rows of H per layer

        # Data Hamiltonians for ZZ
        self._H_rows: Optional[np.ndarray] = None  # shape (B, d)
        self._beta: Optional[np.ndarray] = None  # shape (B,)

        # Dense banks for single-qubit channels
        self._Pz: Optional[np.ndarray] = None  # (m_dense_z, d)
        self._Py: Optional[np.ndarray] = None  # (m_dense_y, d)
        self._alphaz: Optional[np.ndarray] = None  # (m_dense_z,)
        self._alphay: Optional[np.ndarray] = None  # (m_dense_y,)

    # --------------------- utilities ---------------------
    @staticmethod
    def _coprime(a: int, b: int) -> bool:
        return int(np.gcd(a, b)) == 1

    @staticmethod
    def _l2_normalize_row(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v) + 1e-12)
        return v / nrm

    @staticmethod
    def _row_caps_l1(P: np.ndarray) -> np.ndarray:
        # Analytic cap to guarantee |2π α r^T x'| <= π/2 for all x' in [-0.5,0.5]^d
        l1 = np.sum(np.abs(P), axis=1) + 1e-12
        return 1.0 / (2.0 * l1)

    @staticmethod
    def _project_caps_l2(caps: np.ndarray, S_c: float) -> np.ndarray:
        r = float(np.sqrt(max(S_c, 0.0)))
        nrm = float(np.linalg.norm(caps))
        if nrm <= r:
            return caps.copy()
        return caps * (r / (nrm + 1e-12))

    def _ensure_step(self, d: int) -> int:
        s = int(self.step_s)
        if not self._coprime(s, d):
            # find next coprime >= s
            for t in range(s + 1, s + d + 10):
                if self._coprime(t, d):
                    s = t
                    break
        return s

    def _matching_edges_for_layer(self, layer: int) -> List[Tuple[int, int]]:
        # Alternating ring matching
        n = self.n_qubits
        parity = layer % 2
        edges: List[Tuple[int, int]] = []
        if parity == 0:
            for q in range(0, n - 1, 2):
                edges.append((q, (q + 1) % n))
        else:
            for q in range(1, n - 1, 2):
                edges.append((q, (q + 1) % n))
            # wrap pair
            edges.append(((n - 1) % n, 0))
        return edges

    def _build_schedule(self, d: int) -> None:
        # Determine layers
        if self.n_layers_in is None:
            T_ref = d * int(self.ref_cycles)
            self._n_layers = int(np.ceil(T_ref / max(self.n_qubits, 1)))
        else:
            self._n_layers = int(self.n_layers_in)

        # k cycle filtered by d
        base_k = list(self.per_k_values)
        k_vals = [k for k in base_k if k <= d]
        if len(k_vals) == 0:
            k_vals = [min(2, d)]
        self._k_cycle = k_vals

        # Build gate list and layer index mapping
        gate_list: List[Tuple[int, int, int]] = []
        layer_gate_indices: List[np.ndarray] = []
        for l in range(self._n_layers):
            edges = self._matching_edges_for_layer(l)
            start_idx = len(gate_list)
            for (q0, q1) in edges:
                gate_list.append((l, q0, q1))
            idxs = np.arange(start_idx, len(gate_list), dtype=int)
            layer_gate_indices.append(idxs)
        self._gate_list = gate_list
        self._layer_gate_indices = layer_gate_indices

    def _build_H_and_betas(self, d: int) -> None:
        assert self._gate_list is not None and self._k_cycle is not None
        s = self._ensure_step(d)
        B = len(self._gate_list)

        # Assign activation index t = l*n + q for reproducibility
        t_list = []
        for (l, q0, _q1) in self._gate_list:
            t_list.append(l * self.n_qubits + q0)
        t_arr = np.asarray(t_list, dtype=int)

        # Determine k_t by cycling over t
        k_cycle = self._k_cycle
        k_arr = np.array([k_cycle[t % len(k_cycle)] for t in t_arr], dtype=int)

        # Build H rows (unit-L2) using contiguous supports starting at start_t = (t*s) % d
        H = np.zeros((B, d), dtype=float)
        for i in range(B):
            t = int(t_arr[i])
            k = int(k_arr[i])
            start = (t * s) % d
            # contiguous block with wrap
            # fill with 1/sqrt(k) on indices
            val = 1.0 / np.sqrt(float(k))
            for p in range(k):
                H[i, (start + p) % d] += val
            # numerical guard to unit-L2
            H[i] = self._l2_normalize_row(H[i])

        # Per-k budgets S_ZZ,k
        unique_k = sorted(list(set(k_arr)))
        B_k = {k: int(np.sum(k_arr == k)) for k in unique_k}
        if self.per_k_weighting == "equal":
            w_k = {k: 1.0 / float(len(unique_k)) for k in unique_k}
        else:
            # proportional to k
            denom = float(sum(unique_k))
            w_k = {k: float(k) / denom for k in unique_k}
        S_ZZ_k = {k: float(self.S_ZZ) * w_k[k] for k in unique_k}

        # Sequential per-k projection (exact here since caps uniform per k)
        beta = np.zeros(B, dtype=float)
        for k in unique_k:
            idxs = np.where(k_arr == k)[0]
            Bk = max(B_k[k], 1)
            # Projected magnitude per component: ||beta_k||^2 = S_ZZ,k => beta = sqrt(S_ZZ,k/Bk)
            val = float(np.sqrt(max(S_ZZ_k[k], 0.0) / float(Bk)))
            beta[idxs] = val
        self._H_rows = H
        self._beta = beta

    def _dense_bank(self, d: int, m: int, phase: float) -> np.ndarray:
        # Deterministic orthogonal-like rows using cosine with a phase and step s
        s = self._ensure_step(d)
        cols = (s * np.arange(d)) % d
        P = np.zeros((m, d), dtype=float)
        two_pi = 2.0 * np.pi
        for j in range(m):
            ang = two_pi * (j + 1) * (cols / float(d)) + phase
            r = np.cos(ang)
            P[j] = self._l2_normalize_row(r)
        return P

    def _build_single_qubit_banks(self, d: int) -> None:
        rng = np.random.RandomState(self.seed if self.seed is not None else 1337)
        phase_z = 0.123  # fixed deterministic phases
        phase_y = 0.617
        Pz = self._dense_bank(d=d, m=self.m_dense_z, phase=phase_z)
        Py = self._dense_bank(d=d, m=self.m_dense_y, phase=phase_y)

        caps_z = self._row_caps_l1(Pz)
        caps_y = self._row_caps_l1(Py)
        alphaz = self._project_caps_l2(caps_z, self.S_Z)
        alphay = self._project_caps_l2(caps_y, self.S_Y)

        self._Pz, self._Py = Pz, Py
        self._alphaz, self._alphay = alphaz, alphay

    def _lazy_setup(self, d: int) -> None:
        self._d = d
        self._build_schedule(d)
        self._build_H_and_betas(d)
        self._build_single_qubit_banks(d)
        self._is_setup = True

    # --------------------- circuit ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MSk‑ZZ‑PRB‑DDB feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        if (not self._is_setup) or (self._d != d):
            self._lazy_setup(d)

        # Center input
        x_center = x.astype(float) - 0.5

        # Precompute ZZ phases per scheduled gate
        # ϑ = 2π * beta * (h^T x'); IsingZZ expects φ such that exp(-i φ/2 ZZ), so set φ = 2 * ϑ
        proj = self._H_rows @ x_center  # (B,)
        phi_zz = 2.0 * (2.0 * np.pi * self._beta * proj)

        # Precompute single-qubit scalar angles
        z_scalar = 0.0
        y_scalar = 0.0
        if self._Pz is not None and self._Pz.size > 0:
            z_scalar = 2.0 * np.pi * float(np.dot(self._alphaz, self._Pz @ x_center))
        if self._Py is not None and self._Py.size > 0:
            y_scalar = 2.0 * np.pi * float(np.dot(self._alphay, self._Py @ x_center))

        # Global Hadamards in/out (IQP-style sandwich)
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # Layers
        for l in range(self._n_layers):
            # Fixed incommensurate pre-ZZ block on the layer's matching
            phi_fixed = float(self._PHI_SET[l % len(self._PHI_SET)])
            edges = self._matching_edges_for_layer(l)
            for (q0, q1) in edges:
                qml.IsingZZ(phi=phi_fixed, wires=[int(q0), int(q1)])

            # Data-dependent ZZ block following the same matching order
            idxs = self._layer_gate_indices[l]
            for local_i, (q0, q1) in enumerate(edges):
                g_idx = int(idxs[local_i])
                qml.IsingZZ(phi=float(phi_zz[g_idx]), wires=[int(q0), int(q1)])

            # Single-qubit banks (global scalars applied on each qubit)
            for q in range(self.n_qubits):
                qml.RZ(phi=float(z_scalar), wires=q)
                qml.RY(phi=float(y_scalar), wires=q)

            # Mixer
            for q in range(self.n_qubits):
                qml.RX(phi=self.gamma_rx, wires=q)

        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)
