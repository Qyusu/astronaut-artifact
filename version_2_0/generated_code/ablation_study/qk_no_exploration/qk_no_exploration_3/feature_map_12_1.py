import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class FisherTriadRRPentaEcho2AxisQCalOB(BaseFeatureMap):
    """FisherTriad-RR-PentaEcho-2Axis-QCal-OB feature map.

    Design summary:
    - H^{\otimes n} initialization.
    - Two-axis single-qubit encodings per layer: RZ and RY with low-coherence (orthonormal-row) banks.
    - Round-robin pair entanglers with penta-echo (five-axis basis cycling of ZZ via basis changes), partial coverage.
    - Triad ZZZ rotations with data-driven angles.
    - Quantile-style calibration (QCal) to keep angles in a good dynamic range, independent of number of qubits.

    Notes:
    - Works for any number of qubits n >= 1. For n < 2, pair entanglers are skipped; for n < 3, triads are skipped.
    - Input x is expected to be shape (80,) with values in [0.0, 1.0].
    - No measurements are performed in the feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        m_segments: int = 5,
        pair_fraction: float = 0.5,
        triad_density: float = 0.25,
        scale_y: float | None = None,
        scale_z: float | None = None,
        ent_scale: float | None = None,
        triad_scale: float | None = None,
        seed: int = 42,
    ) -> None:
        """Initialize the FisherTriad-RR-PentaEcho-2Axis-QCal-OB feature map.

        Args:
            n_qubits (int): number of qubits
            n_layers (int, optional): number of encoding macro-layers L. Defaults to 2.
            m_segments (int, optional): number of penta-echo segments M per entangling pair. Defaults to 5.
            pair_fraction (float, optional): fraction f of round-robin matchings to cover per layer in [0,1]. Defaults to 0.5.
            triad_density (float, optional): number of triads per layer as ceil(triad_density * n_qubits). Defaults to 0.25.
            scale_y (float | None, optional): global RY scale; if None, calibrated automatically. Defaults to None.
            scale_z (float | None, optional): global RZ scale; if None, calibrated automatically. Defaults to None.
            ent_scale (float | None, optional): global scale for pair entanglers; if None, auto-calibrated. Defaults to None.
            triad_scale (float | None, optional): global scale for triad entanglers; if None, auto-calibrated. Defaults to None.
            seed (int, optional): RNG seed for deterministic banks and permutations. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        self.m_segments: int = int(max(1, m_segments))
        self.pair_fraction: float = float(np.clip(pair_fraction, 0.0, 1.0))
        self.triad_density: float = float(max(0.0, triad_density))
        self.center_x: bool = True  # center inputs around 0.5 for symmetry

        # constants for calibration
        self.input_dim: int = 80
        self.theta_target_y: float = 0.9 * np.pi
        self.theta_target_z: float = 0.7 * np.pi
        self.s_min: float = 1e-3
        self.s_max: float = 1.0
        self.phi_cap: float = np.pi  # clip single-qubit angles
        self.gamma_cap: float = np.pi  # clip pair entangler angles
        self.eta_cap: float = np.pi  # clip triad angles

        # deterministic RNG
        self._rng = np.random.default_rng(seed=seed)

        # Build low-coherence banks for Y and Z axes per layer (orthonormal rows when feasible)
        self.Ay: List[np.ndarray] = []  # list of (n_qubits, 80)
        self.Az: List[np.ndarray] = []  # list of (n_qubits, 80)
        for l in range(self.n_layers):
            self.Ay.append(self._orthonormal_rows(self.n_qubits, self.input_dim, seed + 17 * (2 * l + 1)))
            self.Az.append(self._orthonormal_rows(self.n_qubits, self.input_dim, seed + 17 * (2 * l + 2)))

        # Per-layer scalar calibration factors s_y and s_z (QCal using row-norm and assumed std of x)
        # Assume each x_k ~ Uniform[0,1], centered to [-0.5,0.5] if center_x, so std = 1/sqrt(12)
        std_x = 1.0 / np.sqrt(12.0)
        self.s_y: List[float] = []
        self.s_z: List[float] = []
        for l in range(self.n_layers):
            row_norms_y = np.linalg.norm(self.Ay[l], axis=1)
            row_norms_z = np.linalg.norm(self.Az[l], axis=1)
            # approximate 95th percentile magnitude for dot(a, x_centered) under Normal approx
            sigma_y_med = np.median(row_norms_y) * std_x
            sigma_z_med = np.median(row_norms_z) * std_x
            q95_coeff = 1.645  # ~95th percentile for |N(0,1)|
            s_y_l = self.theta_target_y / (q95_coeff * max(sigma_y_med, 1e-8))
            s_z_l = self.theta_target_z / (q95_coeff * max(sigma_z_med, 1e-8))
            s_y_l = float(np.clip(s_y_l, self.s_min, self.s_max))
            s_z_l = float(np.clip(s_z_l, self.s_min, self.s_max))
            self.s_y.append(s_y_l if scale_y is None else float(scale_y))
            self.s_z.append(s_z_l if scale_z is None else float(scale_z))

        # Entangler scales
        # Heuristic: if phi_y ~ theta_target_y at q95, set gamma target ~0.5 rad and eta target ~0.35 rad
        if ent_scale is None:
            self.ent_scale: float = 0.5 / (self.theta_target_y ** 2)
        else:
            self.ent_scale = float(ent_scale)
        if triad_scale is None:
            self.triad_scale: float = 0.35 / (self.theta_target_y ** 3)
        else:
            self.triad_scale = float(triad_scale)

        # Precompute round-robin matchings for current n_qubits
        self._matchings: List[List[Tuple[int, int]]] = self._round_robin_matchings(self.n_qubits)
        self._n_rounds: int = len(self._matchings)

        # Axis cycle for penta-echo: ZZ -> XX -> YY -> ZX -> XZ
        self._axis_cycle: Tuple[str, ...] = ("ZZ", "XX", "YY", "ZX", "XZ")

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Initial layer: create balanced superposition
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Center inputs if enabled
        if self.center_x:
            x_enc = x.astype(float) - 0.5
        else:
            x_enc = x.astype(float)

        # Iterate layers
        for l in range(self.n_layers):
            Ay = self.Ay[l]
            Az = self.Az[l]
            s_y = self.s_y[l]
            s_z = self.s_z[l]

            # Two-axis single-qubit encodings
            phi_y_list: List[float] = []
            for q in range(self.n_qubits):
                phi_z = float(np.clip(s_z * float(np.dot(Az[q], x_enc)), -self.phi_cap, self.phi_cap))
                phi_y = float(np.clip(s_y * float(np.dot(Ay[q], x_enc)), -self.phi_cap, self.phi_cap))
                qml.RZ(phi_z, wires=q)
                qml.RY(phi_y, wires=q)
                phi_y_list.append(phi_y)

            # Pre-mixing (simple deterministic small twist to diversify layers)
            for q in range(self.n_qubits):
                base = 0.08 * (1 + l)  # small, layer-dependent
                qml.RX(base, wires=q)

            # Round-robin penta-echo pair entanglers with partial coverage
            if self.n_qubits >= 2 and self._n_rounds > 0:
                rounds_to_use = int(np.ceil(self.pair_fraction * self._n_rounds))
                rounds_to_use = max(0, min(rounds_to_use, self._n_rounds))
                # layer-dependent wire rotation (deterministic) to diversify matchings
                shift = (3 * (l + 1)) % self.n_qubits if self.n_qubits > 0 else 0
                for r in range(rounds_to_use):
                    for (i0, j0) in self._matchings[r]:
                        i = (i0 + shift) % self.n_qubits
                        j = (j0 + shift) % self.n_qubits
                        if i == j:
                            continue
                        # data-dependent pair angle
                        gamma_base = self.ent_scale * (phi_y_list[i] * phi_y_list[j])
                        gamma_base = float(np.clip(gamma_base, -self.gamma_cap, self.gamma_cap))
                        if gamma_base == 0.0:
                            continue
                        # penta-echo segments with axis cycling
                        for m in range(self.m_segments):
                            axis = self._axis_cycle[m % len(self._axis_cycle)]
                            self._apply_basis(axis, (i, j))
                            qml.IsingZZ(gamma_base / self.m_segments, wires=[i, j])
                            self._undo_basis(axis, (i, j))

            # Triad ZZZ entanglers (selected deterministically, density-scaled)
            if self.n_qubits >= 3:
                n_triads_target = int(np.ceil(self.triad_density * self.n_qubits))
                if n_triads_target > 0:
                    triads = self._select_triads(layer=l, n=self.n_qubits, k=n_triads_target)
                    for (i, j, k) in triads:
                        eta = self.triad_scale * (phi_y_list[i] * phi_y_list[j] * phi_y_list[k])
                        eta = float(np.clip(eta, -self.eta_cap, self.eta_cap))
                        if eta == 0.0:
                            continue
                        # PauliRot implements exp(-i angle/2 * P). To realize exp(-i eta ZZZ), use angle=2*eta.
                        qml.PauliRot(2.0 * eta, "ZZZ", wires=[i, j, k])

            # Post-mixing (small deterministic twist)
            for q in range(self.n_qubits):
                base = 0.05 * (l + 1)
                qml.RZ(base, wires=q)

    # -------------------------
    # Internal helper routines
    # -------------------------
    def _orthonormal_rows(self, n_rows: int, n_cols: int, seed: int) -> np.ndarray:
        """Create a matrix with approximately orthonormal rows of shape (n_rows, n_cols).
        Uses QR on a tall matrix when n_rows <= n_cols, otherwise row-normalizes a random matrix.
        """
        rng = np.random.default_rng(seed=seed)
        if n_rows <= n_cols:
            A = rng.normal(size=(n_cols, n_rows))  # (n_cols, n_rows)
            Q, _ = np.linalg.qr(A, mode="complete")  # Q: (n_cols, n_cols)
            M = Q[:, :n_rows].T  # (n_rows, n_cols)
        else:
            M = rng.normal(size=(n_rows, n_cols))
            norms = np.linalg.norm(M, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            M = M / norms
        # random sign flips per row to diversify
        signs = rng.choice([-1.0, 1.0], size=(n_rows, 1))
        return M * signs

    def _round_robin_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        """Generate round-robin disjoint pair matchings for n nodes.
        Returns a list of rounds, each a list of (i,j) pairs.
        """
        if n < 2:
            return []
        odd = n % 2 == 1
        players = list(range(n))
        if odd:
            players.append(-1)  # dummy
        N = len(players)
        rounds: List[List[Tuple[int, int]]] = []
        for _ in range(N - 1):
            pairs: List[Tuple[int, int]] = []
            for i in range(N // 2):
                a = players[i]
                b = players[N - 1 - i]
                if a == -1 or b == -1:
                    continue
                if a < b:
                    pairs.append((a, b))
                else:
                    pairs.append((b, a))
            rounds.append(pairs)
            # rotate while keeping first fixed
            players = [players[0]] + [players[-1]] + players[1:-1]
        return rounds

    def _select_triads(self, layer: int, n: int, k: int) -> List[Tuple[int, int, int]]:
        """Select k triads deterministically for a given layer and qubit count.
        Uses co-prime strides to cover space with low overlap.
        """
        triads: List[Tuple[int, int, int]] = []
        if n < 3 or k <= 0:
            return triads
        # choose strides as functions of layer
        s1 = 1 + (layer % max(1, n - 1))
        s2 = 2 + ((2 * layer + 1) % max(1, n - 1))
        used = set()
        q = 0
        attempts = 0
        max_attempts = 5 * n * max(1, k)
        while len(triads) < k and attempts < max_attempts:
            i = q % n
            j = (q + s1) % n
            kq = (q + s2) % n
            t = tuple(sorted((i, j, kq)))
            if len(set(t)) == 3 and t not in used:
                used.add(t)
                triads.append(t)
            q += 1
            attempts += 1
        return triads

    def _apply_basis(self, axis: str, wires: Tuple[int, int]) -> None:
        """Conjugate ZZ to desired two-qubit axis via local basis changes."""
        i, j = wires
        if axis == "ZZ":
            return
        elif axis == "XX":
            qml.Hadamard(wires=i)
            qml.Hadamard(wires=j)
        elif axis == "YY":
            qml.RX(-np.pi / 2.0, wires=i)
            qml.RX(-np.pi / 2.0, wires=j)
        elif axis == "ZX":
            qml.Hadamard(wires=j)
        elif axis == "XZ":
            qml.Hadamard(wires=i)
        else:
            return

    def _undo_basis(self, axis: str, wires: Tuple[int, int]) -> None:
        """Undo basis change applied in _apply_basis."""
        i, j = wires
        if axis == "ZZ":
            return
        elif axis == "XX":
            qml.Hadamard(wires=i)
            qml.Hadamard(wires=j)
        elif axis == "YY":
            qml.RX(np.pi / 2.0, wires=i)
            qml.RX(np.pi / 2.0, wires=j)
        elif axis == "ZX":
            qml.Hadamard(wires=j)
        elif axis == "XZ":
            qml.Hadamard(wires=i)
        else:
            return
