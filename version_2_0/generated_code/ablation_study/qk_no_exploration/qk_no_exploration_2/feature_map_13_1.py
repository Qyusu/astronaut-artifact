import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class TriAxisEPEV14LinZZCalFeatureMap(BaseFeatureMap):
    """TriAxis‑EPE v14‑LinZZ‑Cal feature map (Q‑agnostic).

    Design highlights:
    - Tri-axial singles (RZ, RX, RY) using three fixed Haar-derived orthonormal bases C, U, V.
    - Echoed palindromic ZZ entanglers scheduled via round-robin (Cayley-like) matchings.
    - Deterministic coverage and reproducibility via fixed RNG seeds and index scheduling.

    Args:
        n_qubits (int): Number of qubits (logical slots).
        n_layers (int, optional): Number of echoed palindromic blocks. Defaults to 3.
        single_strength (float, optional): Global singles strength (Λ_B). Defaults to 3.5.
        zz_strength (float, optional): Global ZZ strength (Θ_ZZ). Defaults to 2.0.
        rounds_budget (Optional[int], optional): Number of pairing rounds per layer. If None, set to min(n_qubits-1, 3). Defaults to None.
        basis_seed (int, optional): RNG seed to generate Haar bases. Defaults to 931451.
        hadamard_first (bool, optional): Apply Hadamards before encoding. Defaults to True.

    Notes:
        - Input x must be shape (80,), values in [0,1].
        - All parameters are fixed (non-trainable) and chosen to be robust defaults.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        single_strength: float = 3.5,
        zz_strength: float = 2.0,
        rounds_budget: Optional[int] = None,
        basis_seed: int = 931451,
        hadamard_first: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        self.single_strength: float = float(single_strength)
        self.zz_strength: float = float(zz_strength)
        self.rounds_budget: Optional[int] = rounds_budget
        self.basis_seed: int = int(basis_seed)
        self.hadamard_first: bool = bool(hadamard_first)

        # constants (frozen, not exposed)
        self.input_dim: int = 80
        self._eps: float = 1e-8
        self._clip_rms: float = 4.0  # winsorization multiplier (RMS-based)
        self._scale_global: float = float(np.sqrt(self.input_dim) / 2.0)  # robust global scale
        # fixed axis weights for tri-axial singles (frozen per design)
        self._wz: float = 1.00
        self._wx: float = 0.85
        self._wy: float = 0.85
        # per-layer frozen coefficients (α_t) with mild decay
        self._alpha_singles: np.ndarray = np.array([0.95 ** t for t in range(self.n_layers)], dtype=float)
        self._alpha_zz: np.ndarray = np.array([1.00 * (0.92 ** t) for t in range(self.n_layers)], dtype=float)

        # build deterministic bases C, U, V (80x80 orthonormal)
        self._B_C, self._B_U, self._B_V = self._make_bases(self.input_dim, self.basis_seed)

        # precompute full round-robin pairings (coverage-before-reuse)
        self._pair_rounds: List[List[Tuple[int, int]]] = self._round_robin_pairings(self.n_qubits)
        self._max_rounds: int = len(self._pair_rounds)
        if self.rounds_budget is None:
            self._R: int = min(self._max_rounds, max(1, min(self.n_qubits - 1, 3)))
        else:
            self._R: int = int(max(1, min(self._max_rounds, self.rounds_budget)))

        # deterministic primes and offsets for index scheduling
        self._pC: int = 17
        self._pU: int = 19
        self._pV: int = 23
        self._oC: int = 13
        self._oU: int = 29
        self._oV: int = 43
        self._kCU: int = 7
        self._kV: int = 11

    def _make_bases(self, d: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create three orthonormal bases via Haar-QR with deterministic permutations."""
        rng = np.random.default_rng(seed)
        M = rng.standard_normal((d, d))
        Q, _ = np.linalg.qr(M)
        # enforce right-handedness
        if np.linalg.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        # construct U, V by column permutations of Q (deterministic)
        def permute_cols(A: np.ndarray, shift: int) -> np.ndarray:
            idx = np.roll(np.arange(A.shape[1]), shift)
            return A[:, idx]

        C = Q.copy()
        U = permute_cols(Q, 17)
        V = permute_cols(Q, 37)
        return C.astype(float), U.astype(float), V.astype(float)

    def _round_robin_pairings(self, n: int) -> List[List[Tuple[int, int]]]:
        """Round-robin tournament scheduling producing n-1 rounds (n even) of disjoint pairs.
        Falls back to n rounds for odd n with a dummy bye (ignored).
        """
        if n <= 1:
            return []
        players = list(range(n))
        bye = None
        if n % 2 == 1:
            players.append(-1)  # dummy bye
            bye = -1
            n += 1
        rounds: List[List[Tuple[int, int]]] = []
        for _ in range(n - 1):
            pairs: List[Tuple[int, int]] = []
            for i in range(n // 2):
                a = players[i]
                b = players[n - 1 - i]
                if a != -1 and b != -1:
                    # order pair deterministically (smallest first)
                    pairs.append((a, b) if a < b else (b, a))
            rounds.append(pairs)
            # rotate (circle method)
            # keep players[0] fixed; rotate the rest right by one
            players = [players[0]] + [players[-1]] + players[1:-1]
        return rounds

    def _winsorize_rms(self, v: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(v * v) + self._eps))
        limit = self._clip_rms * rms
        return np.clip(v, a_min=-limit, a_max=limit)

    def _zz_rotation(self, phi: float, i: int, j: int) -> None:
        # Implements exp(-i phi/2 Z_i Z_j) via CNOT-RZ-CNOT
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=phi, wires=j)
        qml.CNOT(wires=[i, j])

    def _select_indices(self, t: int, q: int) -> Tuple[int, int, int]:
        # Deterministic feature indices per layer and qubit for C, U, V
        m = self.input_dim
        idx_c = (self._oC * (t + 1) + self._pC * q) % m
        idx_u = (self._oU * (t + 1) + self._pU * q + self._kCU) % m
        idx_v = (self._oV * (t + 1) + self._pV * q + self._kV) % m
        return idx_c, idx_u, idx_v

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriAxis‑EPE v14‑LinZZ‑Cal feature map.
        The input data is a single sample compressed to 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Optional initial superposition
        if self.hadamard_first:
            for q in range(self.n_qubits):
                qml.H(wires=q)

        # Center and linear projections in fixed bases
        x_centered = (x.astype(float) - 0.5)
        yC = self._B_C @ x_centered
        yU = self._B_U @ x_centered
        yV = self._B_V @ x_centered

        # Standardize and winsorize (RMS-based) with global robust scale
        sC = self._winsorize_rms(yC / self._scale_global)
        sU = self._winsorize_rms(yU / self._scale_global)
        sV = self._winsorize_rms(yV / self._scale_global)

        # Echoed palindromic blocks
        R = self._R
        m = self.input_dim
        for t in range(self.n_layers):
            # Singles (tri-axial)
            a_s = float(self._alpha_singles[t])
            for q in range(self.n_qubits):
                idx_c, idx_u, idx_v = self._select_indices(t, q)
                qml.RZ(phi=a_s * self.single_strength * self._wz * float(sC[idx_c % m]), wires=q)
                qml.RX(phi=a_s * self.single_strength * self._wx * float(sU[idx_u % m]), wires=q)
                qml.RY(phi=a_s * self.single_strength * self._wy * float(sV[idx_v % m]), wires=q)

            # Forward ZZ half (palindrome prefix)
            a_z = float(self._alpha_zz[t])
            for r in range(R):
                pairs = self._pair_rounds[r]
                for (i, j) in pairs:
                    # mix bases deterministically per round
                    sel = r % 3
                    if sel == 0:
                        si = float(sC[self._select_indices(t, i)[0] % m])
                        sj = float(sU[self._select_indices(t, j)[1] % m])
                    elif sel == 1:
                        si = float(sU[self._select_indices(t, i)[1] % m])
                        sj = float(sV[self._select_indices(t, j)[2] % m])
                    else:
                        si = float(sV[self._select_indices(t, i)[2] % m])
                        sj = float(sC[self._select_indices(t, j)[0] % m])
                    sigma = 1.0 if ((i + j + r) % 2 == 0) else -1.0
                    phi = 0.5 * a_z * self.zz_strength * (si + sigma * sj) / np.sqrt(2.0)
                    self._zz_rotation(phi=phi, i=i, j=j)

            # Mid echo-light singles (optional, smaller amplitude)
            echo_coef = 0.5 * a_s
            for q in range(self.n_qubits):
                idx_c = (self._select_indices(t, q)[0] + 3) % m
                idx_u = (self._select_indices(t, q)[1] + 5) % m
                idx_v = (self._select_indices(t, q)[2] + 7) % m
                qml.RZ(phi=echo_coef * self.single_strength * self._wz * float(sC[idx_c]), wires=q)
                qml.RX(phi=echo_coef * self.single_strength * self._wx * float(sU[idx_u]), wires=q)
                qml.RY(phi=echo_coef * self.single_strength * self._wy * float(sV[idx_v]), wires=q)

            # Reverse ZZ half (palindrome suffix)
            for r in reversed(range(R)):
                pairs = self._pair_rounds[r]
                for (i, j) in pairs:
                    sel = r % 3
                    if sel == 0:
                        si = float(sC[self._select_indices(t, i)[0] % m])
                        sj = float(sU[self._select_indices(t, j)[1] % m])
                    elif sel == 1:
                        si = float(sU[self._select_indices(t, i)[1] % m])
                        sj = float(sV[self._select_indices(t, j)[2] % m])
                    else:
                        si = float(sV[self._select_indices(t, i)[2] % m])
                        sj = float(sC[self._select_indices(t, j)[0] % m])
                    sigma = 1.0 if ((i + j + r) % 2 == 0) else -1.0
                    phi = 0.5 * a_z * self.zz_strength * (si + sigma * sj) / np.sqrt(2.0)
                    self._zz_rotation(phi=phi, i=i, j=j)
