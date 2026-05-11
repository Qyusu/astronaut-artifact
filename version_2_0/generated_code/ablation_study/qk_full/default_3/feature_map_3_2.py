import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml
from math import ceil, pi, gcd


class mPaMXXZXCZOAFeatureMapV3(BaseFeatureMap):
    """mPaM‑XX/ZX‑CZ‑OA‑V3 feature map.

    Deterministic, qubit-agnostic, linear (non-trainable) embedding with:
      - Affine normalization using mean/std (or median/IQR) with divisor D from kappa set
      - Pairwise-balanced OA cycling via stride search r
      - Mixed two-qubit layer cadence (IsingXX and ZX PauliRot) and CZ brick diffuser
      - Optional sparse Y-parity phase every K blocks
    """

    def __init__(
        self,
        n_qubits: int,
        C: float = 1.5,
        theta_set: Optional[List[float]] = None,  # diffuser two-qubit angles per block
        y_parity_period: int = 7,  # include sparse Y-parity every K blocks
        scaling_mode: str = "meanstd",  # or "iqr"
        mu: Optional[np.ndarray] = None,
        sigma: Optional[np.ndarray] = None,
        med: Optional[np.ndarray] = None,
        iqr: Optional[np.ndarray] = None,
        kappa_scales: Optional[List[float]] = None,  # per-block upload scale set K
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits: number of qubits
            C: redundancy multiplier for number of blocks B = ceil(C*80/(3Q))
            theta_set: cycling two-qubit angles per block (default [pi/16, pi/8, pi/4])
            y_parity_period: cadence for Y-parity block insertion (K, coprime to 16 and 80 recommended)
            scaling_mode: 'meanstd' uses (x-mu)/(D*sigma); 'iqr' uses (x-med)/(D_IQR*IQR)
            mu, sigma: arrays of shape (80,) for mean and std (training fold only); defaults 0/1
            med, iqr: arrays of shape (80,) for median and IQR (training fold only); defaults 0/1
            kappa_scales: list of per-block upload scales K; defaults [1.0]
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.data_dim: int = 80
        self.C: float = float(C)
        self.theta_set: List[float] = (
            theta_set if theta_set is not None else [pi / 16, pi / 8, pi / 4]
        )
        self.y_parity_period: int = int(max(1, y_parity_period))

        # normalization scalars
        self.scaling_mode: str = scaling_mode.lower()
        D = self.data_dim
        self._mu = np.zeros(D, dtype=float) if mu is None else np.asarray(mu, dtype=float).reshape(-1)
        self._sigma = np.ones(D, dtype=float) if sigma is None else np.asarray(sigma, dtype=float).reshape(-1)
        self._med = np.zeros(D, dtype=float) if med is None else np.asarray(med, dtype=float).reshape(-1)
        self._iqr = np.ones(D, dtype=float) if iqr is None else np.asarray(iqr, dtype=float).reshape(-1)
        if self._mu.size != D: self._mu = np.zeros(D, dtype=float)
        if self._sigma.size != D: self._sigma = np.ones(D, dtype=float)
        if self._med.size != D: self._med = np.zeros(D, dtype=float)
        if self._iqr.size != D: self._iqr = np.ones(D, dtype=float)

        # per-block upload scale set K and divisors D from kappa_max
        self.kappa_scales: List[float] = kappa_scales if kappa_scales is not None else [1.0]
        self.kappa_scales = [float(abs(k)) for k in self.kappa_scales if np.isfinite(k)]
        if len(self.kappa_scales) == 0:
            self.kappa_scales = [1.0]
        self.kappa_max: float = float(max(self.kappa_scales))
        self._D_div: int = int(ceil(12.0 * self.kappa_max / pi))
        if self._D_div < 1:
            self._D_div = 1
        self._D_div_iqr: int = int(ceil(1.35 * 12.0 * self.kappa_max / pi))
        if self._D_div_iqr < 1:
            self._D_div_iqr = 1

        # predefine 16 offset pairs P (lexicographic-like deterministic schedule)
        self._P_pairs: List[Tuple[int, int]] = [((3 * k + 1), (5 * k + 2)) for k in range(16)]

    # --------------------- normalization ---------------------
    def _normalize(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < self.data_dim:
            # pad deterministically with zeros if fewer features supplied
            x = np.pad(x, (0, self.data_dim - x.size))
        else:
            x = x[: self.data_dim]
        if self.scaling_mode == "iqr":
            z = (x - self._med) / (self._D_div_iqr * np.maximum(self._iqr, 1e-12))
        else:
            z = (x - self._mu) / (self._D_div * np.maximum(self._sigma, 1e-12))
        # ensure finite values to avoid downstream numerical warnings
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return z

    # --------------------- OA scheduling helpers ---------------------
    def _L_b(self, b: int, q: int, D: int, r: int) -> int:
        # L_b(q) = (o_b + r*q) mod D with o_b=(11*b) mod D
        return int(((11 * b) + (r * q)) % D)

    def _offset_pair(self, b: int, D: int) -> Tuple[int, int]:
        d1_raw, d2_raw = self._P_pairs[b % len(self._P_pairs)]
        return int(d1_raw % D), int(d2_raw % D)

    def _role_perm(self, b: int) -> Tuple[int, int, int]:
        # cyclic role rotation index order for (sigma, tau, tau2)
        r = b % 3
        if r == 0:
            return (0, 1, 2)
        if r == 1:
            return (1, 2, 0)
        return (2, 0, 1)

    def _choose_stride(self, D: int, Q: int, B: int) -> int:
        # search r in [1..D-1] with gcd(r,D)=gcd(r,Q)=1 minimizing variance of pair co-occurrence
        candidates = [r for r in range(1, D) if gcd(r, D) == 1 and gcd(r, max(1, Q)) == 1]
        if not candidates:
            candidates = list(range(1, D))
        best_r = candidates[0]
        best_var = None
        for r in candidates:
            var = self._cooccurrence_variance(D, Q, B, r)
            if best_var is None or var < best_var or (np.isclose(var, best_var) and r < best_r):
                best_var = var
                best_r = r
        return int(best_r)

    def _cooccurrence_variance(self, D: int, Q: int, B: int, r: int) -> float:
        # build M2 matrix counting pair co-occurrences across roles in each block
        M2 = np.zeros((D, D), dtype=float)
        for b in range(B):
            d1, d2 = self._offset_pair(b, D)
            perm = self._role_perm(b)
            S_block = set()
            for q in range(Q):
                base = self._L_b(b, q, D, r)
                j_sigma = base
                j_tau = (base + d1) % D
                j_tau2 = (base + d2) % D
                roles = [j_sigma, j_tau, j_tau2]
                # after role permutation, take union set for the block exposure
                S_block.update({roles[perm[0]], roles[perm[1]], roles[perm[2]]})
            S_list = sorted(list(S_block))
            for i_idx in range(len(S_list)):
                i = S_list[i_idx]
                for j_idx in range(i_idx + 1, len(S_list)):
                    j = S_list[j_idx]
                    M2[i, j] += 1.0
                    M2[j, i] += 1.0
        # variance over upper triangle excluding diagonal
        triu = M2[np.triu_indices(D, k=1)]
        if triu.size == 0:
            return 0.0
        return float(np.var(triu))

    # --------------------- small circuit primitives ---------------------
    def _cz_brick(self, wires: List[int], offset: int = 0) -> None:
        Q = len(wires)
        start = offset % 2
        for i in range(start, Q - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])
        if (Q % 2 == 1) and (offset == 1):
            qml.CZ(wires=[wires[-1], wires[0]])

    def _xx_ring(self, wires: List[int], theta: float) -> None:
        Q = len(wires)
        if Q < 2:
            return
        for i in range(Q):
            qml.IsingXX(phi=float(theta), wires=[wires[i], wires[(i + 1) % Q]])

    def _zx_ring(self, wires: List[int], theta: float) -> None:
        # ZX rotation via PauliRot on adjacent pairs
        Q = len(wires)
        if Q < 2:
            return
        for i in range(Q):
            qml.PauliRot(theta=float(theta), pauli_word="ZX", wires=[wires[i], wires[(i + 1) % Q]])

    def _parity_compute(self, subset: List[int], leader: int) -> None:
        for w in subset:
            if w == leader:
                continue
            qml.CNOT(wires=[w, leader])

    def _parity_uncompute(self, subset: List[int], leader: int) -> None:
        for w in reversed(subset):
            if w == leader:
                continue
            qml.CNOT(wires=[w, leader])

    def _to_Y_basis_Z_diag(self, wires: List[int]) -> None:
        # Conjugation U such that U Y U^\dagger = Z; one choice: U = H S^\dagger
        for w in wires:
            qml.Hadamard(wires=w)
            qml.adjoint(qml.S)(wires=w)

    def _from_Y_basis_Z_diag(self, wires: List[int]) -> None:
        for w in reversed(wires):
            qml.S(wires=w)
            qml.Hadamard(wires=w)

    # --------------------- main feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return
        wires = list(range(Q))
        D = self.data_dim

        # normalized, leakage-safe linear features z
        z = self._normalize(x)

        # number of blocks
        B = int(ceil(self.C * D / max(1, 3 * Q)))
        if B < 1:
            B = 1

        # choose stride r for OA schedule
        r = self._choose_stride(D, Q, B)

        # grouped parity size
        k_Z = int(ceil(Q / 4)) if Q >= 2 else 1

        for b in range(B):
            # per-block upload scale
            alpha_b = float(self.kappa_scales[b % len(self.kappa_scales)])

            # role scheduling
            d1, d2 = self._offset_pair(b, D)
            perm = self._role_perm(b)

            # local single-qubit uploads per wire
            for q in range(Q):
                base = self._L_b(b, q, D, r)
                j_sigma = base
                j_tau = (base + d1) % D
                j_tau2 = (base + d2) % D
                roles = [j_sigma, j_tau, j_tau2]
                # apply role permutation for (sigma, tau, tau2)
                js, jt, jt2 = roles[perm[0]], roles[perm[1]], roles[perm[2]]
                # RY on sigma, RZ on tau
                qml.RY(phi=float(alpha_b * z[js]), wires=wires[q])
                qml.RZ(phi=float(alpha_b * z[jt]), wires=wires[q])

            # grouped Z-parity phase using star tree on k_Z groups
            if Q >= 2:
                groups: List[List[int]] = [[] for _ in range(k_Z)]
                for idx, w in enumerate(wires):
                    groups[idx % k_Z].append(w)
                for g_idx, grp in enumerate(groups):
                    if len(grp) == 0:
                        continue
                    leader = grp[(b + g_idx) % len(grp)]
                    # accumulate angle over mapped jt2 indices of the group's qubits
                    angle = 0.0
                    for q in grp:
                        base = self._L_b(b, q, D, r)
                        j_tau2 = (base + d2) % D
                        # after permutation, tau2 index is roles[perm[2]]
                        # reconstruct the permuted mapping
                        roles = [base, (base + d1) % D, (base + d2) % D]
                        jt2_eff = roles[perm[2]]
                        angle += float(alpha_b * z[jt2_eff])
                    self._parity_compute(grp, leader)
                    qml.RZ(phi=angle, wires=leader)
                    self._parity_uncompute(grp, leader)

            # sparse Y-parity phase every K blocks
            if (b % max(1, self.y_parity_period)) == 0 and Q >= 2:
                s = max(1, k_Z)
                S_b = [(b + t) % Q for t in range(s)]
                leader_y = S_b[0]
                # build an independent offset for Y-parity to avoid alignment
                dY = (29 * b + 7) % D
                angle_y = 0.0
                for j_loc in range(len(S_b)):
                    base = self._L_b(b, j_loc, D, r)
                    jY = (base + dY) % D
                    angle_y += float(alpha_b * z[jY])
                self._to_Y_basis_Z_diag(S_b)
                self._parity_compute(S_b, leader_y)
                qml.RZ(phi=angle_y, wires=leader_y)
                self._parity_uncompute(S_b, leader_y)
                self._from_Y_basis_Z_diag(S_b)

            # diffuser: H, CZ brick, G_b, CZ brick, H
            for w in wires:
                qml.Hadamard(wires=w)
            self._cz_brick(wires, offset=0)
            theta_b = float(self.theta_set[b % len(self.theta_set)])
            if (b % 2) == 0:
                self._xx_ring(wires, theta=theta_b)
            else:
                self._zx_ring(wires, theta=theta_b)
            self._cz_brick(wires, offset=1)
            for w in wires:
                qml.Hadamard(wires=w)

        # No measurements here
