import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Sequence, Tuple


class CalEPEOMFAE4cFeatureMap(BaseFeatureMap):
    """CalEPE-OMFAE v4c feature map (Conservative-Angle, Frequency-Active, Echoed-Palindromic).

    Deterministic, dataset-agnostic linear encoding with conservative angle caps and
    de-biased edge selection. Works for any number of qubits and uses a fixed
    logical register size of 80 for input features.

    Args:
        n_qubits (int): number of qubits (wires)
        eta (float, optional): fraction of edges kept for echoed +alpha half; default 0.6
        alpha (float, optional): echo factor for the +alpha half; default 0.6
        lambda_max (float, optional): cap for single-qubit angle scale; default 0.07
        gamma_max (float, optional): cap for ZZ angle scale; default np.pi/4
        theta_single (float, optional): nominal single-qubit base scale; default np.pi/4
        theta_zz (float, optional): nominal ZZ base scale; default np.pi/6
        p_stat (float, optional): representative per-feature scale statistic; default 0.2
        g2 (int, optional): generator (stride) for secondary matching; default 13
        delta_shift (int, optional): per-sublayer index shift; default 1
        s_shift (int, optional): logical index shift across sublayers; default 3
        offset_x (int, optional): logical X-offset for mixing bases; default 40
        frequencies (Optional[Sequence[float]], optional): mixing frequencies; if None, uses [1, 3, sqrt(2), phi]
    """

    def __init__(
        self,
        n_qubits: int,
        eta: float = 0.6,
        alpha: float = 0.6,
        lambda_max: float = 0.07,
        gamma_max: float = float(np.pi / 4.0),
        theta_single: float = float(np.pi / 4.0),
        theta_zz: float = float(np.pi / 6.0),
        p_stat: float = 0.2,
        g2: int = 13,
        delta_shift: int = 1,
        s_shift: int = 3,
        offset_x: int = 40,
        frequencies: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.eta: float = float(eta)
        self.alpha: float = float(alpha)
        self.lambda_max: float = float(lambda_max)
        self.gamma_max: float = float(gamma_max)
        self.theta_single: float = float(theta_single)
        self.theta_zz: float = float(theta_zz)
        self.p_stat: float = float(p_stat)
        self.g2: int = int(g2)
        self.delta_shift: int = int(delta_shift)
        self.s_shift: int = int(s_shift)
        self.offset_x: int = int(offset_x)

        # fixed design constants
        self.Q0: int = 80  # logical feature register size
        self.lambda_min: float = 1e-3
        self.gamma_min: float = 1e-3

        # frequency set
        if frequencies is None:
            phi = (1.0 + np.sqrt(5.0)) / 2.0
            self.frequencies: List[float] = [1.0, 3.0, np.sqrt(2.0), float(phi)]
        else:
            self.frequencies = [float(f) for f in frequencies]
        self.T: int = len(self.frequencies)

        # Precompute per-feature scale tables (deterministic, non-trainable)
        # Robust clipped scales using representative p_stat for both C and U branches
        lam_raw = self.theta_single / self.p_stat
        gam_raw = self.theta_zz / self.p_stat
        lam = np.clip(lam_raw, self.lambda_min, self.lambda_max)
        gam = np.clip(gam_raw, self.gamma_min, self.gamma_max)
        # Same value for all coordinates by default; vectorized for indexing convenience
        self._lambda_vec_y = np.full(self.Q0, lam, dtype=float)
        self._lambda_vec_z = np.full(self.Q0, lam, dtype=float)
        self._gamma_vec_y = np.full(self.Q0, gam, dtype=float)
        self._gamma_vec_z = np.full(self.Q0, gam, dtype=float)

        # Orthonormal transforms C (identity) and U (permutation by multiplier 3 mod 80)
        # C is identity: y = x; U is a fixed orthonormal permutation: z[i] = x[(3*i) mod 80]
        self._U_index = (3 * np.arange(self.Q0, dtype=int)) % self.Q0

    # ---------------------------- helpers ----------------------------
    def _sanitize_input(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self.Q0:
            # zero-pad if shorter than 80
            pad = np.zeros(self.Q0 - x.shape[0], dtype=float)
            x = np.concatenate([x, pad], axis=0)
        elif x.shape[0] > self.Q0:
            x = x[: self.Q0]
        return x

    def _base_sign(self, q: int, r: int) -> int:
        # deterministic balanced sign based on small hash
        return 1 if ((7 * q + 13 * r) % 2) == 0 else -1

    def _cayley_matching(self, n: int, g: int, shift: int) -> List[Tuple[int, int]]:
        # Greedy disjoint pairing using stride g with starting offset shift
        if n <= 1:
            return []
        used = np.zeros(n, dtype=bool)
        pairs: List[Tuple[int, int]] = []
        order = [(shift + k) % n for k in range(n)]
        for q in order:
            if used[q]:
                continue
            r = (q + g) % n
            # try to find an available partner along the stride if needed
            tries = 0
            while (r == q or used[r]) and tries < n:
                r = (r + g) % n
                tries += 1
            if r != q and (not used[r]):
                used[q] = True
                used[r] = True
                pairs.append((q, r))
        return pairs

    def _debiased_keep_indices(self, m: int, eta: float) -> List[int]:
        if m <= 0:
            return []
        k = int(np.floor(float(eta) * float(m)))
        if k <= 0:
            return []
        sel: List[int] = []
        seen = set()
        for j in range(k):
            idx = ((j * m) // k) % m
            if idx not in seen:
                sel.append(idx)
                seen.add(idx)
        # If duplicates reduced count, fill deterministically using coprime stride 17
        a = 17
        j = 0
        while len(sel) < k and j < m:
            cand = (j * a) % m
            if cand not in seen:
                sel.append(cand)
                seen.add(cand)
            j += 1
        return sel

    # -------------------------- feature map --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize and compute branches
        x80 = self._sanitize_input(x)
        y = x80  # C = identity
        z = x80[self._U_index]  # U = fixed permutation

        n = self.n_qubits
        if n <= 0:
            return

        # physical-to-logical index mapping base
        q_phys = np.arange(n, dtype=int)
        q_log = np.mod(q_phys, self.Q0)

        # iterate sublayers (frequencies)
        for t, f_t in enumerate(self.frequencies):
            # logical indices per wire for Z and X branches
            iZ = np.mod(q_log + t * self.s_shift, self.Q0)
            iX = np.mod(q_log + t * self.s_shift + self.offset_x, self.Q0)

            # single-qubit angles (linear in x)
            theta_Z = f_t * self._lambda_vec_y[iZ] * y[iZ]
            theta_X = f_t * self._lambda_vec_z[iX] * z[iX]

            # base and secondary matchings
            shift_t = (t * self.delta_shift) % max(1, n)
            M_t = self._cayley_matching(n=n, g=1, shift=shift_t)
            M2_t = self._cayley_matching(n=n, g=self.g2, shift=shift_t)

            # de-biased selection for echoed set M'_t
            m = len(M_t)
            keep_idx = self._debiased_keep_indices(m=m, eta=self.eta)
            M_prime = [M_t[idx] for idx in keep_idx] if keep_idx else []

            # helper to compute ZZ angle for an edge
            def edge_theta_zz(q: int, r: int) -> float:
                s = self._base_sign(q, r) * ((-1) ** t)
                # indices for this edge use the wire-local iZ/iX maps
                q_idx = iZ[q]
                r_idx = iX[r]
                th = self._gamma_vec_y[q_idx] * y[q_idx] + self._gamma_vec_z[r_idx] * z[r_idx]
                return float(s) * float(th)

            # echoed palindromic structure
            # Left entanglers with +i * (alpha/2) * theta ZZ  -> IsingZZ with phi = -alpha * theta
            for (q, r) in M_prime:
                phi_left = -self.alpha * edge_theta_zz(q, r)
                qml.IsingZZ(phi=float(phi_left), wires=[int(q), int(r)])

            # middle single-qubit rotations
            for q in range(n):
                qml.RZ(phi=float(theta_Z[q]), wires=int(q))
                qml.RX(phi=float(theta_X[q]), wires=int(q))

            # right entanglers with -i * (1/2) * theta ZZ -> IsingZZ with phi = +theta
            for (q, r) in M_t:
                phi_right = edge_theta_zz(q, r)
                qml.IsingZZ(phi=float(phi_right), wires=[int(q), int(r)])

            # closing single-qubit layer (echo)
            for q in range(n):
                qml.RZ(phi=float(theta_Z[q]), wires=int(q))
                qml.RX(phi=float(theta_X[q]), wires=int(q))
