import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple
import math


class IDAX2AxisPermLatinAnalyticDP(BaseFeatureMap):
    """IDAX-2Axis-PermLatin-Analytic-DP feature map.

    Two-axis linear encoders (Z/Y) with affine-permutation Latin scheduling,
    per-sample safety scaling, and phase-bank diagonal ZZ phases.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of repeated 2-axis blocks. Default: 4
        gamma (float, optional): safety margin for angle bounding in (0,1]. Default: 0.85
        ent_strength (float, optional): ZZ ring entangler strength per ring (PauliRot angle = 2*ent_strength). Default: 0.9
        kappa (float, optional): phase-bank strength (feature phase on ZZ edges). Default: 0.18
        seed (int, optional): deterministic seed placeholder (no randomness used by default). Default: 11
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        gamma: float = 0.85,
        ent_strength: float = 0.9,
        kappa: float = 0.18,
        seed: int = 11,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = int(layers)
        self.gamma: float = float(gamma)
        self.ent_strength: float = float(ent_strength)
        self.kappa: float = float(kappa)
        self.seed: int = int(seed)

        # caches per input dimension d
        self._banks: Dict[int, Dict[str, np.ndarray]] = {}
        self._sched: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}

    # --------------- math utilities ---------------
    @staticmethod
    def _next_pow2(n: int) -> int:
        return 1 << (n - 1).bit_length()

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1.0]])
        h2 = IDAX2AxisPermLatinAnalyticDP._hadamard(n // 2)
        top = np.concatenate([h2, h2], axis=1)
        bot = np.concatenate([h2, -h2], axis=1)
        H = np.concatenate([top, bot], axis=0)
        return H / math.sqrt(n)

    @staticmethod
    def _dct2(n: int) -> np.ndarray:
        k = np.arange(n).reshape(-1, 1)
        m = np.arange(n).reshape(1, -1)
        C = np.sqrt(2.0 / n) * np.cos(np.pi * (m + 0.5) * k / n)
        C[0, :] = 1.0 / np.sqrt(n)
        return C

    @staticmethod
    def _units_sorted(n: int) -> List[int]:
        return [u for u in range(1, n) if math.gcd(u, n) == 1]

    @staticmethod
    def _mult_order(a: int, n: int) -> int:
        # multiplicative order of a mod n (a, n) = 1
        if math.gcd(a, n) != 1:
            return 0
        # naive search up to n (sufficient for our small n ~ 80)
        x = 1
        for t in range(1, n + 1):
            x = (x * a) % n
            if x == 1:
                return t
        return n

    @staticmethod
    def _svd_procrustes_rows(W_raw: np.ndarray) -> np.ndarray:
        U, _, Vt = np.linalg.svd(W_raw, full_matrices=False)
        return U @ Vt

    # --------------- banks (W, V, U) ---------------
    def _build_banks(self, d: int) -> None:
        if d in self._banks:
            return
        # V: DCT-II rows (orthonormal)
        V = self._dct2(d)
        # W: incoherent to V via Hadamard-DCT mixing + Procrustes orthonormalization
        N = self._next_pow2(d)
        HN = self._hadamard(N)
        H_block = HN[:d, :d]
        W_raw = H_block @ V.T  # mix bases to reduce coherence
        W = self._svd_procrustes_rows(W_raw)
        # U (phase bank rows): use Hadamard-like incoherent rows projected and orthonormalized
        U_raw = H_block.copy()
        U = self._svd_procrustes_rows(U_raw)
        self._banks[d] = {"W": W, "V": V, "U": U}

    # --------------- scheduling & permutations ---------------
    def _choose_integers(self, d: int) -> Tuple[int, int, int, int, int, int]:
        units = self._units_sorted(d)
        if not units:
            return 1, 1, 1, 1, 1, 1
        # pick alpha with maximal multiplicative order
        orders = [(self._mult_order(a, d), a) for a in units]
        alpha_best = min([a for _, a in orders])
        ord_max = max(o for o, _ in orders)
        for o, a in orders:
            if o == ord_max:
                alpha_best = min(alpha_best, a)
        # pick s_A similarly
        s_best = alpha_best
        # pick beta coprime small
        for b in [1, 3, 7, 9, 11, 13, 17, 19]:
            if math.gcd(b, d) == 1:
                beta_best = b
                break
        else:
            beta_best = 1
        # pick t_Z, t_Y coprime to d
        for t in [11, 13, 17, 19, 23, 29, 31, 37]:
            if math.gcd(t, d) == 1:
                t_Z = t
                break
        else:
            t_Z = 1
        for t in [13, 11, 17, 19, 23, 29, 31, 37]:
            if math.gcd(t, d) == 1:
                t_Y = t
                break
        else:
            t_Y = 1
        # Using distinct s for Z and Y if possible
        s_alt = s_best
        for a in units:
            if a != s_best and self._mult_order(a, d) == ord_max:
                s_alt = a
                break
        return alpha_best, beta_best, s_best, s_alt, t_Z, t_Y

    def _build_schedule(self, d: int, Q: int) -> Dict[str, np.ndarray]:
        key = (d, Q)
        if key in self._sched:
            return self._sched[key]

        units = self._units_sorted(d) or [1]
        slopes = np.array([units[i % len(units)] for i in range(self.layers)], dtype=int)
        alpha, beta, sZ, sY, tZ, tY = self._choose_integers(d)

        # Latin scheduling indices
        idx_Z = np.zeros((self.layers, Q), dtype=int)
        idx_Y = np.zeros((self.layers, Q), dtype=int)
        for ell in range(self.layers):
            a = int(slopes[ell])
            bZ = (ell * tZ) % d
            bY = (ell * tY) % d
            for q in range(Q):
                idx_Z[ell, q] = (sZ * (a * q + bZ)) % d
                idx_Y[ell, q] = (sY * (a * q + bY)) % d

        # Affine permutations per layer for columns/features
        perm_Z = np.zeros((self.layers, d), dtype=int)
        perm_Y = np.zeros((self.layers, d), dtype=int)
        for ell in range(self.layers):
            # y[j] = x[(alpha*j + beta*ell) % d]
            perm_Z[ell, :] = (alpha * np.arange(d) + beta * ell) % d
            # use a distinct affine for Y if possible (alpha^3 mod d as variant)
            alphaY = pow(alpha, 3, d) if math.gcd(alpha, d) == 1 else alpha
            perm_Y[ell, :] = (alphaY * np.arange(d) + beta * ell) % d

        sched = {
            "slopes": slopes,
            "idx_Z": idx_Z,
            "idx_Y": idx_Y,
            "perm_Z": perm_Z,
            "perm_Y": perm_Y,
            "alpha": np.array([alpha], dtype=int),
            "beta": np.array([beta], dtype=int),
            "sZ": np.array([sZ], dtype=int),
            "sY": np.array([sY], dtype=int),
            "tZ": np.array([tZ], dtype=int),
            "tY": np.array([tY], dtype=int),
        }
        self._sched[key] = sched
        return sched

    # --------------- entangler ---------------
    def _ring_zz(self, strength: float) -> None:
        Q = self.n_qubits
        for q in range(Q):
            qn = (q + 1) % Q
            qml.PauliRot(theta=2.0 * float(strength), pauli_word="ZZ", wires=[q, qn])

    # --------------- feature map ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        Q = self.n_qubits
        L = self.layers

        # build/cached resources
        self._build_banks(d)
        banks = self._banks[d]
        W = banks["W"]  # (d x d)
        V = banks["V"]  # (d x d)
        U = banks["U"]  # (d x d)
        sched = self._build_schedule(d, Q)
        idx_Z = sched["idx_Z"]
        idx_Y = sched["idx_Y"]
        perm_Z = sched["perm_Z"]
        perm_Y = sched["perm_Y"]

        # preprocess: center and conservative L2 rescaling
        x_c = x.astype(float) - 0.5
        norm = float(np.linalg.norm(x_c))
        if norm > 0.0:
            cap = 0.5 * math.sqrt(d)
            scale = min(1.0, cap / norm)
            x_c = x_c * scale

        # compute raw angles for all (ell,q)
        cz = 2.0 * np.pi / math.sqrt(d)
        cy = 1.0 * np.pi / math.sqrt(d)

        thetaZ_raw = np.zeros((L, Q))
        thetaY_raw = np.zeros((L, Q))
        # phase-bank raw on edges (L, Q)
        phiZ_raw = np.zeros((L, Q))
        phiY_raw = np.zeros((L, Q))

        for ell in range(L):
            xZ = x_c[perm_Z[ell]]
            xY = x_c[perm_Y[ell]]
            for q in range(Q):
                iZ = int(idx_Z[ell, q])
                iY = int(idx_Y[ell, q])
                thetaZ_raw[ell, q] = cz * float(W[iZ, :].dot(xZ))
                thetaY_raw[ell, q] = cy * float(V[iY, :].dot(xY))
                # phase-bank use U with same indices (edge-local feature)
                phiZ_raw[ell, q] = self.kappa * float(U[iZ, :].dot(xZ))
                phiY_raw[ell, q] = self.kappa * float(U[iY, :].dot(xY))

        # safety scaling s(x) so that angles stay within gamma margins
        max_abs_z = float(np.max(np.abs(thetaZ_raw))) if thetaZ_raw.size else 0.0
        max_abs_y = float(np.max(np.abs(thetaY_raw))) if thetaY_raw.size else 0.0
        s_list = [1.0]
        if max_abs_z > 1e-12:
            s_list.append(self.gamma * np.pi / max_abs_z)
        if max_abs_y > 1e-12:
            s_list.append((self.gamma * np.pi / 2.0) / max_abs_y)
        s = float(min(s_list))
        thetaZ = s * thetaZ_raw
        thetaY = s * thetaY_raw
        # keep phase-bank modest; optionally apply same s for extra safety
        phiZ = s * phiZ_raw
        phiY = s * phiY_raw

        # build circuit
        for ell in range(L):
            # Z-axis encoder: RZ with Latin indices and affine-permuted features
            for q in range(Q):
                qml.RZ(phi=float(thetaZ[ell, q]), wires=q)
            # Phase-bank diagonal ZZ phases on edges (before entangler/mixers)
            for q in range(Q):
                qn = (q + 1) % Q
                # PauliRot implements exp(-i * theta/2 * ZZ); set theta=2*phi to realize ~exp(-i*phi*ZZ)
                qml.PauliRot(theta=2.0 * float(phiZ[ell, q]), pauli_word="ZZ", wires=[q, qn])
            # ZZ ring entangler
            self._ring_zz(strength=self.ent_strength)
            # Mixer that does not commute with Z phases
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)

            # Y-axis encoder
            for q in range(Q):
                qml.RY(phi=float(thetaY[ell, q]), wires=q)
            # Phase-bank again for Y section
            for q in range(Q):
                qn = (q + 1) % Q
                qml.PauliRot(theta=2.0 * float(phiY[ell, q]), pauli_word="ZZ", wires=[q, qn])
            # Entangler
            self._ring_zz(strength=self.ent_strength)
            # Mixer (RY keeps non-commutation with ZZ and Z phases as well)
            for q in range(Q):
                qml.RY(phi=np.pi / 2.0, wires=q)

        # no measurements here
