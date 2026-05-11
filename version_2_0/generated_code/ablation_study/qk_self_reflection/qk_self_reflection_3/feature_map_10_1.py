import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Iterable, List, Tuple


class OGPSxP235CZLRAXSyncRefined(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ‑LRAX‑Sync (refined) feature map class.

    Linear, non-trainable feature map with grouped non-Clifford layers, CZ brickwork,
    and conjugated multi-Z parity injection. Designed to scale with any qubit count.

    Args:
        n_qubits (int): number of qubits
    """

    # fixed non-trainable constants (scales)
    _ALPHA_Y: float = math.pi / 2.0
    _ALPHA_Z: float = math.pi / (2.0 * math.sqrt(2.0))
    _PHI: float = (1.0 + math.sqrt(5.0)) / 2.0

    def __init__(self, n_qubits: int) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # parity support cycle
        self._parity_steps: Tuple[int, int, int] = (2, 3, 5)
        # modular mapping defaults (adjusted to be coprime where needed at runtime)
        self._r_default: int = 3
        self._Delta_default: int = 7
        self._t_offset: int = 11
        self._delta_default: int = 9
        self._delta_p_default: int = 13
        self._tauS_offset: int = 17
        self._tauS_delta_default: int = 7
        # ring step for tail start progression across blocks (coprime with Q)
        self._rq_default: int = 3

    # ------------------------------ helper utils ------------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    @classmethod
    def _choose_coprime(cls, modulus: int, candidates: Iterable[int], fallback_start: int = 3) -> int:
        for c in candidates:
            if cls._gcd(c, modulus) == 1:
                return c
        # fallback: scan odd integers
        c = max(fallback_start, 3)
        if c % 2 == 0:
            c += 1
        while True:
            if cls._gcd(c, modulus) == 1:
                return c
            c += 2

    @staticmethod
    def _is_power_of_two(n: int) -> bool:
        return n > 0 and (n & (n - 1)) == 0

    # ------------------------- orthonormal transforms -------------------------
    @staticmethod
    def _dct2_ortho(x: np.ndarray) -> np.ndarray:
        """Orthonormal DCT-II (F x F) applied to vector x (length F)."""
        F = x.shape[0]
        y = np.zeros_like(x, dtype=float)
        scale = math.sqrt(2.0 / F)
        for k in range(F):
            c = 1.0 / math.sqrt(2.0) if k == 0 else 1.0
            acc = 0.0
            for n in range(F):
                acc += x[n] * math.cos(math.pi * (n + 0.5) * k / F)
            y[k] = scale * c * acc
        return y

    @classmethod
    def _walsh_hadamard_ortho(cls, x: np.ndarray) -> np.ndarray:
        """Normalized Walsh–Hadamard transform when length is a power of two.
        Falls back to DCT-II if not power of two, maintaining orthonormality.
        """
        F = x.shape[0]
        if not cls._is_power_of_two(F):
            return cls._dct2_ortho(x)
        # in-place FWHT (Hadamard) with 1/sqrt(F) normalization
        y = x.astype(float).copy()
        h = 1
        while h < F:
            for i in range(0, F, h * 2):
                for j in range(i, i + h):
                    a = y[j]
                    b = y[j + h]
                    y[j] = a + b
                    y[j + h] = a - b
            h *= 2
        y *= (1.0 / math.sqrt(F))
        return y

    # ------------------------- sign mask (deterministic) ----------------------
    @staticmethod
    def _balanced_signs(block: int, Q: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Deterministic balanced ±1 masks per block for RY, RZ, and parity RZ.
        Uses residue classes modulo 4 for balance.
        """
        sy = np.empty(Q, dtype=float)
        sz = np.empty(Q, dtype=float)
        sp = np.empty(Q, dtype=float)
        for q in range(Q):
            sy[q] = 1.0 if ((1 * q + 2 * block) % 4) < 2 else -1.0
            sz[q] = 1.0 if ((3 * q + block) % 4) < 2 else -1.0
            sp[q] = 1.0 if ((5 * q + 2 * block + 1) % 4) < 2 else -1.0
        return sy, sz, sp

    # --------------------------- index mappings -------------------------------
    def _sigma(self, q: int, b: int, r: int, t: int, Delta: int, F: int) -> int:
        return (r * q + t + b * Delta) % F

    def _tau(self, q: int, b: int, r: int, t: int, Delta: int, F: int, d_b: int, d_b_p: int, Q: int) -> int:
        if b % 2 == 0:
            qp = (q + 1) % Q
            base = self._sigma(q=qp, b=b, r=r, t=t, Delta=Delta, F=F)
            return (base + d_b) % F
        else:
            qm = (q - 1) % Q
            base = self._sigma(q=qm, b=b, r=r, t=t, Delta=Delta, F=F)
            return (base + d_b_p) % F

    def _tau_S(self, q: int, b: int, r: int, tS: int, DeltaS: int, F: int) -> int:
        # simple linear map: like sigma with different offsets
        return (r * q + tS + b * DeltaS) % F

    # --------------------- tail schedule and parity ladders -------------------
    def _choose_rq(self, Q: int) -> int:
        return self._choose_coprime(Q, [self._rq_default, 5, 7, 9, 11])

    def _tails(self, b: int, Q: int, w_b: int, rq: int, s0: int = 0) -> List[int]:
        s_b = (s0 + b * rq) % Q
        count = max(1, Q // w_b)
        return [int((s_b + k * w_b) % Q) for k in range(count)]

    @staticmethod
    def _pairs_even(Q: int) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(0, Q - 1, 2)]

    @staticmethod
    def _pairs_odd(Q: int) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(1, Q - 1, 2)]

    def _apply_Qb(self, b: int, tails: Iterable[int]) -> None:
        for q in tails:
            if b % 2 == 0:
                qml.H(wires=q)
            else:
                qml.S(wires=q)
                qml.H(wires=q)

    def _apply_Qb_dagger(self, b: int, tails: Iterable[int]) -> None:
        for q in tails:
            if b % 2 == 0:
                qml.H(wires=q)
            else:
                qml.H(wires=q)
                qml.adjoint(qml.S)(wires=q)

    def _apply_cz_brickwork(self, b: int, Q: int) -> None:
        even_pairs = self._pairs_even(Q)
        odd_pairs = self._pairs_odd(Q)
        if b % 2 == 0:
            # even -> odd
            for i, j in even_pairs:
                qml.CZ(wires=[i, j])
            for i, j in odd_pairs:
                qml.CZ(wires=[i, j])
        else:
            # odd -> even
            for i, j in odd_pairs:
                qml.CZ(wires=[i, j])
            for i, j in even_pairs:
                qml.CZ(wires=[i, j])

    def _apply_parity_ladder(self, w_b: int, Q: int, b: int, reverse: bool = False) -> None:
        # Build sequence of CNOT layers per w_b.
        layers: List[List[Tuple[int, int]]] = []
        if w_b == 2:
            start = (b % 2)  # orientation gated by block parity
            layer = [(i, i + 1) for i in range(start, Q - 1, 2)]
            layers.append(layer)
        elif w_b == 3:
            L_even = self._pairs_even(Q)
            L_odd = self._pairs_odd(Q)
            layers.extend([L_odd, L_even, L_odd])
        else:  # w_b == 5
            L_even = self._pairs_even(Q)
            L_odd = self._pairs_odd(Q)
            layers.extend([L_odd, L_even, L_odd, L_even, L_odd])
        if reverse:
            layers = list(reversed(layers))
        for layer in layers:
            for c, t in layer:
                qml.CNOT(wires=[c, t])

    # ------------------------------ main circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        # number of blocks (two uploads per qubit per block)
        B = max(1, (F + (2 * Q - 1)) // (2 * Q))
        # choose coprime parameters for index maps
        r = self._choose_coprime(F, [self._r_default, 5, 7, 9, 11, 13])
        Delta = self._choose_coprime(F, [self._Delta_default, 9, 11, 13, 15, 17])
        delta = self._choose_coprime(F, [self._delta_default, 11, 13, 17, 19, 21])
        delta_p = self._choose_coprime(F, [self._delta_p_default, 15, 17, 19, 23, 25])
        DeltaS = self._choose_coprime(F, [self._tauS_delta_default, 9, 11, 13, 15, 17])
        t = self._t_offset
        tS = self._tauS_offset
        rq = self._choose_rq(Q)

        for b in range(B):
            # transforms: even block -> DCT-II, odd block -> WHT (fallback to DCT if needed)
            if b % 2 == 0:
                y_b = self._dct2_ortho(x)
            else:
                y_b = self._walsh_hadamard_ortho(x)

            # parity step and tails
            w_b = self._parity_steps[b % len(self._parity_steps)]
            tails = self._tails(b=b, Q=Q, w_b=w_b, rq=rq, s0=0)
            tail_mask = np.zeros(Q, dtype=bool)
            for q in tails:
                tail_mask[q] = True

            # sign masks per block
            sY, sZ, sP = self._balanced_signs(block=b, Q=Q)

            # precompute block offsets for tau
            d_b = (b * delta) % F
            d_b_p = (b * delta_p) % F

            # --------------------- 1) data upload (non-Clifford) ---------------------
            for q in range(Q):
                sigma_idx = self._sigma(q=q, b=b, r=r, t=t, Delta=Delta, F=F)
                tau_idx = self._tau(q=q, b=b, r=r, t=t, Delta=Delta, F=F, d_b=d_b, d_b_p=d_b_p, Q=Q)
                phi_y = self._ALPHA_Y * sY[q] * float(x[sigma_idx])
                phi_z = self._ALPHA_Z * sZ[q] * float(x[tau_idx])
                qml.RZ(phi=phi_z, wires=q)
                qml.RY(phi=phi_y, wires=q)

            # -------- 2) CZ brickwork with tail Clifford sandwich (Clifford) --------
            self._apply_Qb(b=b, tails=tails)
            self._apply_cz_brickwork(b=b, Q=Q)
            self._apply_Qb_dagger(b=b, tails=tails)

            # ---- 3) Parity conjugation + parity RZ on tails (non-Clifford group) ---
            self._apply_parity_ladder(w_b=w_b, Q=Q, b=b, reverse=True)
            self._apply_Qb_dagger(b=b, tails=tails)

            alpha_p = (math.pi / self._PHI) if (b % 2 == 0) else (math.pi / math.sqrt(7.0))
            for q in range(Q):
                if not tail_mask[q]:
                    continue
                tauS_idx = self._tau_S(q=q, b=b, r=r, tS=tS, DeltaS=DeltaS, F=F)
                phi_p = alpha_p * sP[q] * float(y_b[tauS_idx])
                qml.RZ(phi=phi_p, wires=q)

            self._apply_Qb(b=b, tails=tails)
            self._apply_parity_ladder(w_b=w_b, Q=Q, b=b, reverse=False)
