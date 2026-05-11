import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional
from math import pi, gcd


class GACWFeatureMap(BaseFeatureMap):
    """GA‑CW: Golden‑Angle Dithered WHIP with Co‑Prime Chord‑Weaving.

    Non-trainable, linear feature map with:
      - Walsh row projections over 80 PCA features
      - Golden-angle layered scale modulation
      - Ring ZZ entangler and layer-varying co-prime chord ZZ entangler

    Args:
        n_qubits (int): number of qubits Q.
        oversample_gamma (float, optional): oversampling factor for layer count L = ceil(gamma*80/Q).
            Defaults to 1.1.
        delta (float, optional): spread for golden-angle layer scale s_l = 1 + delta*(2*frac(l*tau)-1).
            Defaults to 0.33.
        base_scale (float, optional): global encoding strength multiplier for angles. Defaults to 0.09.
        zeta_ring (float, optional): ring ZZ phase ζ1. Defaults to pi/4.
        zeta_chord (float, optional): chord ZZ base phase ζ2 (before sign modulation). Defaults to pi/6.
        alt_sign (bool, optional): if True, use deterministic alternating sign for chord phase per layer. Defaults to True.

    Notes:
        - Input x must be shape (80,) with values in [0,1].
        - No trainable parameters; deterministic given n_qubits and defaults.
    """

    _DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        oversample_gamma: float = 1.1,
        delta: float = 0.33,
        base_scale: float = 0.09,
        zeta_ring: float = pi / 4.0,
        zeta_chord: float = pi / 6.0,
        alt_sign: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.oversample_gamma: float = float(oversample_gamma)
        self.delta: float = float(delta)
        self.base_scale: float = float(base_scale)
        self.zeta_ring: float = float(zeta_ring)
        self.zeta_chord: float = float(zeta_chord)
        self.alt_sign: bool = bool(alt_sign)

        self._dim: int = self._DIM
        Q = max(1, self.n_qubits)
        # layer count: ensure coverage with optional oversampling
        self.L: int = int(np.ceil(self.oversample_gamma * self._dim / Q))
        self.L = max(1, self.L)

        # Build 80x80 Walsh-like matrix (top-left block of a Sylvester Hadamard), normalized by sqrt(80)
        self._W: np.ndarray = self._build_walsh(self._dim)

        # Precompute constants for entanglers: PennyLane IsingZZ uses exp(-i phi/2 Z⊗Z)
        # Our target is exp(i ζ Z⊗Z) => set phi = -2ζ
        self._phi_ring: float = -2.0 * self.zeta_ring
        self._phi_chord_base: float = -2.0 * self.zeta_chord

        # Precompute Walsh row scheduling parameters
        self._alpha: int = max(1, self._dim // Q)
        self._beta: int = 1

        # Precompute chord distance schedule across layers
        self._d_list: List[int] = self._build_chord_schedule(Q, self.L)

    # ----------------- Helper constructions -----------------
    def _hadamard_power_of_two(self, m: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_walsh(self, dim: int) -> np.ndarray:
        m = 1
        while m < dim:
            m <<= 1
        H = self._hadamard_power_of_two(m).astype(float)
        W = H[:dim, :dim]
        W /= np.sqrt(dim)
        return W

    def _golden_angle_scale(self, layer: int) -> float:
        # layer is 0-based here; GA uses frac((l+1)*tau)
        tau = (np.sqrt(5.0) - 1.0) / 2.0
        frac = ((layer + 1) * tau) % 1.0
        return 1.0 + self.delta * (2.0 * frac - 1.0)

    def _walsh_row_index(self, layer: int, q: int) -> int:
        # r(l,q) = (q + alpha*l + beta*(q*l)) mod 80, with l 0-based
        return int((q + self._alpha * layer + self._beta * (q * layer)) % self._dim)

    # ---- number theory helpers for chord schedule ----
    def _totient(self, n: int) -> int:
        result = n
        p = 2
        nn = n
        while p * p <= nn:
            if nn % p == 0:
                while nn % p == 0:
                    nn //= p
                result -= result // p
            p += 1
        if nn > 1:
            result -= result // nn
        return result

    def _multiplicative_order(self, a: int, n: int) -> int:
        if gcd(a, n) != 1:
            return 0
        # order divides phi(n); naive search is fine for small n
        phi_n = self._totient(n)
        x = 1
        for k in range(1, phi_n + 1):
            x = (x * a) % n
            if x == 1:
                return k
        return 0

    def _primitive_root(self, n: int) -> Optional[int]:
        # find a generator g of the multiplicative group modulo n if cyclic
        phi_n = self._totient(n)
        for g in range(2, n):
            if gcd(g, n) != 1:
                continue
            if self._multiplicative_order(g, n) == phi_n:
                return g
        return None

    def _build_chord_schedule(self, Q: int, L: int) -> List[int]:
        if Q <= 2:
            return [1] * L  # unused placeholder; no chord applied when Q<=2
        # candidate distances co-prime to Q, excluding 1 to avoid duplicating ring
        D = [d for d in range(2, Q) if gcd(d, Q) == 1]
        if not D:
            return [1] * L

        # try multiplicative generator when possible
        g = self._primitive_root(Q)
        d_seq: List[int] = []
        if g is not None:
            # build sequence from powers of g, skipping 1
            cur = g % Q
            seen = set()
            while len(d_seq) < len(D):
                if cur != 1 and cur not in seen:
                    d_seq.append(cur)
                    seen.add(cur)
                cur = (cur * g) % Q
            # tile to length L
            full = []
            idx = 0
            for _ in range(L):
                full.append(d_seq[idx])
                idx = (idx + 1) % len(d_seq)
            return full
        # fallback: choose distances with maximal multiplicative order
        orders = [(d, self._multiplicative_order(d, Q)) for d in D]
        max_ord = max(o for _, o in orders)
        best = [d for d, o in orders if o == max_ord]
        # if still empty (shouldn't), just use D
        base_seq = best if best else D
        full = []
        idx = 0
        for _ in range(L):
            full.append(base_seq[idx])
            idx = (idx + 1) % len(base_seq)
        return full

    # ----------------- Circuit -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the GA‑CW quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        dim = self._dim

        x = np.asarray(x, dtype=float)
        # center data to [-0.5, 0.5]
        x_c = x - 0.5

        for l in range(self.L):
            # layer input superposition
            for q in range(Q):
                qml.Hadamard(wires=q)

            # golden-angle scale for this layer
            s_l = self._golden_angle_scale(l)
            scale = 2.0 * np.pi * self.base_scale * s_l

            # per-qubit linear RZ encoding from Walsh rows
            for q in range(Q):
                r = self._walsh_row_index(layer=l, q=q)
                w_row = self._W[r]  # shape (80,), normalized
                theta = scale * float(np.dot(w_row, x_c))
                qml.RZ(phi=theta, wires=q)

            # ring ZZ entangler
            for q in range(Q):
                q_next = (q + 1) % Q
                if q_next != q:
                    qml.IsingZZ(phi=self._phi_ring, wires=[q, q_next])

            # chord ZZ entangler with deterministic sign modulation
            if Q > 2:
                d_l = self._d_list[l]
                sigma = 1.0
                if self.alt_sign:
                    tau = (np.sqrt(5.0) - 1.0) / 2.0
                    sigma = -1.0 if int(np.floor((l + 1) * tau)) % 2 == 1 else 1.0
                phi_chord = self._phi_chord_base * sigma
                for q in range(Q):
                    q_dst = (q + d_l) % Q
                    if q_dst != q:
                        qml.IsingZZ(phi=phi_chord, wires=[q, q_dst])

            # layer output mixing
            for q in range(Q):
                qml.RX(phi=pi / 2.0, wires=q)
