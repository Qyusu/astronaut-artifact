import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple, Dict


class OGPSxP235CZAXRSFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-AX-RS (round-2 refined) feature map class.

    Deterministic, qubit-agnostic feature map implementing:
    - Local uploads RY -> RZ (linear in PCA features)
    - Axis-conjugated parity lift via palindromic CNOT chains with H/SH frames
    - CZ brickwork entanglers sandwiched by a fixed Clifford scrambler
    - DCT-II preprocessing for the parity channel

    Args:
        n_qubits (int): number of qubits (Q)
        blocks (int, optional): number of repeating blocks B. Defaults to 3.
        beta (float, optional): global angle scale multiplier. Defaults to 1.0.
        theta_max (float, optional): clipping threshold for angles. Defaults to 5*np.pi.
    """

    def __init__(self, n_qubits: int, blocks: int = 3, beta: float = 1.0, theta_max: float = 5 * np.pi) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.blocks: int = int(blocks)
        self.beta: float = float(beta)
        self.theta_max: float = float(theta_max)

        # Fixed angle coefficients (non-trainable)
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.alpha_y: float = math.pi / 2.0
        self.alpha_z: float = math.pi / (2.0 * math.sqrt(2.0))
        self.alpha_p: float = math.pi / phi

        # Fixed deterministic mapping/config constants
        self._s0: int = 0  # parity seed base

        # Caches
        self._dct_cache: Dict[int, np.ndarray] = {}
        self._hadamard_cache: Dict[int, np.ndarray] = {}

    # --------------------- Utility builders ---------------------
    @staticmethod
    def _next_power_of_two(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    def _hadamard_matrix(self, n: int) -> np.ndarray:
        """Return Sylvester-type Walsh-Hadamard matrix of order n (n is power of two)."""
        if n in self._hadamard_cache:
            return self._hadamard_cache[n]
        assert n > 0 and (n & (n - 1) == 0), "Hadamard size must be power of two"
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        self._hadamard_cache[n] = H
        return H

    def _dct_ii_orthonormal(self, x: np.ndarray) -> np.ndarray:
        """Compute orthonormal DCT-II of vector x (no external deps)."""
        F = x.size
        if F not in self._dct_cache:
            k = np.arange(F)[:, None]
            n = np.arange(F)[None, :]
            M = np.cos(np.pi * (n + 0.5) * k / F)
            M[0, :] *= 1.0 / math.sqrt(F)
            if F > 1:
                M[1:, :] *= math.sqrt(2.0 / F)
            self._dct_cache[F] = M
        return self._dct_cache[F] @ x

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    @staticmethod
    def _primes_list() -> List[int]:
        return [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]

    def _choose_coprime_prime(self, modulus: int, used: set = None) -> int:
        if used is None:
            used = set()
        for p in self._primes_list():
            if self._gcd(p, modulus) == 1 and p not in used:
                return p
        # fallback: 1 if no prime found (should not happen for typical moduli)
        return 1

    def _apply_Q_b_dagger(self, b: int) -> None:
        # Q_b = H^{⊗Q} (even b) or (S H)^{⊗Q} (odd b)
        # So Q_b^† = H^{⊗Q} (even) or (H S^†)^{⊗Q} (odd)
        for q in range(self.n_qubits):
            qml.H(wires=q)
            if b % 2 == 1:
                qml.adjoint(qml.S)(wires=q)

    def _apply_Q_b(self, b: int) -> None:
        for q in range(self.n_qubits):
            if b % 2 == 1:
                qml.S(wires=q)
            qml.H(wires=q)

    def _apply_parity_palindrome(self, w_step: int, reverse: bool = False) -> None:
        """Apply palindromic CNOT chains along cycles induced by step w_step on a ring of Q wires.
        If reverse is False: apply forward chains; if True: apply reverse (inverse) chains.
        """
        Q = self.n_qubits
        if Q <= 1:
            return
        g = self._gcd(w_step, Q)
        L = Q // g
        # Build all cycles
        cycles = []
        for r in range(g):
            cyc = [ (r + t * w_step) % Q for t in range(L) ]
            cycles.append(cyc)
        # Apply CNOTs along each cycle
        if not reverse:
            for cyc in cycles:
                for i in range(len(cyc) - 1):
                    qml.CNOT(wires=[cyc[i], cyc[i + 1]])
        else:
            for cyc in cycles:
                for i in reversed(range(len(cyc) - 1)):
                    qml.CNOT(wires=[cyc[i], cyc[i + 1]])

    def _apply_cz_brickwork(self, offset: int = 0) -> None:
        """Two commuting layers of nearest-neighbor CZ gates (line connectivity)."""
        Q = self.n_qubits
        # Layer A: pairs (0,1),(2,3),... possibly shifted by offset
        start = offset % 2
        for i in range(start, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        # Layer B: pairs (1,2),(3,4),...
        start = (1 - start) % 2
        for i in range(start, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])

    def _apply_scrambler_C(self, b: int) -> None:
        """Fixed Clifford scrambler C_b: phased single-qubit pattern + sparse SWAP/CZ."""
        Q = self.n_qubits
        # Phase pattern S^k with k in {0,1,2,3}
        for q in range(Q):
            k = (b + 2 * q) % 4
            for _ in range(k):
                qml.S(wires=q)
        # Sparse SWAPs (disjoint)
        for i in range(b % 2, Q - 2, 4):
            qml.SWAP(wires=[i, i + 2])
        # Sparse next-nearest CZs (self-inverse)
        for i in range(0, Q - 2, 3):
            qml.CZ(wires=[i, i + 2])

    def _apply_scrambler_C_dagger(self, b: int) -> None:
        """Inverse of fixed scrambler C_b."""
        Q = self.n_qubits
        # Inverse CZs (self-inverse) in reverse order
        for i in reversed(range(0, Q - 2, 3)):
            qml.CZ(wires=[i, i + 2])
        # Inverse SWAPs (self-inverse) in reverse order
        for i in reversed(range(b % 2, Q - 2, 4)):
            qml.SWAP(wires=[i, i + 2])
        # Invert S^k -> S^(4-k)
        for q in range(Q):
            k = (b + 2 * q) % 4
            inv_k = (4 - k) % 4
            for _ in range(inv_k):
                qml.S(wires=q)

    # --------------------- Core feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the OGP-Sx-P235-CZ-AX-RS feature map.
        The input data is a sample of MNIST image data reduced to 80 PCA features, normalized to [0,1].

        Args:
            x (np.ndarray): input data shape is (F,), typically (80,).
        """
        Q = self.n_qubits
        F = int(x.size)

        # Preprocess channels (deterministic, linear)
        # Center to mitigate kernel concentration; DCT-II for parity channel
        x_centered = x.astype(float) - 0.5
        y_dct = self._dct_ii_orthonormal(x_centered)

        # Effective constants
        aY = self.beta * self.alpha_y
        aZ = self.beta * self.alpha_z
        aP = self.beta * self.alpha_p
        TH = self.theta_max

        # Deterministic index-mapping parameters
        used = set()
        r = self._choose_coprime_prime(Q, used)  # for qubit indexing
        used.add(r)
        Delta = self._choose_coprime_prime(F, used)
        used.add(Delta)
        t_off = 1 % F
        delta = self._choose_coprime_prime(F, used)
        used.add(delta)
        # For parity channel shifts per support size
        delta_w_map: Dict[int, int] = {}
        for w in (2, 3, 5):
            dw = self._choose_coprime_prime(F, used)
            used.add(dw)
            delta_w_map[w] = dw

        # Hadamard rows for masks
        Hn = self._next_power_of_two(max(1, Q))
        H = self._hadamard_matrix(Hn)

        # Block loop
        for b in range(self.blocks):
            # Support selection and parity seed
            w_b = [2, 3, 5][b % 3]
            s_b = (self._s0 + b * r) % Q

            # Tail set T_b
            g = self._gcd(w_b, Q) if Q > 0 else 1
            L = Q // g if Q > 0 else 0
            T_b = set()
            if Q > 0:
                for k in range(L):
                    T_b.add((s_b + k * w_b) % Q)

            # Deterministic masks via Walsh-Hadamard rows (truncate to Q)
            row_y = H[(b * 3 + 1) % Hn, :Q] if Q > 0 else np.array([])
            row_z = H[(b * 5 + 2) % Hn, :Q] if Q > 0 else np.array([])
            row_p = H[(b * 7 + 3) % Hn, :Q] if Q > 0 else np.array([])

            # Per-qubit dedicated scales
            s_scale = np.array([2.0 ** (((b + q) % 3) - 1) for q in range(Q)], dtype=float)

            # Index maps
            sigma = np.array([(r * q + t_off + b * Delta) % F for q in range(Q)], dtype=int)
            d_b = (b * delta) % F
            # tau uses sigma(q+1)
            tau = np.array([( (r * ((q + 1) % Q) + t_off + b * Delta) % F + d_b ) % F for q in range(Q)], dtype=int)

            # tau^S depends on w_b
            dw = (b * delta_w_map[w_b]) % F
            if w_b == 2:
                tauS = np.array([((r * ((q + 1) % Q) + t_off + b * Delta) % F + dw) % F for q in range(Q)], dtype=int)
            elif w_b == 3:
                tauS = np.array([((r * q + t_off + b * Delta) % F + dw) % F for q in range(Q)], dtype=int)
            else:  # w_b == 5
                tauS = np.array([((r * ((q + 2) % Q) + t_off + b * Delta) % F + dw) % F for q in range(Q)], dtype=int)

            # Angles (clipped)
            theta_y = np.zeros(Q, dtype=float)
            theta_z = np.zeros(Q, dtype=float)
            theta_p = np.zeros(Q, dtype=float)
            for q in range(Q):
                my = row_y[q] if Q > 0 else 1.0
                mz = row_z[q] if Q > 0 else 1.0
                mp = row_p[q] if Q > 0 else 1.0
                # Local uploads from PCA channel (centered)
                ty = my * aY * s_scale[q] * x_centered[sigma[q]]
                tz = mz * aZ * s_scale[q] * x_centered[tau[q]]
                # Parity injection from DCT channel, gated by membership in T_b
                m_tail = 1.0 if q in T_b else 0.0
                tp = mp * aP * s_scale[q] * m_tail * y_dct[tauS[q]]
                # Clip
                theta_y[q] = float(np.clip(ty, -TH, TH))
                theta_z[q] = float(np.clip(tz, -TH, TH))
                theta_p[q] = float(np.clip(tp, -TH, TH))

            # ----------------- Block unitary -----------------
            # Local upload: RY then RZ (rightmost in local upload executed first)
            for q in range(Q):
                if theta_y[q] != 0.0:
                    qml.RY(phi=theta_y[q], wires=q)
                if theta_z[q] != 0.0:
                    qml.RZ(phi=theta_z[q], wires=q)

            # Parity layer: Q_b^† · U_P^† · RZ_parity · U_P · Q_b
            self._apply_Q_b_dagger(b=b)
            self._apply_parity_palindrome(w_step=w_b, reverse=True)
            for q in range(Q):
                if theta_p[q] != 0.0:
                    qml.RZ(phi=theta_p[q], wires=q)
            self._apply_parity_palindrome(w_step=w_b, reverse=False)
            self._apply_Q_b(b=b)

            # Scrambler sandwich around CZ brickwork: C_b · E_b^{CZ} · C_b^†
            self._apply_scrambler_C(b=b)
            self._apply_cz_brickwork(offset=b % 2)
            self._apply_scrambler_C_dagger(b=b)
