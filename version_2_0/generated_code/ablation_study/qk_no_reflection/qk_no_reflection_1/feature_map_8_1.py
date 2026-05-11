import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple, Optional


class QuartetXPassRRFeatureMap(BaseFeatureMap):
    """QUARTET‑XPass‑RR feature map.

    Implements the design:
    - Two single-qubit passes (A then B) with hybrid dithers and dual chirps
    - In-between pair-injection J with 4-sector schedule and minimal anti-commutation correction
    - Round-robin+offset perfect matchings across layers
    - Mixer A/B alternating structures (CZ-expander and XY brickwork)
    - Global Hadamards and a co-prime cyclic permutation per layer

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers L. Defaults to 8.
        s_A (int, optional): co-prime feature stride for Pass A. Defaults to 13.
        s_B (int, optional): co-prime feature stride for Pass B. Defaults to 29.
        perm_step (Optional[int], optional): co-prime permutation step; if None, set automatically.
            Implements a left cyclic rotation by k = (layer * perm_step) mod n_qubits. Defaults to None.
        theta_xy (float, optional): XY brickwork mixing angle. Defaults to np.pi/4.
        gamma (float, optional): pair-injection scale for J. Defaults to np.pi/6.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 8,
        s_A: int = 13,
        s_B: int = 29,
        perm_step: Optional[int] = None,
        theta_xy: float = np.pi / 4,
        gamma: float = np.pi / 6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.s_A: int = int(s_A)
        self.s_B: int = int(s_B)
        self.theta_xy: float = float(theta_xy)
        self.gamma: float = float(gamma)

        # constants per design
        self.F: int = 80  # number of PCA features
        self.alpha_A: float = np.pi / 2
        self.beta_A: float = np.pi
        self.alpha_B: float = np.pi / np.sqrt(2)
        self.beta_B: float = np.pi / np.sqrt(3)
        self.epsilon: float = 1.0 / 8.0
        self.kappa_L: float = 1.0 / 16.0
        self.kappa_F: float = 1.0 / 16.0
        self.P_L: int = 97
        self.P_F: int = 89
        self.c_chirp: int = 5
        self.a_chirp: int = 7
        # r_l sequence
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.r_values: List[float] = [1.0, 1.0 / np.sqrt(2.0), 1.0 / phi, 1.0 / np.sqrt(3.0)]

        # Legendre hash primes and coefficients (low-correlation signs)
        self.p_s: int = 257
        self.q_t: int = 263
        self.coeff_s: Tuple[int, int, int, int, int, int, int] = (5, 7, 11, 13, 17, 19, 23)
        self.coeff_t: Tuple[int, int, int, int, int, int, int] = (3, 4, 8, 9, 10, 12, 14)
        self.p_sigma: int = 131
        self.h_sigma: int = 17

        # dithers (Legendre for RZ; M-seq-like for RX/RY)
        self.p_LZ_A: int = 283
        self.p_LZ_B: int = 293

        # CZ-expander circulant degrees (approx 3)
        self.cz_degrees: Tuple[int, ...] = self._choose_cz_degrees(self.n_qubits)

        # permutation step (co-prime with n)
        if perm_step is None or math.gcd(int(perm_step), self.n_qubits) != 1:
            self.perm_step: int = self._first_coprime_ge(3)
        else:
            self.perm_step = int(perm_step)

        # precompute list of co-prime steps for round-robin matching
        self.coprime_steps: List[int] = [d for d in range(1, self.n_qubits) if math.gcd(d, self.n_qubits) == 1]
        if not self.coprime_steps:
            # n_qubits == 1 edge case guarded, though not expected
            self.coprime_steps = [1]

        # round-robin offset base r (co-prime with n)
        r0 = max(1, (self.n_qubits // 2) - 1)
        while math.gcd(r0, self.n_qubits) != 1:
            r0 += 1
        self.rr_offset_step: int = r0

    # ========================= helpers =========================
    def _first_coprime_ge(self, start: int) -> int:
        k = max(2, int(start))
        while math.gcd(k, self.n_qubits) != 1:
            k += 1
        return k

    def _choose_cz_degrees(self, n: int) -> Tuple[int, ...]:
        # Choose a small symmetric degree set w.r.t. n with ~3 connections per node
        # Use odd offsets to avoid bipartite sticking
        if n <= 3:
            return (1,)
        # ensure distinct and < n
        base = [1, 3, 5]
        return tuple([d for d in base if d < n])

    def _legendre_pm1(self, k: int, p: int) -> int:
        m = k % p
        if m == 0:
            return 1
        # Euler's criterion: a^((p-1)/2) mod p ∈ {1, p-1}
        v = pow(m, (p - 1) // 2, p)
        return 1 if v == 1 else -1

    def _mseq_pm1(self, seed: int) -> int:
        # lightweight LFSR-like parity hash to +/-1 (deterministic)
        # 16-bit xorshift + parity
        x = (seed ^ 0xA5A5) & 0xFFFF
        x ^= (x << 7) & 0xFFFF
        x ^= (x >> 9) & 0xFFFF
        x ^= (x << 8) & 0xFFFF
        parity = 0
        y = x
        while y:
            parity ^= (y & 1)
            y >>= 1
        return 1 if parity == 1 else -1

    def _chirp(self, layer: int, f: int) -> float:
        # dual chirp product
        L = layer + 1  # 1-based for incommensurability
        term_L = 1.0 + self.kappa_L * np.cos(2.0 * np.pi * self.c_chirp * L / self.P_L)
        term_F = 1.0 + self.kappa_F * np.cos(2.0 * np.pi * self.a_chirp * (f % self.F) / self.P_F)
        return float(term_L * term_F)

    def _feature_index_A(self, layer: int, j: int) -> int:
        # layer-dependent offset, co-prime with 80
        off = (11 + 37 * layer) % self.F
        return int((off + j * self.s_A) % self.F)

    def _feature_index_B(self, layer: int, j: int) -> int:
        off = (7 + 41 * layer) % self.F
        return int((off + j * self.s_B) % self.F)

    def _round_robin_pairs(self, layer: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        delta = self.coprime_steps[layer % len(self.coprime_steps)]
        rho = (layer * self.rr_offset_step) % n
        pairs: List[Tuple[int, int]] = []
        for k in range(n // 2):
            u = (rho + (2 * k) * delta) % n
            v = (rho + (2 * k + 1) * delta) % n
            if u == v:
                continue
            pairs.append((u, v))
        return pairs

    def _apply_pauli_exp(self, wires: Tuple[int, int], pauli_u: str, pauli_v: str, theta: float) -> None:
        # Map P⊗Q to Z⊗Z via local Cliffords, apply MultiRZ, then unmap.
        u, v = wires
        # forward maps
        if pauli_u == 'X':
            qml.Hadamard(wires=u)
        elif pauli_u == 'Y':
            qml.RX(phi=np.pi / 2, wires=u)
        # Z: no-op
        if pauli_v == 'X':
            qml.Hadamard(wires=v)
        elif pauli_v == 'Y':
            qml.RX(phi=np.pi / 2, wires=v)
        # ZZ rotation
        qml.MultiRZ(theta=theta, wires=[u, v])
        # inverse maps
        if pauli_v == 'X':
            qml.Hadamard(wires=v)
        elif pauli_v == 'Y':
            qml.RX(phi=-np.pi / 2, wires=v)
        if pauli_u == 'X':
            qml.Hadamard(wires=u)
        elif pauli_u == 'Y':
            qml.RX(phi=-np.pi / 2, wires=u)

    def _mixer_A(self, layer: int) -> None:
        n = self.n_qubits
        if layer % 2 == 1:
            # odd layer -> CZ-expander (circulant degree ~3)
            seen = set()
            for d in self.cz_degrees:
                for j in range(n):
                    u = j
                    v = (j + d) % n
                    if u == v:
                        continue
                    a, b = (u, v) if u < v else (v, u)
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    qml.CZ(wires=[a, b])
        else:
            # even layer -> XY brickwork
            for start in (0, 1):
                for j in range(start, n - 1, 2):
                    qml.IsingXY(phi=self.theta_xy, wires=[j, j + 1])

    def _mixer_B(self, layer: int) -> None:
        n = self.n_qubits
        if layer % 2 == 1:
            # odd -> XY brickwork
            for start in (0, 1):
                for j in range(start, n - 1, 2):
                    qml.IsingXY(phi=self.theta_xy, wires=[j, j + 1])
        else:
            # even -> CZ layer (nearest-neighbor + wrap)
            for j in range(n):
                qml.CZ(wires=[j, (j + 1) % n])

    def _apply_global_H(self) -> None:
        for j in range(self.n_qubits):
            qml.Hadamard(wires=j)

    def _apply_permutation(self, layer: int) -> None:
        # Implement left cyclic rotation by k = (layer * perm_step) mod n via neighbor SWAPs
        n = self.n_qubits
        k = (layer * self.perm_step) % n
        if k == 0 or n <= 1:
            return
        # repeat k times a left shift by 1 using adjacent swaps
        for _ in range(k):
            for j in range(n - 1):
                qml.SWAP(wires=[j, j + 1])

    # ========================= main circuit =========================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of QUARTET‑XPass‑RR feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # protect against unexpected shapes; work with 1D view
        x = np.asarray(x).reshape(-1)
        assert x.size >= self.F, "Input feature vector must have at least 80 components."

        sectors = [("Z", "Z"), ("Z", "X"), ("X", "X"), ("Z", "Y")]  # raw sector cycle

        for layer in range(self.depth):
            r_l = self.r_values[layer % len(self.r_values)]

            # -------- Pass A: per-qubit RZ then RX with chirps and dithers --------
            for j in range(self.n_qubits):
                fA = self._feature_index_A(layer=layer, j=j)
                chiA = self._chirp(layer=layer, f=fA)
                # Legendre for RZ dither
                LZ_A = self._legendre_pm1(k=(97 * (layer + 1) + 193 * (fA + 1)), p=self.p_LZ_A)
                # M-seq-like for RX dither
                MX_A = self._mseq_pm1(seed=((layer + 1) << 8) ^ (fA + 1) ^ 0x35)

                phi_z_A = (self.beta_A + self.epsilon * LZ_A) * float(x[fA])
                phi_x_A = (self.alpha_A * r_l * chiA + self.epsilon * MX_A) * float(x[fA])

                qml.RZ(phi=phi_z_A, wires=j)
                qml.RX(phi=phi_x_A, wires=j)

            # -------- Mixer A --------
            self._mixer_A(layer=layer)

            # -------- Pair injection J_l with 4-sector schedule and corrections --------
            pairs = self._round_robin_pairs(layer=layer)
            raw_sector = sectors[layer % 4]

            # layer sign sigma_l
            sigma_l = self._legendre_pm1(k=(layer + 1 + self.h_sigma), p=self.p_sigma)

            for (u, v) in pairs:
                fAu = self._feature_index_A(layer=layer, j=u)
                fBv = self._feature_index_B(layer=layer, j=v)

                # signs s_uv and t_uv via Legendre hashes
                a1, b1, c1, d1, e1, g1, h1 = self.coeff_s
                a2, b2, c2, d2, e2, g2, h2 = self.coeff_t
                key_s = (
                    a1 * (u + 1)
                    + b1 * (v + 1)
                    + c1 * (layer + 1)
                    + d1 * (fAu + 1)
                    + e1 * (fBv + 1)
                    + g1
                    + h1 * 3
                )
                key_t = (
                    a2 * (u + 1)
                    + b2 * (v + 1)
                    + c2 * (layer + 1)
                    + d2 * (fAu + 1)
                    + e2 * (fBv + 1)
                    + g2
                    + h2 * 5
                )
                s_uv = self._legendre_pm1(k=key_s, p=self.p_s)
                t_uv = self._legendre_pm1(k=key_t, p=self.q_t)

                theta = self.gamma * r_l * (
                    s_uv * float(x[fAu]) + sigma_l * t_uv * float(x[fBv])
                )

                # minimal anti-commutation correction: X -> Y on either wire
                P_u, P_v = raw_sector
                if P_u == 'X':
                    P_u = 'Y'
                if P_v == 'X':
                    P_v = 'Y'

                self._apply_pauli_exp(wires=(u, v), pauli_u=P_u, pauli_v=P_v, theta=theta)

            # -------- Pass B: per-qubit RZ then RY with chirps and dithers --------
            for j in range(self.n_qubits):
                fB = self._feature_index_B(layer=layer, j=j)
                chiB = self._chirp(layer=layer, f=fB)
                LZ_B = self._legendre_pm1(k=(101 * (layer + 1) + 211 * (fB + 1)), p=self.p_LZ_B)
                MY_B = self._mseq_pm1(seed=((layer + 1) << 9) ^ (fB + 1) ^ 0x6D)

                phi_z_B = (self.beta_B + self.epsilon * LZ_B) * float(x[fB])
                phi_y_B = (self.alpha_B * r_l * chiB + self.epsilon * MY_B) * float(x[fB])

                qml.RZ(phi=phi_z_B, wires=j)
                qml.RY(phi=phi_y_B, wires=j)

            # -------- Mixer B --------
            self._mixer_B(layer=layer)

            # -------- Global Hadamards and co-prime permutation π_l --------
            self._apply_global_H()
            self._apply_permutation(layer=layer)
