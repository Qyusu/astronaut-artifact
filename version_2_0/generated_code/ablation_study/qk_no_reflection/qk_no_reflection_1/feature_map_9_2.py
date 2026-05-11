import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class PairXPhaseTriChirpFeatureMap(BaseFeatureMap):
    """PAIR‑XPhase‑TriChirp feature map class.

    Implements the idea with two upload passes (A and B), a mid-layer
    round-robin+offset perfect matching using a 4-sector cycle with
    sector-aware minimal anti-commutation correction, pair-personalized
    cross-pass orientation, and 3-level pair-layer chirps. Alternating
    mixers and a co-prime wire permutation complete each layer.

    Args:
        n_qubits (int): number of qubits.
        layers (int, optional): number of layers L. Defaults to 8.
        gamma (float, optional): base coupling scale for J-layer. Defaults to math.pi/6.
        s_A (int, optional): co-prime feature stride for pass A. Defaults to 13.
        s_B (int, optional): co-prime feature stride for pass B. Defaults to 29.
    """

    def __init__(self, n_qubits: int, layers: int = 8, gamma: float = math.pi / 6, s_A: int = 13, s_B: int = 29) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.gamma: float = float(gamma)
        self.s_A: int = int(s_A)
        self.s_B: int = int(s_B)

        # fixed design constants
        self.FDIM: int = 80  # PCA feature dimension

        # upload constants
        self.alpha_A: float = math.pi / 2
        self.beta_A: float = math.pi
        self.alpha_B: float = math.pi / math.sqrt(2)
        self.beta_B: float = math.pi / math.sqrt(3)
        self.eps: float = 1.0 / 8.0

        # chirp constants for RX/RY uploads (dual chirps)
        self.kappa_L: float = 1.0 / 16.0
        self.kappa_F: float = 1.0 / 16.0
        self.P_L: int = 97
        self.P_F: int = 89
        self.cL: int = 5
        self.aF: int = 7

        # tri-state micro-chirps for pairs
        self.eta: float = 1.0 / 12.0

        # mixer constants
        self.theta_XY: float = math.pi / 4.0

        # non-Z-only incommensurate scalings r_ℓ for RX/RY and J
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.r_cycle: List[float] = [1.0, 1.0 / math.sqrt(2.0), 1.0 / phi, 1.0 / math.sqrt(3.0)]

        # sign hash primes
        self.p_LZ_A: int = 521   # for Legendre RZ dither (A)
        self.p_LZ_B: int = 523   # for Legendre RZ dither (B)
        self.p_s: int = 257      # for s_{uv}
        self.p_t: int = 263      # for t_{uv}

        # layer sign via M-sequence on ℓ
        self._seed_sigma: int = 0xB5297A4D

        # integer coefficients for s_{uv}, t_{uv} hashes
        self.s_coeffs: Tuple[int, int, int, int, int, int] = (3, 5, 7, 11, 13, 19)
        self.t_coeffs: Tuple[int, int, int, int, int, int] = (2, 7, 11, 13, 17, 23)

        # seeds for PRN signs (M-sequence like)
        self._seed_mx: int = 0xA5A5A5A5  # for M_X^A
        self._seed_my: int = 0x5A5A5A5A  # for M_Y^B
        self._seed_pair: int = 0x9E3779B9  # for pair/sector hashes

        # fixed layer offsets for feature scheduling
        self.off_A: int = 7
        self.off_B: int = 11

        # round-robin+offset matching: choose an r offset co-prime to n_qubits
        self.rr_r: int = self._first_coprime(3)

        # cache coprime steps for Δ_ℓ cycling
        self.coprimes: List[int] = self._coprime_steps(self.n_qubits)
        if not self.coprimes:
            self.coprimes = [1]

    # ============ helpers ============
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _coprime_steps(self, n: int) -> List[int]:
        return [d for d in range(1, max(2, n)) if self._gcd(d, n) == 1]

    def _first_coprime(self, prefer: int) -> int:
        if self._gcd(prefer, self.n_qubits) == 1:
            return prefer
        for d in range(1, self.n_qubits):
            if self._gcd(d, self.n_qubits) == 1:
                return d
        return 1

    @staticmethod
    def _legendre_pm(n: int, p: int) -> int:
        n_mod = n % p
        if n_mod == 0:
            return 1
        v = pow(n_mod, (p - 1) // 2, p)
        return 1 if v == 1 else -1

    def _prn_pm(self, key: int, seed: int) -> int:
        # SplitMix32-style bit mixer -> ±1
        x = (key ^ seed) & 0xFFFFFFFF
        x = (x + 0x9E3779B9) & 0xFFFFFFFF
        x ^= (x >> 16)
        x = (x * 0x85EBCA6B) & 0xFFFFFFFF
        x ^= (x >> 13)
        x = (x * 0xC2B2AE35) & 0xFFFFFFFF
        x ^= (x >> 16)
        return 1 if (x & 1) == 1 else -1

    def _chi(self, layer: int, f: int) -> float:
        # dual chirp product for uploads
        phase_L = (2.0 * math.pi * self.cL * layer) / self.P_L
        phase_F = (2.0 * math.pi * self.aF * f) / self.P_F
        return (1.0 + self.kappa_L * math.cos(phase_L)) * (1.0 + self.kappa_F * math.cos(phase_F))

    def _feature_A(self, layer: int, jpos: int) -> int:
        return (layer * self.off_A + jpos * self.s_A) % self.FDIM

    def _feature_B(self, layer: int, jpos: int) -> int:
        return (layer * self.off_B + jpos * self.s_B) % self.FDIM

    def _sigma_layer(self, layer: int) -> int:
        return self._prn_pm(layer * 0x45D9F3B + 17, self._seed_sigma)

    def _sector_phi(self, u: int, v: int, layer: int) -> int:
        # 4-sector id in {0,1,2,3}
        h = (u * 37 + v * 73 + 19 * layer + 101 + self._seed_pair) & 0x7FFFFFFF
        return h & 3

    def _pair_bit(self, u: int, v: int) -> int:
        # low-correlation tie-breaker bit
        h = (u * 91138233) ^ (v * 374761393) ^ self._seed_pair
        return (h & 1)

    def _raw_sector_word(self, sector_id: int) -> str:
        # S4 = (ZZ, ZX, XX, ZY)
        mapping = {0: "ZZ", 1: "ZX", 2: "XX", 3: "ZY"}
        return mapping[int(sector_id) & 3]

    def _min_correction_vs_RX(self, word: str, u: int, v: int) -> str:
        # Flip local X -> Y on wires where X would commute with RX from pass A.
        if word == "ZZ" or word == "ZY":
            return word
        if word == "ZX":
            return "ZY"  # flip X on the second wire
        if word == "XX":
            # flip exactly one side using pair bit to balance YX/XY occurrences
            return "YX" if self._pair_bit(u, v) == 0 else "XY"
        return word

    def _matching_pairs(self, layer: int, wire_order: List[int]) -> List[Tuple[int, int, int, int]]:
        # Round-robin+offset matching; returns list of (u_pos, v_pos, u_wire, v_wire)
        n = self.n_qubits
        if n < 2:
            return []
        C = self.coprimes
        Delta = C[layer % len(C)]
        rho = (layer * self.rr_r) % n
        pairs: List[Tuple[int, int, int, int]] = []
        for k in range(n // 2):
            u_pos = (rho + (2 * k) * Delta) % n
            v_pos = (rho + (2 * k + 1) * Delta) % n
            u = wire_order[u_pos]
            v = wire_order[v_pos]
            pairs.append((u_pos, v_pos, u, v))
        return pairs

    def _mixer_cz_expander(self, wire_order: List[int]) -> None:
        # CZ expander with small circulant degree using offsets 1 and 3
        n = self.n_qubits
        if n < 2:
            return
        used = set()
        for d in (1, 3):
            for j in range(n):
                a = wire_order[j]
                b = wire_order[(j + d) % n]
                if a == b:
                    continue
                key = (min(a, b), max(a, b))
                if key in used:
                    continue
                used.add(key)
                qml.CZ(wires=[a, b])

    def _mixer_xy_brickwork(self, wire_order: List[int], start: int) -> None:
        # XY brickwork with parity start in {0,1}
        n = self.n_qubits
        for j in range(start, n - 1, 2):
            a = wire_order[j]
            b = wire_order[j + 1]
            qml.IsingXY(phi=self.theta_XY, wires=[a, b])

    def _apply_global_H(self, wire_order: List[int]) -> None:
        for w in wire_order:
            qml.Hadamard(wires=w)

    def _permute_wires_order(self, layer: int, wire_order: List[int]) -> List[int]:
        # co-prime permutation π_ℓ using step and offset
        n = self.n_qubits
        if n <= 1:
            return wire_order
        step = self.coprimes[(layer + 1) % len(self.coprimes)]
        offset = (2 * layer + 1) % n
        return [wire_order[(offset + step * j) % n] for j in range(n)]

    # ============ main circuit ============
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n == 0:
            return

        wire_order: List[int] = list(range(n))

        for layer in range(self.layers):
            r_l = self.r_cycle[layer % len(self.r_cycle)]

            # Pass A: per-wire RZ then RX with hybrid dither and dual chirps
            for jpos in range(n):
                w = wire_order[jpos]
                fA = self._feature_A(layer, jpos)
                x_f = float(x[fA % self.FDIM])

                # Legendre ± for RZ dither (A)
                LZA = self._legendre_pm(layer * 97 + fA * 389 + 1, self.p_LZ_A)
                # M-seq-like ± for RX micro-dither (A)
                MXA = self._prn_pm(((layer & 0xFFFF) << 16) ^ (fA << 1) ^ jpos, self._seed_mx)

                chiA = self._chi(layer, fA)
                phi_RZ = (self.beta_A + self.eps * LZA) * x_f
                phi_RX = (self.alpha_A * r_l * chiA + self.eps * MXA) * x_f

                qml.RZ(phi=phi_RZ, wires=w)
                qml.RX(phi=phi_RX, wires=w)

            # Mixer A: odd ℓ -> CZ-expander; even ℓ -> XY brickwork
            if (layer % 2) == 1:
                self._mixer_cz_expander(wire_order)
            else:
                self._mixer_xy_brickwork(wire_order, start=layer % 2)

            # Mid-layer J_ℓ: round-robin+offset matching with sector-aware minimal correction
            pairs = self._matching_pairs(layer, wire_order)
            sigma_l = self._sigma_layer(layer)
            for (u_pos, v_pos, u, v) in pairs:
                # sector id and raw word
                phi_uv = self._sector_phi(u, v, layer)
                raw_word = self._raw_sector_word((layer + phi_uv) & 3)
                word = self._min_correction_vs_RX(raw_word, u, v)

                # orientation: A->B if (layer + φ_uv) % 2 == 0, else B->A
                orient_A_to_B = ((layer + phi_uv) % 2) == 0
                fAu = self._feature_A(layer, u_pos)
                fAv = self._feature_A(layer, v_pos)
                fBu = self._feature_B(layer, u_pos)
                fBv = self._feature_B(layer, v_pos)

                if orient_A_to_B:
                    f_src = fAu
                    f_dst = fBv
                else:
                    f_src = fBu
                    f_dst = fAv

                # rich signs s_{uv}, t_{uv}
                a1, b1, c1, d1, e1, g1 = self.s_coeffs
                a2, b2, c2, d2, e2, g2 = self.t_coeffs
                s_arg = a1 * u + b1 * v + c1 * layer + d1 * fAu + e1 * fBv + g1
                t_arg = a2 * u + b2 * v + c2 * layer + d2 * fBu + e2 * fAv + g2
                s_uv = self._legendre_pm(s_arg, self.p_s)
                t_uv = self._legendre_pm(t_arg, self.p_t)

                # sector-decorrelated tri-state chirp g_{uv,ℓ}
                sec = (layer + phi_uv) & 3
                m = (u * 17 + v * 31 + 97 * layer + 23 + 5 * sec) % 3
                g_uvl = 1.0 if m == 0 else (1.0 - self.eta if m == 1 else 1.0 + self.eta)

                # angle Θ_{uv}^{(ℓ)}
                x_src = float(x[f_src % self.FDIM])
                x_dst = float(x[f_dst % self.FDIM])
                theta = self.gamma * g_uvl * r_l * (s_uv * x_src + sigma_l * t_uv * x_dst)

                qml.PauliRot(theta=theta, pauli_word=word, wires=[u, v])

            # Pass B: per-wire RZ then RY with hybrid dither and dual chirps
            for jpos in range(n):
                w = wire_order[jpos]
                fB = self._feature_B(layer, jpos)
                x_f = float(x[fB % self.FDIM])

                # Legendre ± for RZ dither (B)
                LZB = self._legendre_pm(layer * 101 + fB * 397 + 3, self.p_LZ_B)
                # M-seq-like ± for RY micro-dither (B)
                MYB = self._prn_pm(((layer & 0xFFFF) << 16) ^ (fB << 1) ^ (jpos << 3), self._seed_my)

                chiB = self._chi(layer, fB)
                phi_RZ = (self.beta_B + self.eps * LZB) * x_f
                phi_RY = (self.alpha_B * r_l * chiB + self.eps * MYB) * x_f

                qml.RZ(phi=phi_RZ, wires=w)
                qml.RY(phi=phi_RY, wires=w)

            # Mixer B: odd ℓ -> XY; even ℓ -> CZ
            if (layer % 2) == 1:
                self._mixer_xy_brickwork(wire_order, start=(layer + 1) % 2)
            else:
                self._mixer_cz_expander(wire_order)

            # global H then co-prime permutation π_ℓ
            self._apply_global_H(wire_order)
            wire_order = self._permute_wires_order(layer, wire_order)
