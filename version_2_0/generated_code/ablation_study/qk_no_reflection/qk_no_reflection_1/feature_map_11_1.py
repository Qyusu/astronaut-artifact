import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
import functools
import itertools
from typing import List, Tuple, Dict


class MapleDFeatureMap(BaseFeatureMap):
    """MAPLE‑D: Mixer‑Aware Permute‑Logical Exponential stepping with Sector‑Adaptive Doublets.

    Dynamic, layerwise feature map implementing the MAPLE‑D idea. Angles are
    non-trainable and data-dependent; structure scales with any number of qubits.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 6,
        xy_angle: float = float(np.pi / 2),
        seed: int = 2025,
    ) -> None:
        """Initialize MAPLE‑D feature map.

        Args:
            n_qubits (int): number of qubits
            layers (int, optional): circuit depth L. Defaults to 6.
            xy_angle (float, optional): IsingXY phase used in mixer layers. Defaults to π/2.
            seed (int, optional): seed for deterministic hashing. Defaults to 2025.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.xy_angle: float = float(xy_angle)
        self.seed: int = int(seed)

        # Constants from the idea
        self.F: int = 80  # number of PCA features expected in x
        self.alpha_A: float = float(np.pi / 2)
        self.beta_A: float = float(np.pi)
        self.alpha_B: float = float(np.pi / math.sqrt(2))
        self.beta_B: float = float(np.pi / math.sqrt(3))
        self.gamma: float = float(np.pi / 6)
        self.epsilon: float = 1.0 / 8.0
        self.kappa_L: float = 1.0 / 16.0
        self.kappa_F: float = 1.0 / 16.0
        self.P_L: int = 97
        self.P_F: int = 89
        self.c_chirp: int = 5
        self.a_chirp: int = 7
        self.kappa_J: float = 1.0 / 20.0
        self.P_J: int = 149
        self.a_J: int = 23
        self.b_J: int = 31
        self.c_J: int = 13
        self.eta: float = 1.0 / 12.0
        self.zeta: float = 1.0 / 4.0
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.r_cycle: Tuple[float, ...] = (1.0, 1.0 / math.sqrt(2.0), 1.0 / phi, 1.0 / math.sqrt(3.0))

        # Precompute a generator candidate for primitive-root-like stepping
        self._g = self._choose_generator(self.n_qubits)
        # Offset schedule parameters
        self.r_off: int = 1  # co-prime with n always
        self.rho0: int = 0

        # Hashing salts
        self._salt_sector: int = self._u64(0xA5B35791 ^ self.seed)
        self._salt_pair: int = self._u64(0xC3EF4D2B ^ (self.seed << 1))
        self._salt_seq: int = self._u64(0x9E3779B9 ^ (self.seed << 2))
        self._salt_alt: int = self._u64(0x85EBCA6B ^ (self.seed << 3))

    # ----------------------------- utility: hashing -----------------------------
    @staticmethod
    def _u64(x: int) -> int:
        return x & 0xFFFFFFFFFFFFFFFF

    def _splitmix64(self, x: int) -> int:
        z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return z & 0xFFFFFFFFFFFFFFFF

    def _hash64(self, *vals: int) -> int:
        h = self._u64(self.seed ^ 0x6A09E667F3BCC909)
        for v in vals:
            h = self._splitmix64(h ^ self._u64(int(v)))
        return h

    def _hash32(self, *vals: int) -> int:
        return self._hash64(*vals) & 0xFFFFFFFF

    # --------------------------- utility: math sequences ---------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    @staticmethod
    def _phi_euler(n: int) -> int:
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

    def _order_mod(self, g: int, n: int) -> int:
        if self._gcd(g, n) != 1:
            return 0
        # Upper bound by Euler's totient
        phi = self._phi_euler(n)
        # Factorize phi to test divisors
        # Simple factorization
        factors = []
        m = phi
        p = 2
        while p * p <= m:
            if m % p == 0:
                factors.append(p)
                while m % p == 0:
                    m //= p
            p += 1
        if m > 1:
            factors.append(m)
        # Compute the order by reducing phi by its prime factors
        order = phi
        for q in factors:
            while order % q == 0 and pow(g, order // q, n) == 1:
                order //= q
        return order

    def _choose_generator(self, n: int) -> int:
        # Choose g maximizing multiplicative order modulo n among coprimes
        if n <= 2:
            return 1
        best_g, best_ord = 1, 1
        for g in range(2, n):
            if self._gcd(g, n) != 1:
                continue
            ord_g = self._order_mod(g, n)
            if ord_g > best_ord:
                best_ord, best_g = ord_g, g
            # Early exit for full period
            if ord_g == self._phi_euler(n):
                break
        return best_g

    # Legendre-symbol based sign in {+1, -1}
    @staticmethod
    def _legendre_sign(p: int, a: int) -> int:
        a_mod = a % p
        if a_mod == 0:
            return 1
        sym = pow(a_mod, (p - 1) // 2, p)
        return 1 if sym == 1 else -1

    # Simple Galois LFSR-derived sign in {+1, -1}
    @staticmethod
    def _mseq_sign(seed16: int, steps: int = 16) -> int:
        state = seed16 & 0xFFFF
        if state == 0:
            state = 0xACE1  # nonzero default
        taps = 0xB400  # x^16 + x^14 + x^13 + x^11 + 1 (CRC-16-IBM)
        for _ in range(steps):
            lsb = state & 1
            state >>= 1
            if lsb:
                state ^= taps
        return 1 if (state & 1) else -1

    # ------------------------------ sector machinery ------------------------------
    def _sector_raw(self, u: int, v: int, ell: int) -> Tuple[str, str]:
        # φ_{uv} = h(u,v) mod 4 with unordered pair
        a, b = (u, v) if u < v else (v, u)
        phi_uv = self._hash32(a, b, self._salt_sector) % 4
        s4 = [("Z", "Z"), ("Z", "X"), ("X", "X"), ("Z", "Y")]
        return s4[(ell + phi_uv) % 4]

    def _correct_sector(self, raw: Tuple[str, str], mixerA: str, u: int, v: int) -> Tuple[str, str]:
        # pair-bit b_{uv}
        a, b = (u, v) if u < v else (v, u)
        bbit = self._hash32(a, b, self._salt_pair) & 1
        if mixerA == "CZ":
            if raw == ("X", "X"):
                return ("X", "Y") if bbit == 0 else ("Y", "X")
            # leave ZX and ZY, ZZ unchanged
            return raw
        # mixerA == "XY"
        if raw == ("X", "X"):
            return ("Y", "Z") if bbit == 0 else ("Z", "Y")
        # leave ZX unless further anticomm needed (omitted for simplicity)
        return raw

    def _doublet_partner(self, corrected: Tuple[str, str], u: int, v: int) -> Tuple[str, str]:
        # Choose a non-commuting P' for doublet
        a, b = (u, v) if u < v else (v, u)
        bbit = self._hash32(a, b, self._salt_alt) & 1
        if corrected == ("Z", "Z"):
            return ("X", "Y")  # ZZ -> XY
        if corrected == ("X", "X"):
            return ("Z", "Y") if bbit == 0 else ("Y", "Z")  # XX -> ZY/YZ
        # default fallback (unused)
        return ("Z", "X")

    # ---------------------------- basis change exponent ----------------------------
    @staticmethod
    def _basis_pre(pauli: str, w: int) -> None:
        if pauli == "X":
            qml.H(wires=w)
        elif pauli == "Y":
            qml.RX(phi=np.pi / 2.0, wires=w)
        # Z: no-op

    @staticmethod
    def _basis_post(pauli: str, w: int) -> None:
        if pauli == "X":
            qml.H(wires=w)
        elif pauli == "Y":
            qml.RX(phi=-np.pi / 2.0, wires=w)
        # Z: no-op

    def _exp_pauli_pair(self, theta: float, p_u: str, p_v: str, wires: Tuple[int, int]) -> None:
        u, v = wires
        # Implements exp(-i theta/2 (P_u ⊗ P_v)) using IsingZZ with basis changes
        self._basis_pre(p_u, u)
        self._basis_pre(p_v, v)
        qml.IsingZZ(phi=theta, wires=[u, v])
        self._basis_post(p_u, u)
        self._basis_post(p_v, v)

    # ------------------------------- matchings & perms -------------------------------
    def _delta_step(self, ell: int) -> int:
        # Δ_ℓ = g^ℓ mod n in the co-prime set
        if self.n_qubits == 1:
            return 0
        return pow(self._g, ell, self.n_qubits) % self.n_qubits or 1

    def _rho(self, ell: int) -> int:
        return (self.rho0 + ell * self.r_off) % self.n_qubits if self.n_qubits > 0 else 0

    def _matching(self, ell: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2:
            return []
        delta = self._delta_step(ell)
        rho = self._rho(ell)
        pairs = []
        for k in range(n // 2):
            a = (rho + 2 * k * delta) % n
            b = (rho + (2 * k + 1) * delta) % n
            pairs.append((a, b))
        return pairs

    def _permute_logical(self, order: List[int], ell: int) -> List[int]:
        # Logical reindexing π_ℓ: j -> (ρ_ℓ + j Δ_ℓ) mod n
        n = len(order)
        if n == 0:
            return order
        delta = self._delta_step(ell)
        rho = self._rho(ell)
        return [order[(rho + j * delta) % n] for j in range(n)]

    # ------------------------------- feature selectors -------------------------------
    def _feat_A(self, j: int, ell: int) -> int:
        # co-prime stride with 80
        return (7 * j + 3 * ell) % self.F

    def _feat_B(self, j: int, ell: int) -> int:
        return (13 * j + 5 * ell + 11) % self.F

    # dual chirps for RX/RY
    def _chi(self, ell: int, f: int) -> float:
        term_L = 1.0 + self.kappa_L * math.cos(2.0 * math.pi * self.c_chirp * ell / self.P_L)
        term_F = 1.0 + self.kappa_F * math.cos(2.0 * math.pi * self.a_chirp * f / self.P_F)
        return term_L * term_F

    # ------------------------------ J-angle machinery ------------------------------
    def _orientation(self, u: int, v: int, ell: int) -> str:
        a, b = (u, v) if u < v else (v, u)
        phi_uv = self._hash32(a, b, self._salt_sector) % 4
        return "AtoB" if ((ell + phi_uv) % 2 == 0) else "BtoA"

    def _g_micro(self, u: int, v: int, ell: int, sector: Tuple[str, str]) -> float:
        h = self._hash32(u, v, ell, ord(sector[0]) ^ (ord(sector[1]) << 8), self._salt_seq) % 3
        if h == 0:
            return 1.0 - self.eta
        if h == 2:
            return 1.0 + self.eta
        return 1.0

    def _sigma_layer(self, ell: int) -> int:
        return self._mseq_sign(self._hash32(ell, self._salt_seq) & 0xFFFF)

    def _signs_pair(self, u: int, v: int) -> Tuple[int, int]:
        s_uv = self._legendre_sign(131, self._hash32(u, v, self._salt_pair))
        t_uv = self._mseq_sign(self._hash32(v, u, self._salt_alt) & 0xFFFF)
        return s_uv, t_uv

    def _hJ(self, f_src: int, f_dst: int, ell: int) -> float:
        arg = 2.0 * math.pi * (self.a_J * f_src + self.b_J * f_dst + self.c_J * ell) / self.P_J
        return 1.0 + self.kappa_J * math.cos(arg)

    # ------------------------------ main feature map ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MAPLE‑D feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        n = self.n_qubits
        if n == 0:
            return

        # Logical wire order (reindexed without physical SWAPs)
        order: List[int] = list(range(n))

        # Precompute per-layer r_ℓ
        def r_of_layer(ell: int) -> float:
            return self.r_cycle[(ell - 1) % len(self.r_cycle)]

        L = int(self.layers)
        for ell in range(1, L + 1):
            r_l = r_of_layer(ell)

            # Pass A: RZ -> RX with hybrid dither and dual chirps
            for j in range(n):
                w = order[j]
                fA = self._feat_A(j, ell)
                # signs/dithers
                LZ_sign = self._legendre_sign(101, self._hash32(j, ell, self._salt_seq))
                MX_sign = self._mseq_sign(self._hash32(j, ell, self._salt_pair) & 0xFFFF)
                chiA = self._chi(ell, fA)

                phi_z = (self.beta_A + self.epsilon * LZ_sign) * float(x[fA])
                phi_x = (self.alpha_A * r_l * chiA + self.epsilon * MX_sign) * float(x[fA])

                qml.RZ(phi=phi_z, wires=w)
                qml.RX(phi=phi_x, wires=w)

            # Mixer A: odd -> CZ-expander, even -> XY
            pairs_logical = self._matching(ell)
            if ell % 2 == 1:
                for a, b in pairs_logical:
                    u, v = order[a], order[b]
                    qml.CZ(wires=[u, v])
            else:
                for a, b in pairs_logical:
                    u, v = order[a], order[b]
                    qml.IsingXY(phi=self.xy_angle, wires=[u, v])

            # J-layer with sector-aware correction and sparse doublets
            sigma_l = self._sigma_layer(ell)
            for a, b in pairs_logical:
                u, v = order[a], order[b]

                # raw sector and correction (mixer-aware)
                raw = self._sector_raw(u, v, ell)
                mixerA_type = "CZ" if (ell % 2 == 1) else "XY"
                corrected = self._correct_sector(raw, mixerA_type, u, v)

                # Orientation and feature indices
                orient = self._orientation(u, v, ell)
                fAu, fAv = self._feat_A(a, ell), self._feat_A(b, ell)
                fBu, fBv = self._feat_B(a, ell), self._feat_B(b, ell)
                if orient == "AtoB":
                    f_src = fAu
                    f_dst = fBv
                else:  # BtoA
                    f_src = fBu
                    f_dst = fAv

                # micro-chirps and signs
                g_uvl = self._g_micro(u, v, ell, corrected)
                s_uv, t_uv = self._signs_pair(u, v)

                hJ = self._hJ(f_src, f_dst, ell)
                Theta = self.gamma * g_uvl * hJ * r_l * (
                    s_uv * float(x[f_src]) + sigma_l * t_uv * float(x[f_dst])
                )

                # Apply main exponential
                self._exp_pauli_pair(theta=Theta, p_u=corrected[0], p_v=corrected[1], wires=(u, v))

                # Sparse nano-commutator doublet
                if corrected in (("Z", "Z"), ("X", "X")):
                    trigger = (self._hash32(u, v, ell, self._salt_alt) & 1) == 0
                    if trigger:
                        partner = self._doublet_partner(corrected, u, v)
                        # A↔B-swapped orientation
                        if orient == "AtoB":
                            f_src2 = fBu
                            f_dst2 = fAv
                        else:
                            f_src2 = fAu
                            f_dst2 = fBv
                        hJ2 = self._hJ(f_src2, f_dst2, ell)
                        Theta2 = self.gamma * g_uvl * hJ2 * r_l * (
                            s_uv * float(x[f_src2]) + sigma_l * t_uv * float(x[f_dst2])
                        )
                        self._exp_pauli_pair(
                            theta=self.zeta * Theta2, p_u=partner[0], p_v=partner[1], wires=(u, v)
                        )

            # Pass B: RZ -> RY with hybrid dither and dual chirps
            for j in range(n):
                w = order[j]
                fB = self._feat_B(j, ell)
                LZ_sign_B = self._legendre_sign(109, self._hash32(j, ell, self._salt_alt))
                MY_sign = self._mseq_sign(self._hash32(ell, j, self._salt_seq) & 0xFFFF)
                chiB = self._chi(ell, fB)

                phi_zB = (self.beta_B + self.epsilon * LZ_sign_B) * float(x[fB])
                phi_yB = (self.alpha_B * r_l * chiB + self.epsilon * MY_sign) * float(x[fB])

                qml.RZ(phi=phi_zB, wires=w)
                qml.RY(phi=phi_yB, wires=w)

            # Mixer B: odd -> XY, even -> CZ
            if ell % 2 == 1:
                for a, b in pairs_logical:
                    u, v = order[a], order[b]
                    qml.IsingXY(phi=self.xy_angle, wires=[u, v])
            else:
                for a, b in pairs_logical:
                    u, v = order[a], order[b]
                    qml.CZ(wires=[u, v])

            # global H
            for j in range(n):
                qml.H(wires=order[j])

            # logical permutation (reindex only; no SWAPs)
            order = self._permute_logical(order, ell)
