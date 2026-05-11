import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class CRTXy3DuplexThrottleFeatureMap(BaseFeatureMap):
    """CRT-XY3-Duplex-Throttle feature map.

    Implements the feature map described in the Idea section. The circuit is
    independent of the number of qubits and dynamically adapts to any qubit count.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): circuit depth (number of cadence layers). Defaults to 4.
        gamma_scale (float, optional): global scaling of the J-layer interaction strength. Defaults to 1.0.
    """

    # fixed constants for the design
    N_FEATURES: int = 80
    # encoding constants
    ALPHA_A: float = np.pi / 2
    BETA_A: float = np.pi
    ALPHA_B: float = np.pi / np.sqrt(2)
    BETA_B: float = np.pi / np.sqrt(3)
    EPS: float = 1.0 / 8.0
    # chirp constants
    KAPPA_L: float = 1.0 / 16.0
    KAPPA_F: float = 1.0 / 16.0
    P_L: int = 97
    P_F: int = 89
    C_L: int = 5
    A_F: int = 7

    # J-layer constants
    GAMMA_BASE: float = np.pi / 6
    ETA: float = 1.0 / 12.0
    KAPPA_J: float = 1.0 / 20.0
    P_J: int = 149
    A_J: int = 23
    B_J: int = 31
    C_J: int = 13

    # sequences
    R_SEQ = (1.0, 1.0 / np.sqrt(2.0), 1.0 / ((1.0 + np.sqrt(5.0)) / 2.0), 1.0 / np.sqrt(3.0))
    S_A_SEQ = (7, 11, 13, 17)
    S_B_SEQ = (9, 19, 21, 29)

    # XY triple-tone choices
    XY_TONES = (np.pi / 4, np.pi / 6, np.pi / 5)

    def __init__(self, n_qubits: int, n_layers: int = 4, gamma_scale: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.gamma_scale: float = float(gamma_scale)

        # deterministic seeds for hash mixing
        self._seed1: int = 0x9E3779B97F4A7C15  # golden ratio 64-bit
        self._seed2: int = 0xC2B2AE3D27D4EB4F
        self._prime_legendre: int = 521  # small prime for Legendre symbol

        # set a coprime step r for ρ_ℓ and an initial ρ_0
        self._rho0: int = 0
        self._rho_step: int = self._choose_coprime(self.n_qubits, prefer=(3, 5, 7, 9))

        # precompute the set C of coprime steps to n_qubits for CRT-like step selection
        self._coprime_steps: list[int] = [d for d in range(1, self.n_qubits) if math.gcd(d, self.n_qubits) == 1]
        if not self._coprime_steps:
            # degenerate case n_qubits = 1
            self._coprime_steps = [1]
        self._lenC: int = len(self._coprime_steps)
        # generator for index cycling on C (use something co-prime to lenC)
        self._gen_idx: int = self._choose_coprime(self._lenC, prefer=(3, 5, 7, 11))

    # ------------------------------ helper utilities ------------------------------
    def _choose_coprime(self, n: int, prefer: tuple[int, ...] = ()) -> int:
        for c in prefer:
            if math.gcd(c, n) == 1:
                return c
        for c in range(2, max(3, n + 1)):
            if math.gcd(c, n) == 1:
                return c
        return 1

    def _mix64(self, x: int) -> int:
        # 64-bit mix (xorshift* inspired)
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        x = x ^ (x >> 31)
        return x & 0xFFFFFFFFFFFFFFFF

    def _hash(self, *vals: int) -> int:
        h = 0x0123456789ABCDEF ^ self._seed1
        for v in vals:
            h ^= (int(v) + self._seed2 + ((h << 6) & 0xFFFFFFFFFFFFFFFF) + (h >> 2)) & 0xFFFFFFFFFFFFFFFF
            h = self._mix64(h)
        return h & 0xFFFFFFFFFFFFFFFF

    def _legendre_sign(self, tag: int) -> int:
        # map tag to [1, p-1], compute Legendre symbol (a|p)
        p = self._prime_legendre
        a = int(tag % p)
        if a == 0:
            a = 1
        val = pow(a, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _mseq_sign(self, tag: int) -> int:
        # derive a pseudo M-sequence bit from tag parity cascade
        x = self._hash(tag)
        x ^= (x >> 1)
        x ^= (x >> 2)
        x ^= (x >> 4)
        x ^= (x >> 8)
        x ^= (x >> 16)
        x ^= (x >> 32)
        bit = x & 1
        return 1 if bit == 1 else -1

    def _chi(self, l: int, f: int) -> float:
        # dual chirp (layer and feature)
        term_L = 1.0 + self.KAPPA_L * np.cos(2 * np.pi * self.C_L * l / self.P_L)
        term_F = 1.0 + self.KAPPA_F * np.cos(2 * np.pi * self.A_F * f / self.P_F)
        return float(term_L * term_F)

    def _feature_index(self, which: str, l: int, j: int) -> int:
        # co-prime strides with layer-dependent offsets
        if which == 'A':
            s = self.S_A_SEQ[l % len(self.S_A_SEQ)]
            o = (23 * l + 37) % self.N_FEATURES
        else:
            s = self.S_B_SEQ[l % len(self.S_B_SEQ)]
            o = (19 * l + 13) % self.N_FEATURES
        return int((o + j * s) % self.N_FEATURES)

    def _delta_step(self, l: int) -> int:
        # CRT-like step: pick from coprime set using nonlinear index evolution
        idx = (pow(self._gen_idx, l + 1, self._lenC) + (3 * l + 5)) % self._lenC
        return int(self._coprime_steps[idx])

    def _rho(self, l: int) -> int:
        return int((self._rho0 + l * self._rho_step) % self.n_qubits)

    def _perfect_matching(self, delta: int, rho: int) -> list[tuple[int, int]]:
        # M_ℓ={(ρ+2kΔ, ρ+(2k+1)Δ) mod n}
        n = self.n_qubits
        pairs = []
        max_k = n // 2
        for k in range(max_k):
            u = (rho + (2 * k) * delta) % n
            v = (rho + (2 * k + 1) * delta) % n
            pairs.append((u, v))
        return pairs

    def _edges_xy_sublayer(self, sublayer: int) -> list[tuple[int, int]]:
        # brickwork: S0 pairs (0,1),(2,3),...; S1 pairs (1,2),(3,4),..., wrap (n-1,0)
        n = self.n_qubits
        pairs: list[tuple[int, int]] = []
        if sublayer == 0:
            for i in range(0, n - 1, 2):
                pairs.append((i, i + 1))
            if n % 2 == 1:
                # wrap last odd qubit with first
                pairs.append((n - 1, 0))
        else:
            for i in range(1, n - 1, 2):
                pairs.append((i, i + 1))
            pairs.append((n - 1, 0))
        # ensure uniqueness by normalizing order inside the pair for hashing decisions only
        return pairs

    def _edges_cz_expander(self, delta: int) -> list[tuple[int, int]]:
        # degree≈3 circulant: ring (j,j+1), plus (j,j+delta), plus (j,j+2)
        n = self.n_qubits
        steps = [1 % n, delta % n, 2 % n]
        seen = set()
        edges: list[tuple[int, int]] = []
        for j in range(n):
            for s in steps:
                u = j
                v = (j + s) % n
                if u == v:
                    continue
                a, b = (u, v) if u < v else (v, u)
                key = (a, b)
                if key in seen:
                    continue
                seen.add(key)
                edges.append((u, v))
        return edges

    def _apply_pauli_pauli(self, theta: float, p_left: str, p_right: str, wire_left: int, wire_right: int) -> None:
        # Implement exp(-i * theta/2 * (P_left ⊗ P_right)) via basis changes to ZZ
        # Pre-rotations to map desired Pauli to Z
        def pre_rotate(p: str, w: int) -> None:
            if p == 'X':
                qml.H(wires=w)
            elif p == 'Y':
                qml.RX(phi=-np.pi / 2, wires=w)
            # 'Z' -> identity

        def post_rotate(p: str, w: int) -> None:
            if p == 'X':
                qml.H(wires=w)
            elif p == 'Y':
                qml.RX(phi=np.pi / 2, wires=w)

        pre_rotate(p_left, wire_left)
        pre_rotate(p_right, wire_right)
        qml.IsingZZ(phi=theta, wires=[wire_left, wire_right])
        post_rotate(p_right, wire_right)
        post_rotate(p_left, wire_left)

    def _sector_correct(self, raw: str, prev_mixer: str, bbit: int) -> str:
        # Minimal anti-commutation corrections vs RX; mixer-aware rules
        # raw in {ZZ,ZX,XX,ZY}. Return corrected in {ZZ, ZY, YZ, XY, YX}
        if raw == 'ZZ':
            return 'ZZ'
        if raw == 'ZX':
            # convert commuting X to Y
            return 'ZY'
        if raw == 'XX':
            if prev_mixer == 'CZ':
                return 'YX' if (bbit & 1) else 'XY'
            else:  # after XY, retain a Z
                return 'YZ' if (bbit & 1) else 'ZY'
        if raw == 'ZY':
            return 'ZY'
        # fallback
        return raw

    # ------------------------------ main circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CRT-XY3-Duplex-Throttle feature map.
        The input data is a sample compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return
        # ensure array
        x = np.asarray(x, dtype=float)
        # logical-to-physical wire order (permutation without SWAPs)
        wire_order = list(range(n))

        # maintain previous corrected sector per pair for ZZ-throttle
        prev_corrected: dict[tuple[int, int], str] = {}

        for l in range(self.n_layers):
            r_l = float(self.R_SEQ[l % len(self.R_SEQ)])
            delta_l = self._delta_step(l)
            rho_l = self._rho(l)
            matching = self._perfect_matching(delta_l, rho_l)

            # ---------------- Pass A uploads: RZ then RX ----------------
            for j in range(n):
                w = wire_order[j]
                fA = self._feature_index('A', l, j)
                # hybrid dither signs
                LZ = self._legendre_sign(self._hash(0xA, l, fA))  # Legendre ±1
                MX = self._mseq_sign(self._hash(0xB, l, fA))      # M-seq ±1
                chiA = self._chi(l, fA)
                rzA = (self.BETA_A + self.EPS * LZ) * float(x[fA])
                rxA = (self.ALPHA_A * r_l * chiA + self.EPS * MX) * float(x[fA])
                qml.RZ(phi=rzA, wires=w)
                qml.RX(phi=rxA, wires=w)

            # ---------------- Mixer A ----------------
            prev_mixer_type = 'CZ' if (l % 2 == 1) else 'XY'
            if l % 2 == 1:
                # CZ-expander (degree≈3 circulant)
                for (u, v) in self._edges_cz_expander(delta_l):
                    wu, wv = wire_order[u], wire_order[v]
                    qml.CZ(wires=[wu, wv])
            else:
                # XY brickwork duplex, triple-tone
                # sublayer S0
                for (u, v) in self._edges_xy_sublayer(0):
                    wu, wv = wire_order[u], wire_order[v]
                    idx0 = int(self._hash(0xC, l, u, v) % 3)
                    phi0 = float(self.XY_TONES[idx0])
                    qml.IsingXY(phi=phi0, wires=[wu, wv])
                # sublayer S1 with cyclic permutation of tones
                for (u, v) in self._edges_xy_sublayer(1):
                    wu, wv = wire_order[u], wire_order[v]
                    idx1_base = int(self._hash(0xC, l, v, u) % 3)
                    idx1 = (idx1_base + 1) % 3
                    phi1 = float(self.XY_TONES[idx1])
                    qml.IsingXY(phi=phi1, wires=[wu, wv])

            # ---------------- J mid-layer on perfect matching ----------------
            de_bruijn = (0, 1, 1, 0)  # order-2 De Bruijn-like orientation stream
            sigma_l = self._mseq_sign(self._hash(0xD, l))

            for (u, v) in matching:
                wu, wv = wire_order[u], wire_order[v]

                # orientation
                psi_uv = int(self._hash(0xE, u, v) % 4)
                orient_bit = de_bruijn[(l + psi_uv) % 4]
                if orient_bit == 0:  # A -> B : src u(A), dst v(B)
                    f_src = self._feature_index('A', l, u)
                    f_dst = self._feature_index('B', l, v)
                else:  # B -> A : src v(B), dst u(A)
                    f_src = self._feature_index('B', l, v)
                    f_dst = self._feature_index('A', l, u)

                # J angle components
                # tri-state micro-chirp
                gpick = int(self._hash(0xF, l, u, v) % 3)
                g_val = (1.0 - self.ETA) if gpick == 1 else ((1.0 + self.ETA) if gpick == 2 else 1.0)
                hJ = 1.0 + self.KAPPA_J * np.cos(
                    2 * np.pi * (self.A_J * f_src + self.B_J * f_dst + self.C_J * l) / self.P_J
                )
                s_uv = self._legendre_sign(self._hash(0x11, u, v))
                t_uv = self._mseq_sign(self._hash(0x12, v, u))
                theta = (
                    self.GAMMA_BASE
                    * self.gamma_scale
                    * g_val
                    * hJ
                    * r_l
                    * (s_uv * float(x[f_src]) + sigma_l * t_uv * float(x[f_dst]))
                )

                # sector selection with pair phase φ_uv and ZZ-throttle
                phi_uv = int(self._hash(0x13, u, v) % 4)
                S4 = ('ZZ', 'ZX', 'XX', 'ZY')
                raw = S4[(l + phi_uv) % 4]

                # throttle check (prevent ZZ twice in a row for the same pair)
                bbit = int(self._hash(0x14, u, v) & 1)
                corrected = self._sector_correct(raw, prev_mixer_type, bbit)
                key_pair = (min(u, v), max(u, v))
                if prev_corrected.get(key_pair, None) == 'ZZ' and corrected == 'ZZ':
                    raw = 'ZX'  # override
                    corrected = self._sector_correct(raw, prev_mixer_type, bbit)

                # apply exp(-i/2 * theta * P)
                if corrected == 'ZZ':
                    qml.IsingZZ(phi=theta, wires=[wu, wv])
                elif corrected == 'ZY':
                    self._apply_pauli_pauli(theta, 'Z', 'Y', wu, wv)
                elif corrected == 'YZ':
                    self._apply_pauli_pauli(theta, 'Y', 'Z', wu, wv)
                elif corrected == 'XY':
                    self._apply_pauli_pauli(theta, 'X', 'Y', wu, wv)
                elif corrected == 'YX':
                    self._apply_pauli_pauli(theta, 'Y', 'X', wu, wv)
                else:
                    # fallback safety
                    qml.IsingZZ(phi=theta, wires=[wu, wv])

                prev_corrected[key_pair] = corrected

            # ---------------- Pass B uploads: RZ then RY ----------------
            for j in range(n):
                w = wire_order[j]
                fB = self._feature_index('B', l, j)
                LZ = self._legendre_sign(self._hash(0x21, l, fB))
                MY = self._mseq_sign(self._hash(0x22, l, fB))
                chiB = self._chi(l, fB)
                rzB = (self.BETA_B + self.EPS * LZ) * float(x[fB])
                ryB = (self.ALPHA_B * r_l * chiB + self.EPS * MY) * float(x[fB])
                qml.RZ(phi=rzB, wires=w)
                qml.RY(phi=ryB, wires=w)

            # ---------------- Mixer B ----------------
            if l % 2 == 1:
                # XY brickwork duplex, triple-tone
                for (u, v) in self._edges_xy_sublayer(0):
                    wu, wv = wire_order[u], wire_order[v]
                    idx0 = int(self._hash(0x31, l, u, v) % 3)
                    phi0 = float(self.XY_TONES[idx0])
                    qml.IsingXY(phi=phi0, wires=[wu, wv])
                for (u, v) in self._edges_xy_sublayer(1):
                    wu, wv = wire_order[u], wire_order[v]
                    idx1_base = int(self._hash(0x32, l, v, u) % 3)
                    idx1 = (idx1_base + 1) % 3
                    phi1 = float(self.XY_TONES[idx1])
                    qml.IsingXY(phi=phi1, wires=[wu, wv])
            else:
                # CZ-expander
                for (u, v) in self._edges_cz_expander(delta_l):
                    wu, wv = wire_order[u], wire_order[v]
                    qml.CZ(wires=[wu, wv])

            # ---------------- Global H and logical permutation (no SWAPs) ----------------
            for j in range(n):
                qml.H(wires=wire_order[j])

            # logical permutation: rotate labels by delta_l without applying SWAPs
            step = delta_l % n if n > 0 else 0
            if step:
                wire_order = [wire_order[(j - step) % n] for j in range(n)]

        # end of layers
