import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class MixAwareGJLiteFeatureMap(BaseFeatureMap):
    """MIX‑AWARE‑gJ‑Lite: Mixer‑Aware Minimal Correction with Pair‑Feature Chirp (No Doublet).

    Dynamic w.r.t. number of qubits. Angles are linear in input features (non-trainable).
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 7,
        gamma: float = np.pi / 6.0,
        degree_cz: int = 3,
        xy_angle: float = np.pi / 4.0,
        enable_permutation: bool = True,
    ) -> None:
        """Initialize MIX‑AWARE‑gJ‑Lite feature map.

        Args:
            n_qubits (int): number of qubits
            n_layers (int, optional): number of layers. Defaults to 7.
            gamma (float, optional): J-layer interaction scale. Defaults to pi/6.
            degree_cz (int, optional): degree of CZ-expander circulant. Defaults to 3.
            xy_angle (float, optional): angle for XY brickwork mixers. Defaults to pi/4.
            enable_permutation (bool, optional): enable co-prime permutation per layer. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.gamma: float = float(gamma)
        self.degree_cz: int = max(1, int(degree_cz))
        self.xy_angle: float = float(xy_angle)
        self.enable_permutation: bool = bool(enable_permutation)

        # Fixed constants from the design
        self.alpha_A: float = np.pi / 2.0
        self.beta_A: float = np.pi
        self.alpha_B: float = np.pi / np.sqrt(2.0)
        self.beta_B: float = np.pi / np.sqrt(3.0)
        self.eps: float = 1.0 / 8.0
        self.kappa_L: float = 1.0 / 16.0
        self.kappa_F: float = 1.0 / 16.0
        self.kappa_J: float = 1.0 / 20.0
        self.P_L: int = 97
        self.P_F: int = 89
        self.P_J: int = 131
        self.c_chirp: int = 5
        self.a_chirp: int = 7
        self.aJ: int = 11
        self.bJ: int = 17
        self.cJ: int = 7
        self.eta: float = 1.0 / 12.0
        self.S4: List[str] = ["ZZ", "ZX", "XX", "ZY"]

        # r_ell cycle for non-Z-only scaling
        phi_const = (1.0 + np.sqrt(5.0)) / 2.0
        self.r_cycle: List[float] = [1.0, 1.0 / np.sqrt(2.0), 1.0 / phi_const, 1.0 / np.sqrt(3.0)]

        # coprime steps used by matching and mixers
        self.coprimes_n: List[int] = self._coprimes(self.n_qubits) or [1]
        self.r_offset: int = self._choose_coprime_prefer_odd(self.n_qubits)
        self.cz_offsets: List[int] = self.coprimes_n[: max(1, self.degree_cz)]

        # feature schedulers (coprime strides mod 80)
        self.step_A_j: int = 7
        self.step_A_l: int = 13
        self.step_B_j: int = 11
        self.step_B_l: int = 17

    # ---------------- helpers: arithmetic ----------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _coprimes(self, n: int) -> List[int]:
        return [d for d in range(1, n) if self._gcd(d, n) == 1]

    def _choose_coprime_prefer_odd(self, n: int) -> int:
        for d in range(3, n, 2):
            if self._gcd(d, n) == 1:
                return d
        for d in range(2, n):
            if self._gcd(d, n) == 1:
                return d
        return 1

    # ---------------- helpers: hashes/signs ----------------
    @staticmethod
    def _mix_hash(*vals: int) -> int:
        h = 0x9E3779B97F4A7C15
        for v in vals:
            x = (int(v) & 0xFFFFFFFFFFFFFFFF)
            h ^= x + 0x9E3779B97F4A7C15 + ((h << 6) & 0xFFFFFFFFFFFFFFFF) + (h >> 2)
            h &= 0xFFFFFFFFFFFFFFFF
        return h

    @staticmethod
    def _legendre_sign(n: int, p: int) -> int:
        n_mod = n % p
        if n_mod == 0:
            return 1
        v = pow(n_mod, (p - 1) // 2, p)
        return 1 if v == 1 else -1

    def _mseq_sign(self, *vals: int) -> int:
        x = self._mix_hash(*vals) | 1
        x ^= (x >> 12)
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27)
        x = (x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
        return 1 if (x & 1) else -1

    # ---------------- feature routing ----------------
    def _fA(self, ell: int, j: int, d: int = 80) -> int:
        return (j * self.step_A_j + ell * self.step_A_l) % d

    def _fB(self, ell: int, j: int, d: int = 80) -> int:
        return (j * self.step_B_j + (2 * ell + 1) * self.step_B_l) % d

    # ---------------- chirps ----------------
    def _dual_chirp(self, ell: int, f: int) -> float:
        c1 = 1.0 + self.kappa_L * math.cos(2.0 * math.pi * self.c_chirp * ell / self.P_L)
        c2 = 1.0 + self.kappa_F * math.cos(2.0 * math.pi * self.a_chirp * f / self.P_F)
        return c1 * c2

    def _pair_feature_chirp(self, f_src: int, f_dst: int, ell: int) -> float:
        arg = 2.0 * math.pi * (self.aJ * f_src + self.bJ * f_dst + self.cJ * ell) / self.P_J
        return 1.0 + self.kappa_J * math.cos(arg)

    # ---------------- mixers ----------------
    def _mixer_A_type(self, ell: int) -> str:
        return "CZ" if (ell % 2 == 1) else "XY"

    def _apply_mixer_A(self, ell: int) -> None:
        mtype = self._mixer_A_type(ell)
        if mtype == "CZ":
            seen = set()
            n = self.n_qubits
            for d in self.cz_offsets:
                for j in range(n):
                    a = j
                    b = (j + d) % n
                    if a == b:
                        continue
                    key = (min(a, b), max(a, b))
                    if key in seen:
                        continue
                    seen.add(key)
                    qml.CZ(wires=[a, b])
        else:
            start = ell % 2
            for j in range(start, self.n_qubits - 1, 2):
                qml.IsingXY(phi=self.xy_angle, wires=[j, j + 1])

    def _apply_mixer_B(self, ell: int) -> None:
        if ell % 2 == 1:
            start = (ell + 1) % 2
            for j in range(start, self.n_qubits - 1, 2):
                qml.IsingXY(phi=self.xy_angle, wires=[j, j + 1])
        else:
            seen = set()
            n = self.n_qubits
            for d in self.cz_offsets:
                for j in range(n):
                    a = j
                    b = (j + d) % n
                    if a == b:
                        continue
                    key = (min(a, b), max(a, b))
                    if key in seen:
                        continue
                    seen.add(key)
                    qml.CZ(wires=[a, b])

    # ---------------- two-Pauli rotations via ZZ conjugation ----------------
    def _to_Z_basis(self, wire: int, P: str) -> str:
        if P == "Z":
            return "I"
        if P == "X":
            qml.H(wires=wire)
            return "H"
        if P == "Y":
            qml.RX(phi=+np.pi / 2.0, wires=wire)
            return "RXp2"
        return "I"

    def _from_Z_basis(self, wire: int, tag: str) -> None:
        if tag == "H":
            qml.H(wires=wire)
        elif tag == "RXp2":
            qml.RX(phi=-np.pi / 2.0, wires=wire)

    def _apply_two_pauli_rotation(self, u: int, v: int, P: str, Q: str, theta: float) -> None:
        tag_u = self._to_Z_basis(u, P)
        tag_v = self._to_Z_basis(v, Q)
        qml.IsingZZ(phi=theta, wires=[u, v])
        self._from_Z_basis(u, tag_u)
        self._from_Z_basis(v, tag_v)

    # ---------------- sector correction ----------------
    @staticmethod
    def _replace_X_by_Y(pauli: str) -> str:
        return pauli.replace('X', 'Y')

    def _correct_sector(self, raw: str, mixerA: str, b_uv: int) -> str:
        if mixerA == "CZ":
            return self._replace_X_by_Y(raw)
        # mixerA == XY: convert minimal Xs; if XX -> YZ/ZY by b_uv
        a, b = raw[0], raw[1]
        if a == 'X' and b == 'X':
            return "YZ" if (b_uv % 2 == 0) else "ZY"
        if a == 'X' and b != 'X':
            return "Y" + b
        if a != 'X' and b == 'X':
            return a + "Y"
        return raw

    # ---------------- matching ----------------
    def _matching(self, ell: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2:
            return []
        C = self.coprimes_n
        Delta = C[ell % len(C)]
        rho = (ell * self.r_offset) % n
        pairs: List[Tuple[int, int]] = []
        for k in range(n // 2):
            u = (rho + (2 * k) * Delta) % n
            v = (rho + (2 * k + 1) * Delta) % n
            if u != v:
                pairs.append((u, v))
        return pairs

    # ---------------- J-layer components ----------------
    def _phi_uv_mod4(self, u: int, v: int) -> int:
        return int(self._mix_hash(u + 3, v + 11) % 4)

    def _pair_signs(self, u: int, v: int) -> Tuple[int, int]:
        key = (u + 1) * 131 + (v + 1) * 137
        s_uv = self._legendre_sign(key + 17, 257)
        t_uv = self._mseq_sign(key, 0xC0FFEE)
        return s_uv, t_uv

    def _layer_sign(self, ell: int) -> int:
        return self._mseq_sign(ell, 0xABCDEF)

    def _tri_state(self, u: int, v: int, ell: int, sector: str) -> float:
        h = self._mix_hash(u, v, ell, ord(sector[0]) * 31 + ord(sector[1])) % 3
        if h == 0:
            return 1.0
        if h == 1:
            return 1.0 - self.eta
        return 1.0 + self.eta

    # ---------------- Passes ----------------
    def _pass_A(self, ell: int, x: np.ndarray) -> None:
        r_l = self.r_cycle[ell % len(self.r_cycle)]
        for j in range(self.n_qubits):
            f = self._fA(ell, j, 80)
            x_f = float(x[f])
            LZ = self._legendre_sign((ell + 1) * (j + 3), 997)
            MX = self._mseq_sign(ell, j, 0xA3)
            chirp = self._dual_chirp(ell, f)
            phi_z = (self.beta_A + self.eps * LZ) * x_f
            phi_x = (self.alpha_A * r_l * chirp + self.eps * MX) * x_f
            qml.RZ(phi=phi_z, wires=j)
            qml.RX(phi=phi_x, wires=j)

    def _pass_B(self, ell: int, x: np.ndarray) -> None:
        r_l = self.r_cycle[ell % len(self.r_cycle)]
        for j in range(self.n_qubits):
            f = self._fB(ell, j, 80)
            x_f = float(x[f])
            LZ = self._legendre_sign((ell + 5) * (j + 7), 983)
            MY = self._mseq_sign(ell, j, 0x5E)
            chirp = self._dual_chirp(ell, f)
            phi_z = (self.beta_B + self.eps * LZ) * x_f
            phi_y = (self.alpha_B * r_l * chirp + self.eps * MY) * x_f
            qml.RZ(phi=phi_z, wires=j)
            qml.RY(phi=phi_y, wires=j)

    # ---------------- J-layer ----------------
    def _J_layer(self, ell: int, x: np.ndarray) -> None:
        pairs = self._matching(ell)
        mixerA = self._mixer_A_type(ell)
        sigma_l = self._layer_sign(ell)
        r_l = self.r_cycle[ell % len(self.r_cycle)]
        for (u, v) in pairs:
            phi_uv = self._phi_uv_mod4(u, v)
            raw = self.S4[(ell + phi_uv) % 4]
            b_uv = int(self._mix_hash(u, v, 0xBEEF) & 1)
            tilde = self._correct_sector(raw, mixerA, b_uv)
            s_uv, t_uv = self._pair_signs(u, v)
            # orientation
            A_to_B = ((ell + phi_uv) % 2 == 0)
            if A_to_B:
                f_src = self._fA(ell, u, 80)
                f_dst = self._fB(ell, v, 80)
            else:
                f_src = self._fB(ell, u, 80)
                f_dst = self._fA(ell, v, 80)
            g_tri = self._tri_state(u, v, ell, tilde)
            h_pair = self._pair_feature_chirp(f_src, f_dst, ell)
            Theta = self.gamma * g_tri * h_pair * r_l * (
                s_uv * float(x[f_src]) + sigma_l * t_uv * float(x[f_dst])
            )
            self._apply_two_pauli_rotation(u, v, tilde[0], tilde[1], Theta)

    # ---------------- permutation ----------------
    def _permute_wires(self, ell: int) -> None:
        if not self.enable_permutation or self.n_qubits < 2:
            return
        step = 2 * ell + 1
        n = self.n_qubits
        if self._gcd(step, n) != 1:
            for k in range(step + 2, step + 2 * n + 1, 2):
                if self._gcd(k, n) == 1:
                    step = k
                    break
        # implement as repeated 1-site cyclic shift (depth-friendly SWAP chain)
        for _ in range(step % n):
            for j in range(0, self.n_qubits - 1):
                qml.SWAP(wires=[j, j + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        for ell in range(self.n_layers):
            # Pass A → Mixer A → J → Pass B → Mixer B → global H → permutation
            self._pass_A(ell, x)
            self._apply_mixer_A(ell)
            self._J_layer(ell, x)
            self._pass_B(ell, x)
            self._apply_mixer_B(ell)
            for j in range(self.n_qubits):
                qml.H(wires=j)
            self._permute_wires(ell)
