import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, cos, pi


class HELIX4DeltaFeatureMap(BaseFeatureMap):
    """HELIX-4-Δ feature map: Co-prime step matching with 4-sector anti-commuting J
    and dual-chirp non-Z dither. Device-agnostic and dynamic in number of qubits.

    Layout per layer ℓ (right-to-left application):
        ... E^B_ℓ -> U^B_ℓ(x) -> J_ℓ(x) -> E^A_ℓ -> U^A_ℓ(x)
      then global H and a co-prime wire permutation.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): number of layers. Defaults to 6 (good balance for 10-qubit).
        stride_A (int, optional): feature stride for Pass A (RZ->RX). Defaults to 13.
        stride_B (int, optional): feature stride for Pass B (RZ->RY). Defaults to 29.
        xy_angle (float, optional): IsingXY brickwork angle. Defaults to np.pi/4 (≈sqrt(iSWAP)).
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 6,
        stride_A: int = 13,
        stride_B: int = 29,
        xy_angle: float = np.pi / 4,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.stride_A: int = int(stride_A)
        self.stride_B: int = int(stride_B)
        self.xy_angle: float = float(xy_angle)

        # Fixed design constants
        self.alpha_A: float = np.pi / 2.0
        self.beta_A: float = np.pi
        self.alpha_B: float = np.pi / np.sqrt(2.0)
        self.beta_B: float = np.pi / np.sqrt(3.0)
        self.gamma_J: float = np.pi / 6.0
        self.epsilon: float = 1.0 / 8.0

        # Dual chirp parameters
        self.kappa_L: float = 1.0 / 16.0
        self.kappa_F: float = 1.0 / 16.0
        self.P_L: int = 97
        self.P_F: int = 89
        self.c_layer: int = 5
        self.a_feat: int = 7

        # Non-Z-only layer scaling cycle r_ℓ
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.r_cycle: tuple[float, ...] = (
            1.0,
            1.0 / np.sqrt(2.0),
            1.0 / phi,
            1.0 / np.sqrt(3.0),
        )

        # 4-sector cycle: ZZ -> ZX -> XX -> ZY (then repeat)
        self._sector_cycle: tuple[tuple[str, str], ...] = (
            ("Z", "Z"),
            ("Z", "X"),
            ("X", "X"),
            ("Z", "Y"),
        )

        # Feature re-upload offsets per layer (co-prime to 80)
        self._A_layer_offset: int = 17
        self._B_layer_offset: int = 23

        # Co-prime steps for round-robin matching and permutations
        self._coprime_steps: list[int] = self._compute_coprime_steps(self.n_qubits)
        if len(self._coprime_steps) == 0:
            self._coprime_steps = [1]

        # M-sequence for non-Z dither (length 127 > 80)
        self._mseq_len: int = 127
        self._M_base: list[int] = self._lfsr_mseq(bits=7, taps=(7, 6), seed=0x5D)
        self._MX_shift0: int = 0
        self._MY_shift0: int = 41  # coprime shift to decorrelate

        # Legendre prime for Z-channel and sigma_ℓ signs
        self._legendre_p: int = 97
        self._LZ_shift_A: int = 5
        self._LZ_shift_B: int = 11

    # ---------------- helpers ----------------
    def _compute_coprime_steps(self, n: int) -> list[int]:
        return [d for d in range(1, max(1, n)) if gcd(d, n) == 1]

    def _round_robin_pairs(self, step: int) -> list[tuple[int, int]]:
        n = self.n_qubits
        if n < 2:
            return []
        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        # u runs over multiples of 2*step to ensure disjointness
        for k in range(n):
            u = (2 * k * step) % n
            v = (u + step) % n
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((u, v))
                if len(pairs) == n // 2:
                    break
        return pairs

    def _permute_layer(self, layer_idx1: int) -> None:
        # Affine co-prime permutation: j -> s*j + r mod n
        n = self.n_qubits
        if n <= 1:
            return
        C = self._coprime_steps
        s = C[(2 * layer_idx1 + 1) % len(C)]
        r = (layer_idx1 * (layer_idx1 + 3)) % n
        perm = [int((s * j + r) % n) for j in range(n)]
        qml.Permute(permutation=perm, wires=list(range(n)))

    def _legendre_sign(self, idx: int) -> int:
        p = self._legendre_p
        a = idx % p
        if a == 0:
            return 1
        ls = pow(a, (p - 1) // 2, p)
        return -1 if ls == p - 1 else 1

    def _mseq_sign(self, pos: int, shift0: int) -> int:
        return self._M_base[(pos + shift0) % self._mseq_len]

    def _lfsr_mseq(self, bits: int, taps: tuple[int, ...], seed: int) -> list[int]:
        # Galois LFSR; taps 1-based; output map bit 1 -> +1, bit 0 -> -1
        state = seed & ((1 << bits) - 1)
        if state == 0:
            state = 1
        seq: list[int] = []
        for _ in range((1 << bits) - 1):
            out = state & 1
            seq.append(1 if out else -1)
            fb = 0
            for t in taps:
                fb ^= (state >> (t - 1)) & 1
            state >>= 1
            if fb:
                state |= (1 << (bits - 1))
        return seq

    def _chirp_layer(self, layer_idx1: int) -> float:
        return 1.0 + self.kappa_L * cos(2.0 * pi * self.c_layer * layer_idx1 / self.P_L)

    def _chirp_feature(self, f: int) -> float:
        return 1.0 + self.kappa_F * cos(2.0 * pi * self.a_feat * f / self.P_F)

    def _apply_basis(self, pauli: str, wire: int, inverse: bool = False) -> None:
        # Local Clifford U with U Z U^† = pauli; inverse applies U^†
        if pauli == "Z":
            return
        if not inverse:
            # X: H; Y: S H (apply H then S in forward order)
            qml.Hadamard(wires=wire)
            if pauli == "Y":
                qml.S(wires=wire)
        else:
            # Inverse of (S H) is (H S^†); inverse of H is H
            if pauli == "Y":
                qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)

    def _pauli_exp_two_qubit(self, theta: float, wires: tuple[int, int], P: str, Q: str) -> None:
        # Implement exp(-i theta/2 P⊗Q) using IsingZZ with basis conjugations
        u, v = wires
        self._apply_basis(pauli=P, wire=u, inverse=False)
        self._apply_basis(pauli=Q, wire=v, inverse=False)
        qml.IsingZZ(phi=theta, wires=(u, v))
        self._apply_basis(pauli=P, wire=u, inverse=True)
        self._apply_basis(pauli=Q, wire=v, inverse=True)

    def _mixer_layer(self, kind: str) -> None:
        # Brickwork on a ring with two offsets (even/odd starts)
        n = self.n_qubits
        if n < 2:
            return
        if kind == "cz":
            for start in (0, 1):
                for i in range(start, n + start - 1, 2):
                    a = i % n
                    b = (i + 1) % n
                    qml.CZ(wires=(a, b))
        elif kind == "xy":
            for start in (0, 1):
                for i in range(start, n + start - 1, 2):
                    a = i % n
                    b = (i + 1) % n
                    qml.IsingXY(phi=self.xy_angle, wires=(a, b))

    # --------------- feature indexers ---------------
    def _fA(self, j: int, layer_idx1: int, m: int) -> int:
        return int((self.stride_A * j + self._A_layer_offset * layer_idx1) % m)

    def _fB(self, j: int, layer_idx1: int, m: int) -> int:
        return int((self.stride_B * j + self._B_layer_offset * layer_idx1) % m)

    # ---------------- main circuit ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the HELIX-4-Δ quantum feature map.
        The input data is a sample compressed to 80 features by PCA and normalized to [0,1].

        Args:
            x (np.ndarray): input data shape is (80,), but implementation is generic in len(x).
        """
        n = self.n_qubits
        if n == 0:
            return
        m = int(x.shape[0])

        for ell in range(self.n_layers):
            layer_idx1 = ell + 1
            r_l = float(self.r_cycle[ell % len(self.r_cycle)])

            # Pass A: RZ then RX on each wire
            layer_chirp = self._chirp_layer(layer_idx1=layer_idx1)
            for j in range(n):
                fA = self._fA(j=j, layer_idx1=layer_idx1, m=m)
                feat_chirp = self._chirp_feature(f=fA)
                LzA = self._legendre_sign(fA + self._LZ_shift_A * layer_idx1)
                Mx = self._mseq_sign(fA + 13 * layer_idx1, self._MX_shift0)

                phi_z = (self.beta_A + self.epsilon * LzA) * float(x[fA])
                phi_x = (self.alpha_A * r_l * layer_chirp * feat_chirp + self.epsilon * Mx) * float(x[fA])

                qml.RZ(phi=phi_z, wires=j)
                qml.RX(phi=phi_x, wires=j)

            # Mixer E^A: alternate by layer parity (odd: CZ-expander, even: XY)
            kind_A = "cz" if (layer_idx1 % 2 == 1) else "xy"
            self._mixer_layer(kind=kind_A)

            # Data-dependent pair injection J_ℓ with 4-sector anti-commuting selection
            step = self._coprime_steps[ell % len(self._coprime_steps)]
            pairs = self._round_robin_pairs(step=step)
            base_P, base_Q = self._sector_cycle[ell % len(self._sector_cycle)]
            # Enforce anti-commutation with latest non-Z (which is X after Pass A): map X->Y, keep Z
            P_local = "Y" if base_P == "X" else base_P
            Q_local = "Y" if base_Q == "X" else base_Q
            sigma_l = self._legendre_sign(layer_idx1)  # ±1 schedule per layer

            for (u, v) in pairs:
                f_u = self._fA(j=u, layer_idx1=layer_idx1, m=m)
                f_v = self._fA(j=v, layer_idx1=layer_idx1, m=m)
                s_uv = 1 if ((3 * u + 5 * v) % 2 == 0) else -1
                t_uv = 1 if ((u + 2 * v) % 2 == 0) else -1
                theta = self.gamma_J * r_l * (s_uv * float(x[f_u]) + sigma_l * t_uv * float(x[f_v]))
                self._pauli_exp_two_qubit(theta=theta, wires=(u, v), P=P_local, Q=Q_local)

            # Pass B: RZ then RY on each wire
            for j in range(n):
                fB = self._fB(j=j, layer_idx1=layer_idx1, m=m)
                feat_chirp_B = self._chirp_feature(f=fB)
                LzB = self._legendre_sign(fB + self._LZ_shift_B * layer_idx1)
                My = self._mseq_sign(fB + 29 * layer_idx1, self._MY_shift0)

                phi_zB = (self.beta_B + self.epsilon * LzB) * float(x[fB])
                phi_y = (self.alpha_B * r_l * layer_chirp * feat_chirp_B + self.epsilon * My) * float(x[fB])

                qml.RZ(phi=phi_zB, wires=j)
                qml.RY(phi=phi_y, wires=j)

            # Mixer E^B: same alternation per layer (odd: CZ, even: XY)
            kind_B = kind_A
            self._mixer_layer(kind=kind_B)

            # Global Hadamard and co-prime permutation
            for j in range(n):
                qml.Hadamard(wires=j)
            self._permute_layer(layer_idx1=layer_idx1)
