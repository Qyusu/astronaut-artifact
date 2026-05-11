import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt, cos, pi


class ORBIT6RRFeatureMap(BaseFeatureMap):
    """ORBIT-6-RR feature map: Round-Robin Matching with 6-sector anti-commuting pair injection
    and chirped non-Z scales (device-agnostic, dynamic in number of qubits).

    Circuit layout per layer ℓ (1-indexed):
    U = Permute_ℓ -> H^⊗ -> E_B(ℓ) -> U_B(ℓ;x) -> J_ℓ(x) -> E_A(ℓ) -> U_A(ℓ;x)

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): circuit depth (repetitions of the 2-pass upload and entanglers). Defaults to 4.
        stride_A (int, optional): feature stride for Pass A (RZ then RX). Defaults to 13.
        stride_B (int, optional): feature stride for Pass B (RZ then RY). Defaults to 29.
        xy_angle (float, optional): IsingXY brickwork entangler strength. Defaults to np.pi/4.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        stride_A: int = 13,
        stride_B: int = 29,
        xy_angle: float = np.pi / 4,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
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
        self.kappa: float = 1.0 / 16.0
        self.P_chirp: int = 89
        self.chirp_a: int = 7
        self.chirp_b: int = 5
        self.r_cycle: tuple[float, ...] = (
            1.0,
            1.0 / np.sqrt(2.0),
            1.0 / ((1.0 + np.sqrt(5.0)) / 2.0),  # 1/phi
            1.0 / np.sqrt(3.0),
        )
        # Offsets for per-layer feature mapping (co-prime to 80)
        self._A_layer_offset: int = 17
        self._B_layer_offset: int = 23

        # Sector cycle (base): ZZ -> ZX -> XX -> ZY -> XY -> YY
        self._sector_cycle: tuple[tuple[str, str], ...] = (
            ("Z", "Z"),
            ("Z", "X"),
            ("X", "X"),
            ("Z", "Y"),
            ("X", "Y"),
            ("Y", "Y"),
        )

        # Precompute coprime steps for round-robin and permutations
        self._coprime_steps: list[int] = self._compute_coprime_steps(self.n_qubits)
        if len(self._coprime_steps) == 0:
            # fallback to step=1 for degenerate cases (n_qubits in {1})
            self._coprime_steps = [1]

        # LFSR M-sequence base for non-Z micro-dither (length 2^7-1 = 127 > 80)
        self._mseq_len: int = 127
        self._M_base: list[int] = self._lfsr_mseq(bits=7, taps=(7, 6), seed=0x5D)
        # Use cyclic shifts for X/Y channels
        self._MX_shift0: int = 0
        self._MY_shift0: int = 37  # coprime to 127

        # Legendre symbol prime for Z-channel dither
        self._legendre_p: int = 97  # > 80, prime
        self._LZ_shift_A: int = 5
        self._LZ_shift_B: int = 11

    # ---------- helpers ----------
    def _compute_coprime_steps(self, n: int) -> list[int]:
        return [d for d in range(1, max(1, n)) if gcd(d, n) == 1]

    def _round_robin_pairs(self, step: int) -> list[tuple[int, int]]:
        n = self.n_qubits
        if n < 2:
            return []
        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        # Disjoint matching: u runs over multiples of 2*step
        for k in range(n):
            u = (2 * k * step) % n
            v = (u + step) % n
            key = (u, v) if u < v else (v, u)
            if key not in seen:
                seen.add(key)
                pairs.append((u, v))
                if len(pairs) == n // 2:
                    break
        return pairs

    def _permute_layer(self, layer_idx1: int) -> None:
        # Co-prime permutation with affine map j -> s*j + r (mod n)
        n = self.n_qubits
        if n <= 1:
            return
        C = self._coprime_steps
        s = C[((layer_idx1 * 3) + 1) % len(C)]
        r = (layer_idx1 * (layer_idx1 + 1) // 2) % n
        new_order = [int((s * j + r) % n) for j in range(n)]
        qml.Permute(permutation=new_order, wires=list(range(n)))

    def _legendre_sign(self, idx: int) -> int:
        # Return +/-1 using Legendre symbol modulo prime p (treat 0 as +1)
        p = self._legendre_p
        a = idx % p
        if a == 0:
            return 1
        ls = pow(a, (p - 1) // 2, p)
        return -1 if ls == p - 1 else 1

    def _mseq_sign(self, pos: int, shift0: int) -> int:
        return self._M_base[(pos + shift0) % self._mseq_len]

    def _lfsr_mseq(self, bits: int, taps: tuple[int, ...], seed: int) -> list[int]:
        # Galois LFSR producing maximal-length sequence; map bit 1 -> +1, 0 -> -1
        # taps indices are 1-based (e.g., (7,6))
        state = seed & ((1 << bits) - 1)
        if state == 0:
            state = 1
        seq: list[int] = []
        for _ in range((1 << bits) - 1):
            bit = state & 1
            seq.append(1 if bit == 1 else -1)
            fb = 0
            for t in taps:
                fb ^= (state >> (t - 1)) & 1
            state >>= 1
            if fb:
                state |= (1 << (bits - 1))
        return seq

    def _chirp(self, f: int, layer_idx1: int) -> float:
        # Deterministic feature-layer chirp
        return 1.0 + self.kappa * cos(2.0 * pi * (self.chirp_a * f + self.chirp_b * layer_idx1) / self.P_chirp)

    def _apply_basis(self, pauli: str, wire: int, inverse: bool = False) -> None:
        # Local Clifford basis change U with U Z U^† = pauli; if inverse=True, apply U^†
        if pauli == "Z":
            return
        if not inverse:
            # U = H for X; U = S H for Y
            qml.Hadamard(wires=wire)
            if pauli == "Y":
                qml.S(wires=wire)
        else:
            if pauli == "Y":
                qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)

    def _pauli_exp_two_qubit(self, theta: float, wires: tuple[int, int], P: str, Q: str) -> None:
        # Implement exp(-i theta/2 P⊗Q) via conjugation of IsingZZ
        u, v = wires
        self._apply_basis(P, u, inverse=False)
        self._apply_basis(Q, v, inverse=False)
        qml.IsingZZ(phi=theta, wires=(u, v))
        self._apply_basis(P, u, inverse=True)
        self._apply_basis(Q, v, inverse=True)

    def _mixer_layer(self, kind: str) -> None:
        # kind in {"cz", "xy"}; brickwork pattern on ring
        n = self.n_qubits
        if n < 2:
            return
        if kind == "cz":
            for start in (0, 1):
                for i in range(start, n - (n % 2 == 0), 2):
                    a = i
                    b = (i + 1) % n
                    qml.CZ(wires=(a, b))
        elif kind == "xy":
            for start in (0, 1):
                for i in range(start, n - (n % 2 == 0), 2):
                    a = i
                    b = (i + 1) % n
                    qml.IsingXY(phi=self.xy_angle, wires=(a, b))

    # ---------- feature indexers ----------
    def _fA(self, j: int, layer_idx1: int, m: int) -> int:
        return int((self.stride_A * j + self._A_layer_offset * layer_idx1) % m)

    def _fB(self, j: int, layer_idx1: int, m: int) -> int:
        return int((self.stride_B * j + self._B_layer_offset * layer_idx1) % m)

    # ---------- main circuit ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the ORBIT-6-RR quantum feature map circuit.
        The input data is a sample compressed to 80 features by PCA and normalized to [0,1].

        Args:
            x (np.ndarray): input data shape is (80,), but implementation is generic in len(x).
        """
        m = int(x.shape[0])
        n = self.n_qubits
        if n == 0:
            return

        for ell in range(self.n_layers):
            layer_idx1 = ell + 1  # 1-indexed for formulas
            r_l = float(self.r_cycle[ell % len(self.r_cycle)])

            # Pass A: RZ then RX per wire
            for j in range(n):
                fA = self._fA(j=j, layer_idx1=layer_idx1, m=m)
                # Z-channel Legendre sign
                Lz = self._legendre_sign(fA + self._LZ_shift_A * layer_idx1)
                # Non-Z M-seq sign with layer-dependent offset
                Mx = self._mseq_sign(fA + 13 * layer_idx1, self._MX_shift0)
                chirp = self._chirp(f=fA, layer_idx1=layer_idx1)

                phi_z = (self.beta_A + self.epsilon * Lz) * float(x[fA])
                phi_x = (self.alpha_A * r_l * chirp + self.epsilon * Mx) * float(x[fA])

                qml.RZ(phi=phi_z, wires=j)
                qml.RX(phi=phi_x, wires=j)

            # Mixer E^A: alternate by layer (cz <-> xy)
            mixer_A = "cz" if (ell % 2 == 0) else "xy"
            self._mixer_layer(kind=mixer_A)

            # Data-dependent pair injection J_ell: round-robin matching
            step = self._coprime_steps[ell % len(self._coprime_steps)]
            pairs = self._round_robin_pairs(step)
            # Base sector from cycle, then enforce anti-commutation: replace X -> Y
            base_P, base_Q = self._sector_cycle[ell % len(self._sector_cycle)]
            P_local = "Y" if base_P == "X" else base_P
            Q_local = "Y" if base_Q == "X" else base_Q
            sigma_l = 1 if (ell % 2 == 0) else -1

            for (u, v) in pairs:
                f_u = self._fA(j=u, layer_idx1=layer_idx1, m=m)
                f_v = self._fA(j=v, layer_idx1=layer_idx1, m=m)
                # Fixed sign code per pair
                s_uv = 1 if ((3 * u + 5 * v) % 2 == 0) else -1
                t_uv = 1 if ((u + 2 * v) % 2 == 0) else -1
                theta = self.gamma_J * r_l * (s_uv * float(x[f_u]) + sigma_l * t_uv * float(x[f_v]))
                self._pauli_exp_two_qubit(theta=theta, wires=(u, v), P=P_local, Q=Q_local)

            # Pass B: RZ then RY per wire
            for j in range(n):
                fB = self._fB(j=j, layer_idx1=layer_idx1, m=m)
                LzB = self._legendre_sign(fB + self._LZ_shift_B * layer_idx1)
                My = self._mseq_sign(fB + 29 * layer_idx1, self._MY_shift0)
                chirpB = self._chirp(f=fB, layer_idx1=layer_idx1)

                phi_zB = (self.beta_B + self.epsilon * LzB) * float(x[fB])
                phi_y = (self.alpha_B * r_l * chirpB + self.epsilon * My) * float(x[fB])

                qml.RZ(phi=phi_zB, wires=j)
                qml.RY(phi=phi_y, wires=j)

            # Mixer E^B: alternate opposite of E^A
            mixer_B = "xy" if (ell % 2 == 0) else "cz"
            self._mixer_layer(kind=mixer_B)

            # Global Hadamard then co-prime permutation
            for j in range(n):
                qml.Hadamard(wires=j)
            self._permute_layer(layer_idx1=layer_idx1)
