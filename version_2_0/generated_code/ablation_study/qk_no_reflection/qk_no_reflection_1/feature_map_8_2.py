import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple, Optional


class PairCycleXAltFeatureMap(BaseFeatureMap):
    """PAIR‑CYCLE‑XAlt feature map.

    Two single-qubit passes (A then B) with hybrid dithers and dual chirps, a mid-layer
    pair-injection J with pair-personalized 4-sector scheduling and minimal anti-commutation
    correction, round-robin+offset pairings, alternating mixers, global H, and co-prime
    permutation. Angles are linear in features with incommensurate scalings.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers. Defaults to 8.
        s_A (int, optional): feature stride for Pass A (co-prime to 80 recommended). Defaults to 13.
        s_B (int, optional): feature stride for Pass B (co-prime to 80 recommended). Defaults to 29.
        perm_step (Optional[int], optional): co-prime permutation step; auto-set if None or not co-prime. Defaults to None.
        theta_xy (float, optional): XY brickwork mixing angle. Defaults to np.pi/4.
        gamma (float, optional): pair-injection scale. Defaults to np.pi/6.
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
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(depth)
        self.s_A: int = int(s_A)
        self.s_B: int = int(s_B)
        self.theta_xy: float = float(theta_xy)
        self.gamma: float = float(gamma)

        # constants
        self.F: int = 80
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
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.r_values: List[float] = [1.0, 1.0 / np.sqrt(2.0), 1.0 / phi, 1.0 / np.sqrt(3.0)]

        # Legendre primes and sign-hash coefficients
        self.p_s: int = 257
        self.q_t: int = 263
        self.coeff_s: Tuple[int, int, int, int, int, int] = (5, 7, 11, 13, 17, 19)  # a1..g1
        self.coeff_t: Tuple[int, int, int, int, int, int] = (3, 4, 8, 9, 10, 12)    # a2..g2
        self.p_LZ_A: int = 283
        self.p_LZ_B: int = 293

        # mixers
        self.cz_degrees: Tuple[int, ...] = self._choose_cz_degrees(self.n_qubits)

        # permutation step
        if perm_step is None or math.gcd(int(perm_step), self.n_qubits) != 1:
            self.perm_step: int = self._first_coprime_ge(3)
        else:
            self.perm_step = int(perm_step)

        # coprime steps for round-robin pairing
        self.coprime_steps: List[int] = [d for d in range(1, self.n_qubits) if math.gcd(d, self.n_qubits) == 1]
        if not self.coprime_steps:
            self.coprime_steps = [1]
        # offset stride r (co-prime to n)
        r0 = max(1, (self.n_qubits // 2) - 1)
        while math.gcd(r0, self.n_qubits) != 1:
            r0 += 1
        self.rr_offset_step: int = r0

    # ---------------- helpers ----------------
    def _first_coprime_ge(self, start: int) -> int:
        k = max(2, int(start))
        while math.gcd(k, self.n_qubits) != 1:
            k += 1
        return k

    def _choose_cz_degrees(self, n: int) -> Tuple[int, ...]:
        if n <= 3:
            return (1,)
        return tuple(d for d in (1, 3, 5) if d < n)

    def _legendre_pm1(self, k: int, p: int) -> int:
        m = k % p
        if m == 0:
            return 1
        v = pow(m, (p - 1) // 2, p)
        return 1 if v == 1 else -1

    def _mseq_pm1(self, seed: int) -> int:
        # small xorshift + parity -> {+1,-1}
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
        L = layer + 1
        term_L = 1.0 + self.kappa_L * np.cos(2.0 * np.pi * self.c_chirp * L / self.P_L)
        term_F = 1.0 + self.kappa_F * np.cos(2.0 * np.pi * self.a_chirp * (f % self.F) / self.P_F)
        return float(term_L * term_F)

    def _feature_index_A(self, layer: int, j: int) -> int:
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
            if u != v:
                pairs.append((u, v))
        return pairs

    def _pair_phase(self, u: int, v: int) -> int:
        a, b = (u, v) if u <= v else (v, u)
        # simple symmetric hash then mod 4
        seed = ((a + 1) * 0x9E37 + (b + 1) * 0x79B9) ^ 0xC3
        x = (seed ^ (seed << 5) ^ (seed >> 3)) & 0xFFFF
        return int(x % 4)

    def _scheduled_sector(self, layer: int, u: int, v: int) -> Tuple[str, str]:
        S4: List[Tuple[str, str]] = [("Z", "Z"), ("Z", "X"), ("X", "X"), ("Z", "Y")]
        idx = (layer + self._pair_phase(u, v)) % 4
        P_u, P_v = S4[idx]
        # minimal anti-commutation correction vs RX from Pass A
        if P_u == 'X':
            P_u = 'Y'
        if P_v == 'X':
            P_v = 'Y'
        return P_u, P_v

    def _apply_pauli_rot(self, u: int, v: int, P_u: str, P_v: str, theta: float) -> None:
        word = f"{P_u}{P_v}"
        qml.PauliRot(theta=theta, pauli_word=word, wires=[u, v])

    def _mixer_A(self, layer: int) -> None:
        n = self.n_qubits
        if (layer + 1) % 2 == 1:
            # odd layer -> CZ-expander (circulant degrees)
            seen = set()
            for d in self.cz_degrees:
                for j in range(n):
                    u, v = j, (j + d) % n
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
        if (layer + 1) % 2 == 1:
            # odd -> XY brickwork
            for start in (0, 1):
                for j in range(start, n - 1, 2):
                    qml.IsingXY(phi=self.theta_xy, wires=[j, j + 1])
        else:
            # even -> CZ nearest-neighbor ring
            for j in range(n):
                qml.CZ(wires=[j, (j + 1) % n])

    def _apply_global_H(self) -> None:
        for j in range(self.n_qubits):
            qml.Hadamard(wires=j)

    def _apply_permutation(self, layer: int) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        k = (layer * self.perm_step) % n
        if k == 0:
            return
        # left cyclic rotation by k: [0,1,2,...] -> [k,k+1,...,n-1,0,1,...,k-1]
        new_order = [(i + k) % n for i in range(n)]
        qml.Permute(permutation=new_order, wires=list(range(n)))

    # ---------------- circuit ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of PAIR‑CYCLE‑XAlt feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x).reshape(-1)
        assert x.size >= self.F, "Input feature vector must have at least 80 components."

        for layer in range(self.depth):
            r_l = self.r_values[layer % len(self.r_values)]

            # Pass A: per-qubit RZ then RX
            for j in range(self.n_qubits):
                fA = self._feature_index_A(layer=layer, j=j)
                chiA = self._chirp(layer=layer, f=fA)
                LZ_A = self._legendre_pm1(k=(97 * (layer + 1) + 193 * (fA + 1)), p=self.p_LZ_A)
                MX_A = self._mseq_pm1(seed=((layer + 1) << 8) ^ (fA + 1) ^ 0x35)
                phi_z_A = (self.beta_A + self.epsilon * LZ_A) * float(x[fA])
                phi_x_A = (self.alpha_A * r_l * chiA + self.epsilon * MX_A) * float(x[fA])
                qml.RZ(phi=phi_z_A, wires=j)
                qml.RX(phi=phi_x_A, wires=j)

            # Mixer A
            self._mixer_A(layer=layer)

            # J_l: pair-personalized 4-sector with alternating cross-pass orientation
            pairs = self._round_robin_pairs(layer=layer)
            # layer sign from M-seq on layer
            sigma_l = self._mseq_pm1(seed=(0x9D ^ (layer + 1) * 0x1F))
            odd_layer = ((layer + 1) % 2 == 1)

            for (u, v) in pairs:
                P_u, P_v = self._scheduled_sector(layer=layer, u=u, v=v)

                fAu = self._feature_index_A(layer=layer, j=u)
                fAv = self._feature_index_A(layer=layer, j=v)
                fBu = self._feature_index_B(layer=layer, j=u)
                fBv = self._feature_index_B(layer=layer, j=v)

                a1, b1, c1, d1, e1, g1 = self.coeff_s
                a2, b2, c2, d2, e2, g2 = self.coeff_t
                key_s = a1 * (u + 1) + b1 * (v + 1) + c1 * (layer + 1) + d1 * (fAu + 1) + e1 * (fBv + 1) + g1
                key_t = a2 * (u + 1) + b2 * (v + 1) + c2 * (layer + 1) + d2 * (fBu + 1) + e2 * (fAv + 1) + g2
                s_uv = self._legendre_pm1(k=key_s, p=self.p_s)
                t_uv = self._legendre_pm1(k=key_t, p=self.q_t)

                if odd_layer:
                    theta = self.gamma * r_l * (
                        s_uv * float(x[fAu]) + sigma_l * t_uv * float(x[fBv])
                    )
                else:
                    theta = self.gamma * r_l * (
                        s_uv * float(x[fBu]) + sigma_l * t_uv * float(x[fAv])
                    )

                self._apply_pauli_rot(u=u, v=v, P_u=P_u, P_v=P_v, theta=theta)

            # Pass B: per-qubit RZ then RY
            for j in range(self.n_qubits):
                fB = self._feature_index_B(layer=layer, j=j)
                chiB = self._chirp(layer=layer, f=fB)
                LZ_B = self._legendre_pm1(k=(101 * (layer + 1) + 211 * (fB + 1)), p=self.p_LZ_B)
                MY_B = self._mseq_pm1(seed=((layer + 1) << 9) ^ (fB + 1) ^ 0x6D)
                phi_z_B = (self.beta_B + self.epsilon * LZ_B) * float(x[fB])
                phi_y_B = (self.alpha_B * r_l * chiB + self.epsilon * MY_B) * float(x[fB])
                qml.RZ(phi=phi_z_B, wires=j)
                qml.RY(phi=phi_y_B, wires=j)

            # Mixer B
            self._mixer_B(layer=layer)

            # Global H and co-prime permutation
            self._apply_global_H()
            self._apply_permutation(layer=layer)
