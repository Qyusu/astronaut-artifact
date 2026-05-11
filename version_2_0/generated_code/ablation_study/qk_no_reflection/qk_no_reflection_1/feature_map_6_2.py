import numpy as np
import math
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class STAGZYRRFeatureMap(BaseFeatureMap):
    """STAG‑ZY‑RR feature map.

    Staggered uploads within each pass; Z/Y‑only anti‑commuting pair injection J between passes
    with round‑robin + offset matching; alternating mixers (XY brickwork at θ=π/4 and CZ ring),
    followed by global H and a co‑prime circulant wire permutation per layer. Angles remain linear in x.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of layers. Defaults to 7.
        gamma (float, optional): pair‑injection base strength. Defaults to np.pi/6.
        epsilon (float, optional): micro‑dither magnitude for ± signs. Defaults to 0.125.
        xy_angle (float, optional): XY brickwork angle. Defaults to np.pi/4.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 7,
        gamma: float = float(np.pi / 6.0),
        epsilon: float = 0.125,
        xy_angle: float = float(np.pi / 4.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.gamma: float = float(gamma)
        self.epsilon: float = float(epsilon)
        self.xy_angle: float = float(xy_angle)

        # fixed design constants
        self.data_dim: int = 80
        # upload scales
        self.alpha_A: float = float(np.pi / 2.0)
        self.beta_A: float = float(np.pi)
        self.alpha_B: float = float(np.pi / np.sqrt(2.0))
        self.beta_B: float = float(np.pi / np.sqrt(3.0))
        # chirps
        self.kappa_L: float = 1.0 / 16.0
        self.kappa_F: float = 1.0 / 16.0
        self.P_L: int = 97  # prime for layer chirp
        self.P_F: int = 89  # prime for feature chirp
        self.chirp_c: int = 5
        self.chirp_a: int = 7
        # legendre primes for dithers
        self.legendre_prime: int = 97
        self.legendre_prime_sigma: int = 97
        # non‑Z‑only layer scaling sequence r_ℓ
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.layer_scale_seq = [
            1.0,
            1.0 / math.sqrt(2.0),
            1.0 / phi,
            1.0 / math.sqrt(3.0),
        ]
        # feature scheduling configuration (co‑prime strides to 80)
        self._feature_strides = [s for s in range(1, self.data_dim) if math.gcd(s, self.data_dim) == 1]
        self.feature_offset_A: int = 13  # co‑prime with 80
        self.feature_offset_B: int = 29  # co‑prime with 80
        # steps coprime with n_qubits for round‑robin
        n = max(1, n_qubits)
        self._coprime_steps_n = [d for d in range(1, max(2, n)) if math.gcd(d, n) == 1] or [1]
        # wire permutation circulant shift per layer (co‑prime with n)
        self.perm_shift_step: int = self._choose_coprime_base(n, prefer=3)
        # round‑robin starting offset multiplier (co‑prime with n)
        self.match_offset_r: int = self._choose_coprime_base(n, prefer=5)
        if self.match_offset_r == self.perm_shift_step:
            alt = self._choose_coprime_base(n, prefer=7)
            self.match_offset_r = alt if alt != self.perm_shift_step else 1
        # M‑sequence (8‑bit LFSR) seeds for passes A/B
        self._lfsr_seed_A: int = 0xA5
        self._lfsr_seed_B: int = 0x5A
        self._lfsr_period: int = 255

    # ------------------------- helpers -------------------------
    def _choose_coprime_base(self, n: int, prefer: int = 3) -> int:
        if n <= 1:
            return 1
        if math.gcd(prefer, n) == 1:
            return prefer
        for d in range(2, n):
            if math.gcd(d, n) == 1:
                return d
        return 1

    def _legendre_sign(self, n: int, p: int) -> int:
        if p <= 2:
            return 1
        n_mod = n % p
        if n_mod == 0:
            return 1
        ls = pow(n_mod, (p - 1) // 2, p)
        return 1 if ls == 1 else -1

    def _lfsr8_advance(self, state: int, steps: int) -> int:
        # taps: x^8 + x^6 + x^5 + x^4 + 1  -> feedback bit = b7 ^ b5 ^ b4 ^ b3
        s = state & 0xFF
        for _ in range(steps):
            b7 = (s >> 7) & 1
            b5 = (s >> 5) & 1
            b4 = (s >> 4) & 1
            b3 = (s >> 3) & 1
            fb = b7 ^ b5 ^ b4 ^ b3
            s = ((s << 1) & 0xFF) | fb
            if s == 0:
                s = 1  # avoid zero lock
        return s

    def _mseq_sign(self, index: int, pass_id: int) -> int:
        seed = self._lfsr_seed_A if pass_id == 0 else self._lfsr_seed_B
        steps = index % self._lfsr_period
        s = self._lfsr8_advance(seed, steps)
        return 1 if (s & 1) == 1 else -1

    def _mseq_index(self, layer: int, feature: int, wire_pos: int, pass_id: int) -> int:
        # low‑correlation indexing with distinct co‑prime weights
        base = (37 * (layer + 1) + 13 * (feature + 1) + 11 * (wire_pos + 3) + (23 if pass_id else 17))
        return base % self._lfsr_period

    def _apply_mixer(self, layer: int, wire_order: list[int]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        if layer % 2 == 0:
            # even layer: XY brickwork in two sub‑layers (0‑start and 1‑start)
            for start in (0, 1):
                for j in range(start, n - 1, 2):
                    qml.IsingXY(phi=self.xy_angle, wires=[wire_order[j], wire_order[j + 1]])
        else:
            # odd layer: CZ ring expander
            for j in range(n):
                qml.CZ(wires=[wire_order[j], wire_order[(j + 1) % n]])

    # ---------------------- feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of STAG‑ZY‑RR feature map.
        The input data is a sample of MNIST image data compressed to 80 PCA features.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return
        wire_order = list(range(n))

        strides = self._feature_strides
        num_strides = len(strides)

        for layer in range(self.layers):
            r_layer = self.layer_scale_seq[layer % len(self.layer_scale_seq)]

            # feature scheduling with co‑prime strides and offsets per pass
            stride_A = strides[(2 * layer) % num_strides]
            stride_B = strides[(2 * layer + 1) % num_strides]
            offset_A = (layer * self.feature_offset_A) % self.data_dim
            offset_B = (layer * self.feature_offset_B) % self.data_dim

            # mixer before Pass A
            self._apply_mixer(layer=layer, wire_order=wire_order)

            # Pass A: staggered RZ/RX per wire parity (position in current wire_order)
            for pos in range(n):
                w = wire_order[pos]
                fA = (offset_A + pos * stride_A) % self.data_dim
                xv = float(x[fA])
                # angles
                lz_sign = self._legendre_sign((layer + 1) * (fA + 1), self.legendre_prime)
                phi_z_A = (self.beta_A + self.epsilon * lz_sign) * xv
                m_sign_A = self._mseq_sign(index=self._mseq_index(layer, fA, pos, pass_id=0), pass_id=0)
                chi_A = (
                    1.0 + self.kappa_L * np.cos(2.0 * np.pi * self.chirp_c * (layer + 1) / self.P_L)
                ) * (
                    1.0 + self.kappa_F * np.cos(2.0 * np.pi * self.chirp_a * fA / self.P_F)
                )
                phi_x_A = (self.alpha_A * r_layer * chi_A + self.epsilon * m_sign_A) * xv
                if (pos % 2) == 1:
                    qml.RZ(phi=phi_z_A, wires=w)
                    qml.RX(phi=phi_x_A, wires=w)
                else:
                    qml.RX(phi=phi_x_A, wires=w)
                    qml.RZ(phi=phi_z_A, wires=w)

            # Pair injection J between passes using round‑robin + offset matching
            if n >= 2:
                Delta = self._coprime_steps_n[layer % len(self._coprime_steps_n)]
                rho = ((layer + 1) * self.match_offset_r) % n
                sigma_l = self._legendre_sign(layer + 1, self.legendre_prime_sigma)
                for k in range(n // 2):
                    u_pos = (rho + (2 * k) * Delta) % n
                    v_pos = (rho + (2 * k + 1) * Delta) % n
                    wu = wire_order[u_pos]
                    wv = wire_order[v_pos]
                    fu = (offset_A + u_pos * stride_A) % self.data_dim
                    fv = (offset_B + v_pos * stride_B) % self.data_dim
                    s_uv = self._legendre_sign(u_pos + fu + 1, self.legendre_prime)
                    t_uv = self._legendre_sign(v_pos + fv + 3, self.legendre_prime)
                    theta = self.gamma * r_layer * (s_uv * float(x[fu]) + sigma_l * t_uv * float(x[fv]))
                    # sector selection: ZZ sparse (1/4 layers); otherwise ensure at least one Y
                    if layer % 4 == 0:
                        pauli_word = "ZZ"
                    else:
                        # alternate which side is Y to balance ZY vs YZ; sometimes choose YY
                        mask = (self._legendre_sign(u_pos + layer + 1, self.legendre_prime) == 1)
                        if (k % 5) == 0:
                            pauli_word = "YY"
                        else:
                            pauli_word = "YZ" if mask else "ZY"
                    qml.PauliRot(theta=theta, pauli_word=pauli_word, wires=[wu, wv])

            # mixer before Pass B
            self._apply_mixer(layer=layer, wire_order=wire_order)

            # Pass B: staggered RZ/RY per wire parity
            for pos in range(n):
                w = wire_order[pos]
                fB = (offset_B + pos * stride_B) % self.data_dim
                xv = float(x[fB])
                lz_sign_b = self._legendre_sign((layer + 1) * (fB + 3), self.legendre_prime)
                phi_z_B = (self.beta_B + self.epsilon * lz_sign_b) * xv
                m_sign_B = self._mseq_sign(index=self._mseq_index(layer, fB, pos, pass_id=1), pass_id=1)
                chi_B = (
                    1.0 + self.kappa_L * np.cos(2.0 * np.pi * self.chirp_c * (layer + 1) / self.P_L)
                ) * (
                    1.0 + self.kappa_F * np.cos(2.0 * np.pi * self.chirp_a * fB / self.P_F)
                )
                phi_y_B = (self.alpha_B * r_layer * chi_B + self.epsilon * m_sign_B) * xv
                if (pos % 2) == 1:
                    qml.RZ(phi=phi_z_B, wires=w)
                    qml.RY(phi=phi_y_B, wires=w)
                else:
                    qml.RY(phi=phi_y_B, wires=w)
                    qml.RZ(phi=phi_z_B, wires=w)

            # global Hadamards at end of layer
            for w in wire_order:
                qml.Hadamard(wires=w)

            # co‑prime circulant permutation of wires for next layer
            if n > 1:
                shift = self.perm_shift_step % n
                if shift:
                    wire_order = wire_order[shift:] + wire_order[:shift]

        # end of feature_map; no measurements
