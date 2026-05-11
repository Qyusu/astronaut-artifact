import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class Biased4RRZminFeatureMap(BaseFeatureMap):
    """BIASED-4RR-Zmin feature map.

    Restored upload–mixer cadence with sparse-ZZ 4-sector pair injections (J),
    round-robin+offset perfect matching, hybrid dither, dual chirps, and co-prime
    scheduling. Independent of the number of qubits.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of cadence layers. Defaults to 5.
        xy_angle (float, optional): XY brickwork angle. Defaults to np.pi/4.
        seed (int, optional): seed for m-sequence dithers. Defaults to 23.
    """

    def __init__(self, n_qubits: int, n_layers: int = 5, xy_angle: float = np.pi / 4, seed: int = 23) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.xy_angle: float = float(xy_angle)
        self.seed: int = int(seed) if seed is not None else 23

        # constants
        self.F: int = 80
        self.alpha_A: float = np.pi / 2
        self.beta_A: float = np.pi
        self.alpha_B: float = np.pi / np.sqrt(2)
        self.beta_B: float = np.pi / np.sqrt(3)
        self.gamma_J: float = np.pi / 6
        self.epsilon: float = 1.0 / 8.0
        self.kappa_L: float = 1.0 / 16.0
        self.kappa_F: float = 1.0 / 16.0
        self.P_L: int = 97
        self.P_F: int = 89
        self.c_chirp: int = 5
        self.a_chirp: int = 7

        # feature strides (co-prime to 80) and layer offsets (co-prime to 80)
        self.sA: int = 13
        self.sB: int = 29
        self.oA: int = 17
        self.oB: int = 31

        # non-Z scaling factors per layer
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.r_list = [1.0, 1.0 / np.sqrt(2.0), 1.0 / phi, 1.0 / np.sqrt(3.0)]

        # round-robin+offset matching setup
        self.coprime_steps = [d for d in range(1, self.n_qubits) if math.gcd(d, self.n_qubits) == 1] or [1]
        r_candidate = 3
        while math.gcd(r_candidate, self.n_qubits) != 1:
            r_candidate += 2
        self.match_offset_multiplier: int = r_candidate

        # 5-layer sector pattern with low-ZZ bias (ZZ appears once per cycle)
        # Base labels: ['ZZ', 'ZX', 'XX', 'ZY', 'ZX']
        self.sector_pattern5: list[str] = ["ZZ", "ZX", "XX", "ZY", "ZX"]

    # ===== utilities =====
    @staticmethod
    def _legendre_sign(n: int, p: int) -> int:
        n_mod = n % p
        if n_mod == 0:
            return -1
        return 1 if pow(n_mod, (p - 1) // 2, p) == 1 else -1

    def _mseq_sign(self, index: int, seed: int) -> int:
        # 16-bit LFSR: x^16 + x^14 + x^13 + x^11 + 1
        period = (1 << 16) - 1
        steps = index % period
        state = (seed & 0xFFFF) or 1
        for _ in range(steps):
            new_bit = ((state >> 15) ^ (state >> 13) ^ (state >> 12) ^ (state >> 10)) & 1
            state = ((state << 1) & 0xFFFF) | new_bit
        return 1 if (state & 1) else -1

    def _chi(self, layer: int, feat: int) -> float:
        phase_L = 2.0 * np.pi * self.c_chirp * float(layer) / float(self.P_L)
        phase_F = 2.0 * np.pi * self.a_chirp * float(feat) / float(self.P_F)
        return (1.0 + self.kappa_L * np.cos(phase_L)) * (1.0 + self.kappa_F * np.cos(phase_F))

    @staticmethod
    def _apply_basis_for_pauli(pauli: str, wire: int) -> None:
        if pauli == 'X':
            qml.Hadamard(wires=wire)
        elif pauli == 'Y':
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)
        # 'Z': no-op

    @staticmethod
    def _undo_basis_for_pauli(pauli: str, wire: int) -> None:
        if pauli == 'X':
            qml.Hadamard(wires=wire)
        elif pauli == 'Y':
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
        # 'Z': no-op

    def _pauli_pair_rotation(self, pa: str, pb: str, theta: float, wires: tuple[int, int]) -> None:
        u, v = wires
        self._apply_basis_for_pauli(pauli=pa, wire=u)
        self._apply_basis_for_pauli(pauli=pb, wire=v)
        qml.IsingZZ(phi=theta, wires=[u, v])
        self._undo_basis_for_pauli(pauli=pb, wire=v)
        self._undo_basis_for_pauli(pauli=pa, wire=u)

    def _cz_expander(self, wire_map: list[int]) -> None:
        n = self.n_qubits
        for d in (1, 2, 3):
            for j in range(n):
                k = (j + d) % n
                if j < k:
                    qml.CZ(wires=[wire_map[j], wire_map[k]])

    def _xy_brickwork(self, wire_map: list[int], layer: int) -> None:
        n = self.n_qubits
        start = layer % 2
        for j in range(start, n - 1, 2):
            qml.IsingXX(phi=self.xy_angle, wires=[wire_map[j], wire_map[j + 1]])
            qml.IsingYY(phi=self.xy_angle, wires=[wire_map[j], wire_map[j + 1]])

    @staticmethod
    def _anticommute_map(latest_axis: str, token: str) -> str:
        """Map a token in {X,Y,Z} to a Pauli that anti-commutes with latest_axis.
        When multiple choices are possible, pick a deterministic one preserving the token if valid.
        """
        if latest_axis == 'X':
            # valid anticommute set: {Z, Y}
            return 'Z' if token == 'Z' else 'Y'
        if latest_axis == 'Y':
            # valid anticommute set: {Z, X}
            return 'Z' if token in ('Z', 'Y') else 'X'
        # latest_axis == 'Z'
        return 'X' if token in ('X', 'Z') else 'Y'

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the BIASED-4RR-Zmin feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        assert x is not None and x.shape[0] == self.F, "Input x must have shape (80,)"

        n = self.n_qubits
        wire_map: list[int] = list(range(n))

        for layer in range(1, self.n_layers + 1):
            r_l = self.r_list[(layer - 1) % len(self.r_list)]
            offA = (layer * self.oA) % self.F
            offB = (layer * self.oB) % self.F

            # Pass A: RZ (unscaled) then RX (scaled + dither + chirps)
            for j in range(n):
                fA = (offA + j * self.sA) % self.F
                LZ_A = self._legendre_sign(n=layer + 11 * fA + 1, p=self.P_L)
                phi_z = (self.beta_A + self.epsilon * LZ_A) * float(x[fA])
                qml.RZ(phi=phi_z, wires=wire_map[j])

                chi_A = self._chi(layer=layer, feat=fA)
                mA = self._mseq_sign(index=layer * self.F + fA, seed=self.seed ^ 0xA5A5)
                phi_x = (self.alpha_A * r_l * chi_A + self.epsilon * mA) * float(x[fA])
                qml.RX(phi=phi_x, wires=wire_map[j])

            # Mixer A: odd -> CZ expander; even -> XY brickwork
            if layer % 2 == 1:
                self._cz_expander(wire_map=wire_map)
            else:
                self._xy_brickwork(wire_map=wire_map, layer=layer)

            # J_l: round-robin+offset perfect matching with low-ZZ biased 4-sector schedule
            Delta_l = self.coprime_steps[(layer - 1) % len(self.coprime_steps)]
            rho_l = (layer * self.match_offset_multiplier) % n
            sigma_l = self._legendre_sign(n=layer, p=self.P_F)
            sector_token = self.sector_pattern5[(layer - 1) % len(self.sector_pattern5)]

            # latest non-Z before J is X (from Pass A)
            latest_axis = 'X'
            base_a, base_b = sector_token[0], sector_token[1]
            pa_token = self._anticommute_map(latest_axis=latest_axis, token=base_a)
            pb_token = self._anticommute_map(latest_axis=latest_axis, token=base_b)

            num_pairs = n // 2
            for k in range(num_pairs):
                u_log = (rho_l + (2 * k) * Delta_l) % n
                v_log = (rho_l + (2 * k + 1) * Delta_l) % n
                u = wire_map[u_log]
                v = wire_map[v_log]

                # Use Pass A features at J
                f_u = (offA + u_log * self.sA) % self.F
                f_v = (offA + v_log * self.sA) % self.F

                s_uv = 1
                t_uv = -1 if (k % 2 == 0) else 1
                theta = self.gamma_J * r_l * (s_uv * float(x[f_u]) + sigma_l * t_uv * float(x[f_v]))
                self._pauli_pair_rotation(pa=pa_token, pb=pb_token, theta=theta, wires=(u, v))

            # Pass B: RZ (unscaled) then RY (scaled + dither + chirps)
            for j in range(n):
                fB = (offB + j * self.sB) % self.F
                LZ_B = self._legendre_sign(n=layer + 17 * fB + 3, p=self.P_L)
                phi_zB = (self.beta_B + self.epsilon * LZ_B) * float(x[fB])
                qml.RZ(phi=phi_zB, wires=wire_map[j])

                chi_B = self._chi(layer=layer, feat=fB)
                mB = self._mseq_sign(index=(layer * self.F + fB) ^ 0x9E37, seed=self.seed ^ 0x5C5C)
                phi_y = (self.alpha_B * r_l * chi_B + self.epsilon * mB) * float(x[fB])
                qml.RY(phi=phi_y, wires=wire_map[j])

            # Mixer B: odd -> XY brickwork; even -> CZ expander
            if layer % 2 == 1:
                self._xy_brickwork(wire_map=wire_map, layer=layer)
            else:
                self._cz_expander(wire_map=wire_map)

            # Global H and co-prime permutation
            for j in range(n):
                qml.Hadamard(wires=wire_map[j])
            # logical permutation by rotating wire map by Delta_l (co-prime step)
            wire_map = [wire_map[(j - Delta_l) % n] for j in range(n)]
