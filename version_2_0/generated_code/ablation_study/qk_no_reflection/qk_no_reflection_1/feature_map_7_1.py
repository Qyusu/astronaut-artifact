import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class Refine4RRCadenceFeatureMap(BaseFeatureMap):
    """REFINE-4RR-Cadence feature map.

    Two-pass re-upload per layer with alternating mixers, a compact anti-commuting
    4-sector pair injection using round-robin+offset perfect matchings, global H,
    and co-prime wire permutations. Designed to be independent of the number of qubits.

    Args:
        n_qubits (int): Number of qubits
        n_layers (int, optional): Number of cadence layers L. Defaults to 4.
        xy_angle (float, optional): XY brickwork coupling angle. Defaults to np.pi/4.
        seed (int, optional): Deterministic seed for m-sequence dithers. Defaults to 23.
    """

    def __init__(self, n_qubits: int, n_layers: int = 4, xy_angle: float = np.pi / 4, seed: int = 23) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.xy_angle: float = float(xy_angle)
        self.seed: int = int(seed) if seed is not None else 23

        # constants and schedules
        self.F: int = 80  # number of PCA features
        # upload coefficients and scalings (non-Z only uses r_l)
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

        # strides for feature scheduling (co-prime with 80)
        self.sA: int = 13
        self.sB: int = 29
        # layer offsets for feature maps (co-prime with 80)
        self.oA: int = 17
        self.oB: int = 31

        # r_l list with incommensurate scalings for non-Z channels and J
        phi_golden = (1.0 + np.sqrt(5.0)) / 2.0
        self.r_list = [1.0, 1.0 / np.sqrt(2.0), 1.0 / phi_golden, 1.0 / np.sqrt(3.0)]

        # precompute co-prime steps C for round-robin perfect matching
        self.coprime_steps = [d for d in range(1, self.n_qubits) if math.gcd(d, self.n_qubits) == 1] or [1]
        # choose offset multiplier r (co-prime with n_qubits) for the matching start index
        # try small integers until gcd(r, n_qubits) == 1 holds
        r_candidate = 3
        while math.gcd(r_candidate, self.n_qubits) != 1:
            r_candidate += 2
        self.match_offset_multiplier: int = r_candidate

    # ===== helpers =====
    @staticmethod
    def _legendre_sign(n: int, p: int) -> int:
        """Compute a ±1 sign using the Legendre symbol (n|p) for odd prime p.
        Returns +1 for residue, -1 for non-residue or zero.
        """
        n_mod = n % p
        if n_mod == 0:
            return -1
        val = pow(n_mod, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _mseq_sign(self, index: int, seed: int) -> int:
        """Maximal-length LFSR m-sequence bit mapped to ±1.
        Uses 16-bit taps: x^16 + x^14 + x^13 + x^11 + 1. Deterministic.
        """
        period = (1 << 16) - 1
        steps = index % period
        state = (seed & 0xFFFF) or 1
        for _ in range(steps):
            # taps at bit positions [15, 13, 12, 10] (0-indexed)
            new_bit = ((state >> 15) ^ (state >> 13) ^ (state >> 12) ^ (state >> 10)) & 1
            state = ((state << 1) & 0xFFFF) | new_bit
        return 1 if (state & 1) else -1

    def _chi(self, layer: int, feat: int) -> float:
        # dual chirps (layer- and feature-wise)
        phase_L = 2.0 * np.pi * self.c_chirp * float(layer) / float(self.P_L)
        phase_F = 2.0 * np.pi * self.a_chirp * float(feat) / float(self.P_F)
        return (1.0 + self.kappa_L * np.cos(phase_L)) * (1.0 + self.kappa_F * np.cos(phase_F))

    @staticmethod
    def _apply_basis_for_pauli(pauli: str, wire: int) -> None:
        # Prepare basis so that IsingZZ implements exp(-i theta/2 P⊗Q)
        if pauli == 'X':
            qml.Hadamard(wires=wire)
        elif pauli == 'Y':
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)
        # 'Z' -> identity

    @staticmethod
    def _undo_basis_for_pauli(pauli: str, wire: int) -> None:
        # Undo basis change in reverse
        if pauli == 'X':
            qml.Hadamard(wires=wire)
        elif pauli == 'Y':
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
        # 'Z' -> identity

    def _pauli_pair_rotation(self, pa: str, pb: str, theta: float, wires: tuple[int, int]) -> None:
        # Implement exp(-i theta/2 Pa ⊗ Pb) via ZZ with local Clifford masks
        u, v = wires
        self._apply_basis_for_pauli(pauli=pa, wire=u)
        self._apply_basis_for_pauli(pauli=pb, wire=v)
        qml.IsingZZ(phi=theta, wires=[u, v])
        self._undo_basis_for_pauli(pauli=pb, wire=v)
        self._undo_basis_for_pauli(pauli=pa, wire=u)

    def _cz_expander(self, wire_map: list[int]) -> None:
        # degree ≈ 3 circulant CZ expander (use distances 1,2,3 once each)
        n = self.n_qubits
        for d in (1, 2, 3):
            for j in range(n):
                k = (j + d) % n
                if j < k:
                    qml.CZ(wires=[wire_map[j], wire_map[k]])

    def _xy_brickwork(self, wire_map: list[int], layer: int) -> None:
        # XY brickwork using alternating nearest-neighbour IsingXX/IsingYY
        n = self.n_qubits
        start = layer % 2  # alternate parity across layers
        for j in range(start, n - 1, 2):
            qml.IsingXX(phi=self.xy_angle, wires=[wire_map[j], wire_map[j + 1]])
            qml.IsingYY(phi=self.xy_angle, wires=[wire_map[j], wire_map[j + 1]])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the REFINE-4RR-Cadence feature map.
        The input sample x has shape (80,) with values in [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure correct shape
        assert x is not None and x.shape[0] == self.F, "Input x must have shape (80,)"

        n = self.n_qubits
        # logical-to-physical wire mapping; we permute logically by rotating this map
        wire_map: list[int] = list(range(n))

        # sectors for compact anti-commuting pair injection: cycle [ZZ, ZY, YY, YZ]
        sector_cycle = [("Z", "Z"), ("Z", "Y"), ("Y", "Y"), ("Y", "Z")]

        for layer in range(1, self.n_layers + 1):
            r_l = self.r_list[(layer - 1) % len(self.r_list)]

            # feature scheduling with co-prime strides and layer-dependent offsets
            offA = (layer * self.oA) % self.F
            offB = (layer * self.oB) % self.F

            # Pass A re-upload: RZ (unscaled) then RX (scaled and dithered)
            for j in range(n):
                fA = (offA + j * self.sA) % self.F
                # Legendre ±1 dither for RZ
                LZ_A = self._legendre_sign(n=layer + 11 * fA + 1, p=self.P_L)
                phi_z = (self.beta_A + self.epsilon * LZ_A) * float(x[fA])
                qml.RZ(phi=phi_z, wires=wire_map[j])

                # RX with incommensurate scaling and dual chirps + M-sequence
                chi_A = self._chi(layer=layer, feat=fA)
                mA = self._mseq_sign(index=layer * self.F + fA, seed=self.seed ^ 0xA5A5)
                phi_x = (self.alpha_A * r_l * chi_A + self.epsilon * mA) * float(x[fA])
                qml.RX(phi=phi_x, wires=wire_map[j])

            # Mixer A: odd layer -> CZ expander; even layer -> XY brickwork
            if layer % 2 == 1:
                self._cz_expander(wire_map=wire_map)
            else:
                self._xy_brickwork(wire_map=wire_map, layer=layer)

            # Round-robin + offset perfect matching and 4-sector anti-commuting injection J_l
            Delta_l = self.coprime_steps[(layer - 1) % len(self.coprime_steps)]
            rho_l = (layer * self.match_offset_multiplier) % n
            sigma_l = self._legendre_sign(n=layer, p=self.P_F)  # low-correlation ± schedule
            sec = sector_cycle[(layer - 1) % 4]

            num_pairs = n // 2
            for k in range(num_pairs):
                u_log = (rho_l + (2 * k) * Delta_l) % n
                v_log = (rho_l + (2 * k + 1) * Delta_l) % n
                u = wire_map[u_log]
                v = wire_map[v_log]

                # use Pass A features for mid-layer coupling
                f_u = (offA + u_log * self.sA) % self.F
                f_v = (offA + v_log * self.sA) % self.F

                s_uv = 1
                t_uv = -1 if (k % 2 == 0) else 1
                theta = self.gamma_J * r_l * (s_uv * float(x[f_u]) + sigma_l * t_uv * float(x[f_v]))

                # Apply exp(-i theta/2 P ⊗ Q) with P,Q from current sector (anti-commuting with latest X uploads)
                self._pauli_pair_rotation(pa=sec[0], pb=sec[1], theta=theta, wires=(u, v))

            # Pass B re-upload: RZ (unscaled) then RY (scaled and dithered)
            for j in range(n):
                fB = (offB + j * self.sB) % self.F
                LZ_B = self._legendre_sign(n=layer + 17 * fB + 3, p=self.P_L)
                phi_zB = (self.beta_B + self.epsilon * LZ_B) * float(x[fB])
                qml.RZ(phi=phi_zB, wires=wire_map[j])

                chi_B = self._chi(layer=layer, feat=fB)
                mB = self._mseq_sign(index=(layer * self.F + fB) ^ 0x9E37, seed=self.seed ^ 0x5C5C)
                phi_y = (self.alpha_B * r_l * chi_B + self.epsilon * mB) * float(x[fB])
                qml.RY(phi=phi_y, wires=wire_map[j])

            # Mixer B: odd layer -> XY brickwork; even layer -> CZ expander
            if layer % 2 == 1:
                self._xy_brickwork(wire_map=wire_map, layer=layer)
            else:
                self._cz_expander(wire_map=wire_map)

            # Global Hadamard on all wires
            for j in range(n):
                qml.Hadamard(wires=wire_map[j])

            # Co-prime wire permutation pi_l: rotate by Delta_l
            # logical permutation j -> (j + Delta_l) mod n is achieved by rotating the map
            wire_map = [wire_map[(j - Delta_l) % n] for j in range(n)]
