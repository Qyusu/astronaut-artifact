import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from math import gcd


class AXIONNZFeatureMap(BaseFeatureMap):
    """AXION‑NZ: Axis‑diversified, anti‑commuting J with Only Non‑Z scaling.

    A depth-L data re-uploading feature map with deterministic sign dithering,
    perfect-match pair injections, circulant CZ expanders / XY brickwork mixers,
    and co-prime wire permutations. Designed to be independent of qubit count.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers (L). Defaults to 7.
    """

    # Fixed hyperparameters from the idea
    F_DIM: int = 80
    # Upload constants
    alpha_A: float = math.pi / 2.0
    beta_A: float = math.pi
    alpha_B: float = math.pi / math.sqrt(2.0)
    beta_B: float = math.pi / math.sqrt(3.0)
    gamma: float = math.pi / 6.0
    epsilon: float = 1.0 / 8.0

    # Mixer angle
    theta_XY: float = math.pi / 4.0

    # Re-upload strides for feature scheduling (co-prime to 80)
    stride_A: int = 13
    stride_B: int = 29

    # Incommensurate scaling cycle r_l applied only to RX/RY and J
    phi_const: float = (1.0 + math.sqrt(5.0)) / 2.0
    r_cycle: tuple = (
        1.0,
        1.0 / math.sqrt(2.0),
        1.0 / phi_const,
        1.0 / math.sqrt(3.0),
    )

    def __init__(self, n_qubits: int, n_layers: int = 7) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)

        # Precompute deterministic sign dithers and pair signs
        seed_base: int = 377
        self._rng_LZA = np.random.RandomState(seed_base + 101)
        self._rng_LZB = np.random.RandomState(seed_base + 103)
        self._rng_MXA = np.random.RandomState(seed_base + 107)
        self._rng_MYB = np.random.RandomState(seed_base + 109)
        self._rng_suv = np.random.RandomState(seed_base + 211)
        self._rng_tuv = np.random.RandomState(seed_base + 223)

        # Sign tables for dithering: shape (L, F_DIM), entries in {+1, -1}
        self.LZ_A = self._gen_sign_table(self._rng_LZA)
        self.LZ_B = self._gen_sign_table(self._rng_LZB)
        self.MX_A = self._gen_sign_table(self._rng_MXA)
        self.MY_B = self._gen_sign_table(self._rng_MYB)

        # Pair sign codes per layer and pair index
        self.n_pairs: int = self.n_qubits // 2
        if self.n_pairs > 0:
            self.S_uv = self._gen_pair_signs(self._rng_suv)
            self.T_uv = self._gen_pair_signs(self._rng_tuv)
        else:
            self.S_uv = np.zeros((self.n_layers, 0), dtype=int)
            self.T_uv = np.zeros((self.n_layers, 0), dtype=int)

        # Precompute co-prime permutation steps per layer
        self.perm_steps = self._gen_perm_steps()

        # Circulant CZ expander shifts (degree-3 by default): choose first three
        # odd offsets that are distinct modulo n and non-zero.
        self.expander_shifts = self._gen_expander_shifts(degree=3)

    def _gen_sign_table(self, rng: np.random.RandomState) -> np.ndarray:
        vals = rng.randint(low=0, high=2, size=(self.n_layers, self.F_DIM))
        table = np.where(vals == 0, -1, 1).astype(int)
        return table

    def _gen_pair_signs(self, rng: np.random.RandomState) -> np.ndarray:
        if self.n_pairs == 0:
            return np.zeros((self.n_layers, 0), dtype=int)
        vals = rng.randint(low=0, high=2, size=(self.n_layers, self.n_pairs))
        return np.where(vals == 0, -1, 1).astype(int)

    def _gen_perm_steps(self) -> list:
        # Collect a small set of co-prime steps with n_qubits to cycle through
        candidates = [3, 5, 7, 9, 11, 13, 17, 19]
        steps = [c for c in candidates if gcd(self.n_qubits, c) == 1]
        if not steps:
            # Fallback: step 1 is always co-prime
            steps = [1]
        # Repeat or trim to n_layers
        seq = [steps[i % len(steps)] for i in range(self.n_layers)]
        return seq

    def _gen_expander_shifts(self, degree: int = 3) -> list:
        if self.n_qubits <= 1:
            return []
        shifts = []
        k = 1
        while len(shifts) < degree and k < 2 * self.n_qubits:
            if (k % self.n_qubits) != 0 and (k % 2 == 1):  # prefer odd, non-zero
                if (k % self.n_qubits) not in [s % self.n_qubits for s in shifts]:
                    shifts.append(k)
            k += 1
        if not shifts:
            shifts = [1]
        return shifts

    def _layer_offsets(self, layer: int) -> tuple:
        # Deterministic, co-prime offsets for A/B passes
        off_A = (17 * layer) % self.F_DIM
        off_B = (31 * layer + 7) % self.F_DIM
        return off_A, off_B

    def _axis_pattern(self, layer: int) -> str:
        # Diversify two-body axis by layer: 'ZZ' -> 'XX' -> 'ZX' -> repeat
        patt = ["ZZ", "XX", "ZX"]
        return patt[layer % len(patt)]

    def _apply_cz_expander(self, order: list) -> None:
        n = len(order)
        if n < 2:
            return
        seen = set()
        for k in self.expander_shifts:
            for j in range(n):
                u = order[j]
                v = order[(j + k) % n]
                a, b = (u, v) if u <= v else (v, u)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                qml.CZ(wires=[a, b])

    def _apply_xy_brickwork(self, order: list, theta: float) -> None:
        n = len(order)
        if n < 2:
            return
        # Sublayer 1: pairs (0,1), (2,3), ...
        for j in range(0, n - 1, 2):
            u = order[j]
            v = order[j + 1]
            qml.IsingXX(phi=theta, wires=[u, v])
            qml.IsingYY(phi=theta, wires=[u, v])
        # Sublayer 2: pairs (1,2), (3,4), ...
        for j in range(1, n - 1, 2):
            u = order[j]
            v = order[j + 1]
            qml.IsingXX(phi=theta, wires=[u, v])
            qml.IsingYY(phi=theta, wires=[u, v])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the AXION‑NZ feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n == 0:
            return
        # Ensure proper array type and length safety
        x = np.asarray(x).reshape(-1)
        F = self.F_DIM
        # Logical-to-physical wire order
        order = list(range(n))

        for l in range(self.n_layers):
            r_l = self.r_cycle[l % len(self.r_cycle)]
            sigma_l = 1 if (l % 2 == 0) else -1
            off_A, off_B = self._layer_offsets(layer=l)

            # Pass A: RZ (fixed scale) then RX (scaled by r_l)
            fA_idx = [0] * n
            for j in range(n):
                f = (off_A + j * self.stride_A) % F
                fA_idx[j] = f
                w = order[j]
                phi_z = (self.beta_A + self.epsilon * self.LZ_A[l, f]) * float(x[f])
                phi_x = (r_l * self.alpha_A + self.epsilon * self.MX_A[l, f]) * float(x[f])
                qml.RZ(phi=phi_z, wires=w)
                qml.RX(phi=phi_x, wires=w)

            # Perfect-matching pair injection J_l between A and B
            axis_kind = self._axis_pattern(layer=l)
            for m in range(self.n_pairs):
                u = order[2 * m]
                v = order[2 * m + 1]
                fu = fA_idx[2 * m]
                fv = fA_idx[2 * m + 1]
                s_uv = int(self.S_uv[l, m])
                t_uv = int(self.T_uv[l, m])
                angle = self.gamma * r_l * (s_uv * float(x[fu]) + sigma_l * t_uv * float(x[fv]))

                # Implement ZZ/XX/ZX via local Clifford conjugation of IsingZZ
                if axis_kind == "ZZ":
                    qml.IsingZZ(phi=angle, wires=[u, v])
                elif axis_kind == "XX":
                    qml.Hadamard(wires=u)
                    qml.Hadamard(wires=v)
                    qml.IsingZZ(phi=angle, wires=[u, v])
                    qml.Hadamard(wires=u)
                    qml.Hadamard(wires=v)
                else:  # "ZX": map v to X with H
                    qml.Hadamard(wires=v)
                    qml.IsingZZ(phi=angle, wires=[u, v])
                    qml.Hadamard(wires=v)

            # Pass B: RZ (fixed scale) then RY (scaled by r_l)
            for j in range(n):
                f = (off_B + j * self.stride_B) % F
                w = order[j]
                phi_z = (self.beta_B + self.epsilon * self.LZ_B[l, f]) * float(x[f])
                phi_y = (r_l * self.alpha_B + self.epsilon * self.MY_B[l, f]) * float(x[f])
                qml.RZ(phi=phi_z, wires=w)
                qml.RY(phi=phi_y, wires=w)

            # Mixers and basis change
            if (l % 2) == 0:  # odd layer index in 1-based => CZ expander
                self._apply_cz_expander(order=order)
            else:  # even layer (1-based) => XY brickwork
                self._apply_xy_brickwork(order=order, theta=self.theta_XY)

            # Apply H on all wires
            for w in order:
                qml.Hadamard(wires=w)

            # Co-prime permutation of wire order
            step = int(self.perm_steps[l]) % n if n > 0 else 0
            if step != 0 and n > 1:
                order = [order[(j - step) % n] for j in range(n)]
