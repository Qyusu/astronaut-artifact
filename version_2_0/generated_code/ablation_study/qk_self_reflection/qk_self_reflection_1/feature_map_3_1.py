import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from math import sqrt, pi
from typing import List, Tuple


class PaleyConjugatedTriMixFeatureMap(BaseFeatureMap):
    """Paley‑Conjugated TriMix (Adaptive‑ZZ, Bandwidth‑aware Irrational Upload Scales, No‑CCZ).

    A deterministic, device-agnostic, depth-attenuated feature map with
    - TriMix mixers (A: CZ Paley expanders, B: XY bricks, C: conjugated ZZ),
    - bandwidth-aware classical scaling c (bandwidth_scale),
    - weak conjugation amplitudes chi0,
    - attenuation of two-qubit strengths per depth (lambda_xy, lambda_zz),
    - irrational per-feature upload scales and micro-dither,
    - affine permutations and H interleaving.

    Defaults target a 10-qubit noiseless simulator but work for any qubit count.
    """

    def __init__(
        self,
        n_qubits: int,
        bandwidth_scale: float = 1.25,
        theta0: float = float(np.pi / 15.0),
        gamma0: float = float(np.pi / 16.0),
        lambda_xy: float = 0.90,
        lambda_zz: float = 0.90,
        chi0: float = 0.10,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            bandwidth_scale (float, optional): classical pre-scaling c applied to inputs. Defaults to 1.25.
            theta0 (float, optional): base XY entangler angle. Defaults to pi/15.
            gamma0 (float, optional): base ZZ entangler angle (pre-IsingZZ convention). Defaults to pi/16.
            lambda_xy (float, optional): attenuation factor per layer for XY. Defaults to 0.90.
            lambda_zz (float, optional): attenuation factor per layer for ZZ. Defaults to 0.90.
            chi0 (float, optional): RX conjugation amplitude scale. Defaults to 0.10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.bandwidth_scale: float = float(bandwidth_scale)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.lambda_xy: float = float(lambda_xy)
        self.lambda_zz: float = float(lambda_zz)
        self.chi0: float = float(chi0)

        # fixed design constants
        self._m_blocks: int = 3  # cycle length for Paley projections and permutations
        self._eps_micro: float = 1.0 / 8.0  # micro-dither amplitude
        self._phi_golden: float = (1.0 + sqrt(5.0)) / 2.0

        # per-pass base angle constants (data-independent)
        self._alpha_bar_X: float = float(np.pi / 3.5)
        self._beta_bar_X: float = float(np.pi / 1.5)
        self._alpha_bar_Y: float = float(np.pi / 4.0)
        self._beta_bar_Y: float = float(np.pi / np.sqrt(3.0))

        # precompute Paley prime and residue sets for this Q
        self._prime_p: int = self._smallest_prime_congruent_1_mod_4(lower_bound=self.n_qubits + 1)
        self._res_list, self._nres_list = self._paley_residue_lists(self._prime_p)
        # map residues/nonresidues into offsets modulo Q (drop zeros), keep order, unique
        self._res_offsets: List[int] = self._project_offsets_unique(self._res_list, self.n_qubits)
        self._nres_offsets: List[int] = self._project_offsets_unique(self._nres_list, self.n_qubits)

        # choose modest counts to keep entanglement moderate
        self._k_A: int = min(2, max(0, self.n_qubits - 1))
        self._k_C: int = min(3, max(0, self.n_qubits - 1))

        # affine permutation multipliers cycle (filter to be coprime with Q)
        base_a_cycle = [1, 2, 3, 5, 7]
        self._a_cycle: List[int] = [a for a in base_a_cycle if math.gcd(a, max(1, self.n_qubits)) == 1] or [1]

        # precompute χ_j per wire (weak conjugation)
        self._chi_per_wire: List[float] = self._compute_chi_per_wire(self.n_qubits)

    # ---------------------------- helpers ----------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        r = int(math.sqrt(n))
        for k in range(3, r + 1, 2):
            if n % k == 0:
                return False
        return True

    def _smallest_prime_congruent_1_mod_4(self, lower_bound: int) -> int:
        p = max(5, lower_bound)
        if p % 2 == 0:
            p += 1
        while True:
            if p % 4 == 1 and self._is_prime(p):
                return p
            p += 2

    @staticmethod
    def _paley_residue_lists(p: int) -> Tuple[List[int], List[int]]:
        residues = sorted({(k * k) % p for k in range(1, p) if (k * k) % p != 0})
        nrs = sorted([t for t in range(1, p) if t not in residues])
        return residues, nrs

    @staticmethod
    def _unique_preserve_order(seq: List[int]) -> List[int]:
        seen = set()
        out = []
        for x in seq:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def _project_offsets_unique(self, src_list: List[int], Q: int) -> List[int]:
        if Q <= 1:
            return []
        mapped = [v % Q for v in src_list]
        mapped = [v for v in mapped if v != 0]
        return self._unique_preserve_order(mapped)

    def _rotate_take(self, arr: List[int], b: int, k: int) -> List[int]:
        if not arr or k <= 0:
            return []
        b_mod = 0 if len(arr) == 0 else (b % len(arr))
        ro = arr[b_mod:] + arr[:b_mod]
        # drop duplicates while preserving order
        ro = self._unique_preserve_order(ro)
        return ro[: min(k, len(ro))]

    def _chi_j(self, j: int) -> float:
        # χ_j = chi0 * 2π * frac(j/φ), use j+1 to avoid zero alignment
        return float(self.chi0 * 2.0 * np.pi * self._frac((j + 1) / self._phi_golden))

    def _compute_chi_per_wire(self, Q: int) -> List[float]:
        return [self._chi_j(j) for j in range(Q)]

    def _micro_dither(self, f: int, kind: str = "z") -> float:
        # Deterministic +/- 1 sequence via low-discrepancy thresholding
        base = sqrt(11.0) if kind == "z" else sqrt(13.0)
        val = self._frac((f + 1) * base)
        return 1.0 if val >= 0.5 else -1.0

    def _affine_permutation(self, b: int, Q: int) -> List[int]:
        if Q <= 1:
            return [0]
        a = self._a_cycle[b % len(self._a_cycle)]
        bb = b % Q
        # New order specified directly as labels in the new sequence
        return [int((a * j + bb) % Q) for j in range(Q)]

    def _apply_all_H(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _apply_A_mixer(self, offsets: List[int]) -> None:
        Q = self.n_qubits
        if Q <= 1:
            return
        for s in offsets:
            for j in range(Q):
                t = (j + s) % Q
                if j != t:
                    qml.CZ(wires=[j, t])

    def _apply_B_mixer(self, theta_layer: float) -> None:
        Q = self.n_qubits
        if Q <= 1:
            return
        # even-odd bricks
        for j in range(0, Q - 1, 2):
            t = (j + 1) % Q
            if j != t:
                qml.IsingXY(phi=theta_layer, wires=[j, t])
        # odd-even bricks
        for j in range(1, Q - 1, 2):
            t = (j + 1) % Q
            if j != t:
                qml.IsingXY(phi=theta_layer, wires=[j, t])
        # handle wrap for odd Q: couple last and first (kept modestly to avoid double-coupling for even Q)
        if Q % 2 == 1 and Q > 1:
            qml.IsingXY(phi=theta_layer, wires=[Q - 1, 0])

    def _apply_C_mixer(self, offsets: List[int], gamma_layer: float) -> None:
        Q = self.n_qubits
        if Q <= 1:
            return
        # U_chi
        for j in range(Q):
            qml.RX(phi=self._chi_per_wire[j], wires=j)
        # ZZ across offsets
        phi = 2.0 * gamma_layer  # match exp(-i * gamma Z.Z) using IsingZZ(phi)
        for s in offsets:
            for j in range(Q):
                t = (j + s) % Q
                if j != t:
                    qml.IsingZZ(phi=phi, wires=[j, t])
        # U_chi^
        for j in range(Q):
            qml.RX(phi=-self._chi_per_wire[j], wires=j)

    def _upload_layer(self, pass_kind: str, layer_idx: int, x_scaled: np.ndarray) -> None:
        Q = self.n_qubits
        F = int(x_scaled.size)
        for j in range(Q):
            f = (layer_idx - 1) * Q + j
            if f >= F:
                continue  # strict skip-upload
            # irrational multipliers (1-indexed for features)
            fp1 = f + 1
            c_f = self._frac(fp1 * sqrt(2.0))
            d_f = self._frac(fp1 * sqrt(3.0))
            e_f = self._frac(fp1 * sqrt(5.0))
            g_f = self._frac(fp1 * sqrt(7.0))
            # per-feature angles
            if pass_kind == "X":
                alpha_bar = self._alpha_bar_X
                beta_bar = self._beta_bar_X
                alpha_scale = 0.7 + 0.6 * c_f
                beta_scale = 0.7 + 0.6 * d_f
            else:  # "Y"
                alpha_bar = self._alpha_bar_Y
                beta_bar = self._beta_bar_Y
                alpha_scale = 0.7 + 0.6 * e_f
                beta_scale = 0.7 + 0.6 * g_f
            s_z = self._micro_dither(f, kind="z")
            s_r = self._micro_dither(f, kind="r")
            rz = beta_bar * beta_scale * float(x_scaled[f]) * (1.0 + self._eps_micro * s_z)
            ra = alpha_bar * alpha_scale * float(x_scaled[f]) * (1.0 + self._eps_micro * s_r)
            # embedding ops
            qml.RZ(phi=rz, wires=j)
            if pass_kind == "X":
                qml.RX(phi=ra, wires=j)
            else:
                qml.RY(phi=ra, wires=j)
            # S/T scrambler on uploaded wires
            if j % 2 == 0:
                qml.S(wires=j)
            else:
                qml.T(wires=j)

    # ---------------------------- main circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        F = int(x.size)
        if F == 0:
            return
        # classical bandwidth scaling (external tuning recommended)
        x_scaled = self.bandwidth_scale * x.astype(float)

        # number of layers per pass
        Lx = int(np.ceil(F / max(1, Q)))
        Ly = int(np.ceil(F / max(1, Q)))

        # convenience for Paley offsets
        def offset_sets_for_block(b: int) -> Tuple[List[int], List[int]]:
            # alternate projections via rotation by block index b
            S_A = self._rotate_take(self._res_offsets, b, self._k_A)
            S_C = self._rotate_take(self._nres_offsets, b, self._k_C)
            return S_A, S_C

        # Pass X
        for l in range(1, Lx + 1):
            b = l % self._m_blocks
            S_A, S_C = offset_sets_for_block(b)
            # embedding
            self._upload_layer(pass_kind="X", layer_idx=l, x_scaled=x_scaled)
            # A-mixer
            self._apply_A_mixer(S_A)
            self._apply_all_H()
            # B-mixer (attenuated)
            k_eff = max(1, len(S_A) + len(S_C))
            theta_l = float(self.theta0 * (self.lambda_xy ** (l - 1)) * math.sqrt(k_eff / max(1, Q)))
            self._apply_B_mixer(theta_l)
            self._apply_all_H()
            # C-mixer (conjugated ZZ)
            gamma_l = float(self.gamma0 * (self.lambda_zz ** (l - 1)) * math.sqrt(max(1, len(S_C)) / max(1, Q)))
            self._apply_C_mixer(S_C, gamma_l)
            self._apply_all_H()
            # affine permutation
            if Q >= 2:
                perm = self._affine_permutation(b=b, Q=Q)
                if len(perm) == Q:
                    qml.Permute(permutation=perm, wires=list(range(Q)))

        # Pass Y
        for l in range(1, Ly + 1):
            b = (Lx + l) % self._m_blocks
            S_A, S_C = offset_sets_for_block(b)
            # embedding
            self._upload_layer(pass_kind="Y", layer_idx=l, x_scaled=x_scaled)
            # A-mixer
            self._apply_A_mixer(S_A)
            self._apply_all_H()
            # B-mixer (attenuated)
            k_eff = max(1, len(S_A) + len(S_C))
            theta_l = float(self.theta0 * (self.lambda_xy ** (l - 1)) * math.sqrt(k_eff / max(1, Q)))
            self._apply_B_mixer(theta_l)
            self._apply_all_H()
            # C-mixer (conjugated ZZ)
            gamma_l = float(self.gamma0 * (self.lambda_zz ** (l - 1)) * math.sqrt(max(1, len(S_C)) / max(1, Q)))
            self._apply_C_mixer(S_C, gamma_l)
            self._apply_all_H()
            # affine permutation
            if Q >= 2:
                perm = self._affine_permutation(b=b, Q=Q)
                if len(perm) == Q:
                    qml.Permute(permutation=perm, wires=list(range(Q)))
