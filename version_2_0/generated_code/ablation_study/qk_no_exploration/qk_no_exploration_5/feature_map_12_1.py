import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt
from typing import Dict, List, Optional


class TriCycleLinSDFeatureMap(BaseFeatureMap):
    """TriCycle-Lin-SD feature map.

    Device-agnostic canonical logical map with allocator/streaming for any number of qubits.
    Implements a tri-cycle long-range two-qubit layer (XX/YY/XY) plus even-rail ZZ and
    linear single-qubit reuploads RX-RZ-RX with deterministic multiplicative dithers and
    optional safe-angle scaling.

    Args:
        n_qubits (int): number of physical qubits (works for any n; evaluated at n=10 by default usage)
        P (int, optional): number of logical passes (depth via reuploading). Defaults to 16.
        use_safe_angles (bool, optional): enable safe-angle scaling. Defaults to True.
        theta_safe (float, optional): safe angle bound for pre-mod-2π linear angles. Defaults to np.pi/3.
        R_step (int, optional): logical stride (must be coprime with 80; auto-adjusted if not). Defaults to 13.
        D_pool (Optional[List[int]], optional): long-range offsets pool. Defaults to [3,7,11,13,17,19,23].
        lambda_xy (float, optional): XY mixing coefficient λ in (x + λ x')/2. Defaults to np.sqrt(2)/2.
    """

    def __init__(
        self,
        n_qubits: int,
        P: int = 16,
        use_safe_angles: bool = True,
        theta_safe: float = np.pi / 3.0,
        R_step: int = 13,
        D_pool: Optional[List[int]] = None,
        lambda_xy: float = np.sqrt(2) / 2.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.P: int = int(P)
        self.use_safe_angles: bool = bool(use_safe_angles)
        self.theta_safe: float = float(theta_safe)
        self.lambda_xy: float = float(lambda_xy)

        # logical system size
        self._LOGICAL_N: int = 80

        # stride (coprime with 80)
        if gcd(R_step, self._LOGICAL_N) != 1:
            # deterministically choose next coprime >= 1
            for s in range(1, self._LOGICAL_N):
                if gcd(s, self._LOGICAL_N) == 1:
                    R_step = s
                    break
        self.R_step: int = int(R_step)

        # D_pool defaults
        if D_pool is None or len(D_pool) == 0:
            D_pool = [3, 7, 11, 13, 17, 19, 23]
        self.D_pool: List[int] = [int(d) % self._LOGICAL_N for d in D_pool]

        # constants
        self._TWO_PI: float = 2.0 * np.pi
        self._DELTA: float = 0.03
        self._Y_BIAS: float = np.pi / 16.0

        # canonical alphas
        phi = (1.0 + sqrt(5.0)) / 2.0
        self._alpha_canonical: Dict[str, float] = {
            "X": 1.0,
            "Z": np.sqrt(2.0) / 2.0,
            "ZZ": np.sqrt(3.0) / 8.0,
            "XX": np.sqrt(2.0) / 8.0,
            "YY": phi / 16.0,
            "XY": 1.0 / 6.0,
        }

        # safe-angle scaling (deterministic, preserves linearity)
        self._alpha: Dict[str, float] = self._compute_safe_alphas()

        # dither phi choices per family
        self._phi_map: Dict[str, float] = {
            "X": phi,                 # golden ratio
            "Z": np.sqrt(2.0),        # sqrt(2)
            "ZZ": np.sqrt(3.0),       # sqrt(3)
            "XX": phi * phi,          # phi^2
            "YY": np.sqrt(2.0),
            "XY": phi,
        }

        # precompute dither tables δ_q^fam for q=0..79
        self._delta_tables: Dict[str, np.ndarray] = {}
        for fam, ph in self._phi_map.items():
            self._delta_tables[fam] = self._make_delta_table(phi_value=ph)

        # long-range family cycle order per pass
        self._long_cycle: List[str] = ["XX", "YY", "XY"]

    def _compute_safe_alphas(self) -> Dict[str, float]:
        # C_max per family
        cmax_xy = (1.0 + self.lambda_xy) / 2.0
        cmax: Dict[str, float] = {
            "X": 1.0,
            "Z": 1.0,
            "ZZ": 1.0,
            "XX": 0.5,
            "YY": 1.0,
            "XY": cmax_xy,
        }
        alphas: Dict[str, float] = {}
        for fam, a_can in self._alpha_canonical.items():
            if self.use_safe_angles:
                a_max = self.theta_safe / (self._TWO_PI * (1.0 + self._DELTA) * cmax[fam])
                alphas[fam] = min(a_can, a_max)
            else:
                alphas[fam] = a_can
        return alphas

    def _make_delta_table(self, phi_value: float) -> np.ndarray:
        q = np.arange(self._LOGICAL_N, dtype=float)
        frac = np.mod(q * phi_value, 1.0)
        delta = 1.0 + self._DELTA * (2.0 * frac - 1.0)
        return delta.astype(float)

    def _i_index(self, q: int, p: int) -> int:
        return int((q + p * self.R_step) % self._LOGICAL_N)

    def _j_index(self, q: int, p: int) -> int:
        return int((q * self.R_step + p) % self._LOGICAL_N)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # normalize input shape
        x_vec = np.asarray(x, dtype=float).ravel()
        if x_vec.size < self._LOGICAL_N:
            pad = np.zeros(self._LOGICAL_N - x_vec.size, dtype=float)
            x_vec = np.concatenate([x_vec, pad], axis=0)
        elif x_vec.size > self._LOGICAL_N:
            x_vec = x_vec[: self._LOGICAL_N]

        # streaming allocator across logical tiles
        n_phys = int(self.n_qubits)
        if n_phys <= 0:
            return

        # per-pass schedule
        for p in range(self.P):
            d_p = int(self.D_pool[p % len(self.D_pool)])
            long_fam = self._long_cycle[p % len(self._long_cycle)]  # 'XX','YY','XY'

            t_start = 0
            while t_start < self._LOGICAL_N:
                tile_len = min(n_phys, self._LOGICAL_N - t_start)
                if tile_len <= 0:
                    break

                # 1) Even-rail ZZ within tile
                if tile_len >= 2:
                    for k in range(0, tile_len - 1, 2):
                        q0 = t_start + k
                        q1 = t_start + k + 1
                        if q1 >= self._LOGICAL_N:
                            continue
                        i0 = self._i_index(q=q0, p=p)
                        i1 = self._i_index(q=q1, p=p)
                        beta = 0.5 * (self._delta_tables["ZZ"][q0] + self._delta_tables["ZZ"][q1])
                        angle = self._TWO_PI * self._alpha["ZZ"] * beta * (x_vec[i0] + x_vec[i1]) * 0.5
                        qml.PauliRot(theta=angle, wires=[k, k + 1], pauli_word="ZZ")

                # 2) Long-range pairings within tile using d_p modulo tile_len
                if tile_len >= 2:
                    d_mod = d_p % tile_len
                    # avoid trivial self-pairing when d_mod == 0
                    if d_mod != 0:
                        for k in range(0, tile_len, 2):
                            k2 = (k + d_mod) % tile_len
                            if k2 == k:
                                continue
                            q0 = t_start + k
                            q1 = t_start + k2
                            i0 = self._i_index(q=q0, p=p)
                            i1 = self._i_index(q=q1, p=p)
                            beta = 0.5 * (self._delta_tables[long_fam][q0] + self._delta_tables[long_fam][q1])
                            if long_fam == "XX":
                                mix = 0.5 * (x_vec[i0] - x_vec[i1])
                                angle = self._TWO_PI * self._alpha["XX"] * beta * mix
                                qml.PauliRot(theta=angle, wires=[k, k2], pauli_word="XX")
                            elif long_fam == "YY":
                                mix = 0.5 * (x_vec[i0] + x_vec[i1])
                                angle = self._TWO_PI * self._alpha["YY"] * beta * mix
                                qml.PauliRot(theta=angle, wires=[k, k2], pauli_word="YY")
                            else:  # "XY"
                                mix = 0.5 * (x_vec[i0] + self.lambda_xy * x_vec[i1])
                                angle = self._TWO_PI * self._alpha["XY"] * beta * mix
                                qml.PauliRot(theta=angle, wires=[k, k2], pauli_word="XY")

                # 3) Single-qubit linear reupload RX-RZ-RX and bias RY(pi/16)
                for k in range(tile_len):
                    ql = t_start + k
                    j_idx = self._j_index(q=ql, p=p)
                    i_idx = self._i_index(q=ql, p=p)
                    theta_x = self._TWO_PI * self._alpha["X"] * self._delta_tables["X"][ql] * x_vec[j_idx]
                    theta_z = self._TWO_PI * self._alpha["Z"] * self._delta_tables["Z"][ql] * x_vec[i_idx]

                    qml.RX(phi=theta_x, wires=k)
                    qml.RZ(phi=theta_z, wires=k)
                    qml.RX(phi=theta_x, wires=k)
                    qml.RY(phi=self._Y_BIAS, wires=k)

                t_start += tile_len
