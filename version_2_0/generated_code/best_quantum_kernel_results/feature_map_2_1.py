import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml


class TriMix3BStaggerV12FeatureMap(BaseFeatureMap):
    """TriMix-3B-Stagger v1.2 feature map.

    Logical structure (fixed): L = 4 upload blocks with staggered single-qubit encoders
    and a single triplet entangling layer active at block ell=3. The map is designed to
    be independent of the number of qubits; it dynamically uses min(n_qubits, S) wires.

    Defaults target strong-yet-stable expressivity on normalized inputs x in [0,1]^F with F=80.

    Args:
        n_qubits (int): number of physical qubits
        S (int, optional): logical register width per block (active wires per upload). Defaults to 40.
        R (int, optional): cyclic stride for feature index offset per block (co-prime to F recommended). Defaults to 7.
        delta1 (int, optional): triplet offset Δ1 (in logical slot indices). Defaults to 7.
        delta2 (int, optional): triplet offset Δ2 (in logical slot indices). Defaults to 11.
        r (int, optional): sparsity for triplets; one triplet every r slots. Defaults to 3.
        alpha_A (float, optional): scale for RX in A/A' passes. Defaults to np.pi.
        beta_A (float, optional): scale for RZ paired with A/A' passes. Defaults to np.pi.
        alpha_B (float, optional): scale for RY in B/C passes. Defaults to np.pi.
        beta_B (float, optional): scale for RZ paired with B/C passes. Defaults to np.pi.
        gamma3 (float, optional): strength of triplet phase. Defaults to np.pi / 6.
        epsilon (float, optional): micro-dither magnitude for multiplicative jitter. Defaults to 1.0 / 12.0.
    """

    def __init__(
        self,
        n_qubits: int,
        S: int = 40,
        R: int = 7,
        delta1: int = 7,
        delta2: int = 11,
        r: int = 3,
        alpha_A: float = np.pi,
        beta_A: float = np.pi,
        alpha_B: float = np.pi,
        beta_B: float = np.pi,
        gamma3: float = np.pi / 6.0,
        epsilon: float = 1.0 / 12.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        # logical register width
        self.S: int = int(S)
        # mapping stride per block (recommended co-prime to F=80)
        self.R: int = int(R)
        # triplet offsets and sparsity
        self.delta1: int = int(delta1)
        self.delta2: int = int(delta2)
        self.r: int = max(1, int(r))
        # encoding scales
        self.alpha_A: float = float(alpha_A)
        self.beta_A: float = float(beta_A)
        self.alpha_B: float = float(alpha_B)
        self.beta_B: float = float(beta_B)
        # triplet strength and micro-dither
        self.gamma3: float = float(gamma3)
        self.epsilon: float = float(epsilon)
        # constants
        self.L: int = 4  # number of logical blocks (fixed)

    # --------------- internal helpers ---------------
    def _offset(self, ell: int, F: int) -> int:
        return ((ell - 1) * self.R) % F

    def _feature_index(self, ell: int, q: int, F: int) -> int:
        return (q + self._offset(ell=ell, F=F)) % F

    def _sign_jitter(self, ell: int, q: int, channel: str) -> float:
        """Deterministic ±1 sequences per channel to implement micro-dither.
        Uses distinct parity mixes for x/y/z channels.
        """
        if channel == "x":
            s = 1 if ((q + 3 * ell) % 2 == 0) else -1
        elif channel == "y":
            s = 1 if ((q + 5 * ell + 1) % 2 == 0) else -1
        else:  # "z"
            s = 1 if ((q + 2 * ell + 1) % 2 == 0) else -1
        return float(s)

    def _apply_axis_pair_A(self, xval: float, q_wire: int, q_parity_even: bool) -> None:
        """Pass A/A': alternating RX-RZ vs RZ-RX per wire parity."""
        # multiplicative micro-dither per axis
        fx = 1.0 + self.epsilon * self._sign_jitter(ell=0, q=q_wire, channel="x")
        fz = 1.0 + self.epsilon * self._sign_jitter(ell=0, q=q_wire, channel="z")
        ax = self.alpha_A * fx * xval
        az = self.beta_A * fz * xval
        if q_parity_even:
            qml.RX(phi=ax, wires=q_wire)
            qml.RZ(phi=az, wires=q_wire)
        else:
            qml.RZ(phi=az, wires=q_wire)
            qml.RX(phi=ax, wires=q_wire)

    def _apply_axis_pair_B(self, xval: float, q_wire: int, q_parity_even: bool) -> None:
        """Pass B/C: alternating RY-RZ vs RZ-RY per wire parity."""
        fy = 1.0 + self.epsilon * self._sign_jitter(ell=1, q=q_wire, channel="y")
        fz = 1.0 + self.epsilon * self._sign_jitter(ell=1, q=q_wire, channel="z")
        ay = self.alpha_B * fy * xval
        az = self.beta_B * fz * xval
        if q_parity_even:
            qml.RY(phi=ay, wires=q_wire)
            qml.RZ(phi=az, wires=q_wire)
        else:
            qml.RZ(phi=az, wires=q_wire)
            qml.RY(phi=ay, wires=q_wire)

    def _mixing_layer(self, S_eff: int, ell: int) -> None:
        """Deterministic staggered CZ pairing to induce light two-qubit mixing.
        Odd ell: pairs (0,1),(2,3),...; Even ell: pairs (1,2),(3,4),...
        """
        start = 0 if (ell % 2 == 1) else 1
        for i in range(start, S_eff - 1, 2):
            qml.CZ(wires=[i, i + 1])

    def _triplet_layer(self, x: np.ndarray, S_eff: int, F: int, ell: int) -> None:
        """Implements J^{(3)} at block ell using canonical parity ladder per triplet:
        CNOT(a->c); CNOT(b->c); RZ(theta)_c; CNOT(b->c); CNOT(a->c)
        where theta = gamma3 * (x_f(a) + s1 x_f(b) + s2 x_f(c)).
        Triplets selected every r slots with offsets delta1, delta2 in logical slot indices.
        """
        if ell != 3:
            return
        if S_eff <= 0:
            return
        for j in range(0, S_eff, self.r):
            qa = j
            qb = (j + self.delta1) % S_eff
            qc = (j + self.delta2) % S_eff
            # feature indices mapped within this block
            fa = self._feature_index(ell=ell, q=qa, F=F)
            fb = self._feature_index(ell=ell, q=qb, F=F)
            fc = self._feature_index(ell=ell, q=qc, F=F)
            xa = float(x[fa])
            xb = float(x[fb])
            xc = float(x[fc])
            s1 = 1.0 if ((j + ell) % 2 == 0) else -1.0
            s2 = 1.0 if ((j + ell + 1) % 2 == 0) else -1.0
            theta = self.gamma3 * (xa + s1 * xb + s2 * xc)
            # implement 3-body ZZ via parity ladder targeting qc
            qml.CNOT(wires=[qa, qc])
            qml.CNOT(wires=[qb, qc])
            qml.RZ(phi=theta, wires=qc)
            qml.CNOT(wires=[qb, qc])
            qml.CNOT(wires=[qa, qc])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of TriMix-3B-Stagger v1.2 feature map.
        The input data is decomposed into F features (expected F=80) with values in [0,1].

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        # number of logical active wires per block cannot exceed available physical qubits
        S_eff: int = min(self.S, self.n_qubits)
        if S_eff <= 0:
            return
        # number of features (default design targets F=80 but we accept any length)
        F: int = int(x.shape[0])

        # iterate logical blocks ell = 1..4 (fixed)
        for ell in range(1, self.L + 1):
            # superposition starter
            for q in range(S_eff):
                qml.Hadamard(wires=q)

            # light two-qubit mixing (staggered)
            self._mixing_layer(S_eff=S_eff, ell=ell)

            # triplet layer active only at ell=3
            self._triplet_layer(x=x, S_eff=S_eff, F=F, ell=ell)

            # per-wire encoding with staggered axis order and micro-dither
            for q in range(S_eff):
                f_idx = self._feature_index(ell=ell, q=q, F=F)
                xval = float(x[f_idx])
                parity_even = (q % 2 == 0)

                if ell in (1, 4):
                    self._apply_axis_pair_A(xval=xval, q_wire=q, q_parity_even=parity_even)
                elif ell == 2:
                    self._apply_axis_pair_B(xval=xval, q_wire=q, q_parity_even=parity_even)
                else:  # ell == 3 (C pass): reuse B-style (RY-RZ) to diversify axes
                    self._apply_axis_pair_B(xval=xval, q_wire=q, q_parity_even=parity_even)
