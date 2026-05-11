import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple


class CSCRAMPlusPlusPTISFeatureMap(BaseFeatureMap):
    """C-SCRAM++ PTIS feature map.

    Implements the "Parity-Twin with Incommensurate Scales" (PTIS) map with
    variance-aware presets, orthogonal sign masks, and device-agnostic ring wiring.

    Notes/assumptions:
    - The input x is expected to be a single preprocessed sample of length F (default F=80).
      Use the documented presets at the dataset level: 'unit_clip' or 'unit_variance'.
      Angles remain linear in x.
    - Circuit scales to any number of qubits Q = n_qubits; default testing at Q=10.
    - No measurements are performed here; this is a pure feature-state preparation.

    Hyperparameters (with safe defaults):
    - preset: selects non-trainable scale preset ('unit_clip' or 'unit_variance').
    - r, Delta, delta, delta_p: coprime modular parameters for index maps.
    - enable_nonclifford: optional deterministic non-Clifford toggle (OFF by default).
    - nonclifford_period: every T-th block applies RX layer inside the scrambler when schedule == 'I'.
    """

    def __init__(
        self,
        n_qubits: int,
        preset: str = "unit_clip",
        r: int = 13,
        Delta: int = 21,
        delta: int = 7,
        delta_p: int = 9,
        enable_nonclifford: bool = False,
        nonclifford_period: int = 7,
    ) -> None:
        """Initialize the C-SCRAM++ PTIS feature map.

        Args:
            n_qubits (int): number of qubits Q.
            preset (str, optional): variance-aware scale preset ('unit_clip' or 'unit_variance'). Defaults to 'unit_clip'.
            r (int, optional): coprime multiplier for sigma map. Defaults to 13.
            Delta (int, optional): block stride for sigma map. Defaults to 21.
            delta (int, optional): parity shift for tau map. Defaults to 7.
            delta_p (int, optional): parity shift for tau' map. Defaults to 9.
            enable_nonclifford (bool, optional): enable deterministic RX insertion in scrambler. Defaults to False.
            nonclifford_period (int, optional): period T for RX insertion if enabled. Defaults to 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # preset scales (non-trainable constants)
        self.preset: str = preset
        if self.preset not in {"unit_clip", "unit_variance"}:
            self.preset = "unit_clip"
        if self.preset == "unit_clip":
            self.beta_y = 0.50
            self.beta_z = 0.71
            self.beta_p = 0.81
        else:  # unit_variance
            # documented ~1/sqrt(3) reduction relative to unit_clip
            self.beta_y = 0.29
            self.beta_z = 0.41
            self.beta_p = 0.47

        # coprime modular parameters (validated against F inside feature_map)
        self.r_default = r
        self.Delta_default = Delta
        self.delta_default = delta
        self.delta_p_default = delta_p

        # scrambler schedule (fixed small Clifford set)
        self._scrambler_schedule: List[str] = ["I", "H", "S", "HS"]

        # optional fixed non-Clifford toggle
        self.enable_nonclifford: bool = enable_nonclifford
        self.nonclifford_period: int = max(1, int(nonclifford_period))
        self._gamma_nc: float = np.pi * np.sqrt(2.0) / 7.0  # fixed irrational multiple

        # parity scale sequence (deterministic, incommensurate)
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self._alpha_p_bases: List[float] = [
            np.pi / phi,
            np.pi / np.sqrt(3.0),
            np.pi / np.sqrt(5.0),
            np.pi / np.sqrt(7.0),
        ]
        self._parity_cycle_len: int = len(self._alpha_p_bases)

    # ----------------------- internal utilities -----------------------
    def _choose_coprime(self, F: int, preferred: int) -> int:
        """Pick a value coprime to F, falling back deterministically if needed.
        """
        if gcd(preferred, F) == 1:
            return preferred
        fallback = [5, 7, 9, 11, 13, 17, 19, 23, 29, 31, 37]
        for v in fallback:
            if gcd(v, F) == 1:
                return v
        return 1  # extremely unlikely; degenerates to identity-like mapping

    def _hadamard(self, n: int) -> np.ndarray:
        """Construct Sylvester Hadamard matrix of order n (n is a power of two)."""
        H = np.array([[1]], dtype=np.int8)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _hadamard_sign_masks(self, B: int, Q: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Create deterministic near-orthogonal ±1 masks s^y, s^z, s^p, s^{p'} of shape (B, Q)."""
        n = 1
        need = max(Q, B * Q)
        while n < need:
            n <<= 1
        H = self._hadamard(n)
        # Offsets pick disjoint row bands to reduce correlations
        offsets = [0, n // 4, n // 2, (3 * n) // 4]

        def build_mask(off: int) -> np.ndarray:
            M = np.empty((B, Q), dtype=np.int8)
            for b in range(B):
                for q in range(Q):
                    row = (b * Q + q + off) % n
                    col = q % n
                    M[b, q] = H[row, col]
            return M

        s_y = build_mask(offsets[0])
        s_z = build_mask(offsets[1])
        s_p = build_mask(offsets[2])
        s_pp = build_mask(offsets[3])
        return s_y, s_z, s_p, s_pp

    def _ladder_layer(self, parity: str, reverse: bool = False) -> None:
        """Apply one ladder layer of CNOTs on a ring.
        parity: 'even' or 'odd' controls starting index.
        reverse: if True, swap control/target direction.
        """
        start = 0 if parity == "even" else 1
        Q = self.n_qubits
        for i in range(start, start + Q, 2):
            a = i % Q
            b = (i + 1) % Q
            ctrl, tgt = (b, a) if reverse else (a, b)
            qml.CNOT(wires=[ctrl, tgt])

    def _UP(self) -> None:
        """U_P = L_odd L_even L_odd"""
        self._ladder_layer("odd", reverse=False)
        self._ladder_layer("even", reverse=False)
        self._ladder_layer("odd", reverse=False)

    def _VP(self) -> None:
        """V_P = L_even^rev L_odd^rev L_even^rev"""
        self._ladder_layer("even", reverse=True)
        self._ladder_layer("odd", reverse=True)
        self._ladder_layer("even", reverse=True)

    def _scrambler(self, kind: str, x_scalar: float, apply_nc: bool) -> None:
        """Apply scrambler layer C_b. If kind == 'I' and apply_nc, apply RX on even wires.
        x_scalar is used only when apply_nc is True.
        """
        Q = self.n_qubits
        if kind in ("H", "HS"):
            for w in range(Q):
                qml.H(wires=w)
        if kind in ("S", "HS"):
            for w in range(Q):
                qml.S(wires=w)
        if kind == "I" and apply_nc:
            angle = self._gamma_nc * x_scalar
            for w in range(0, Q, 2):
                qml.RX(phi=angle, wires=w)

    def _entangler(self, b: int) -> None:
        """Brickwork CZ entangler E_b on a ring, alternating pattern by block."""
        Q = self.n_qubits
        start = 0 if (b % 2 == 0) else 1
        for i in range(start, start + Q, 2):
            a = i % Q
            bq = (i + 1) % Q
            qml.CZ(wires=[a, bq])

    # ----------------------- main feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PTIS-based quantum feature map circuit.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,), typically F=80.
        """
        # --- dimensions and derived counts ---
        F = int(x.shape[0])
        Q = self.n_qubits
        B = int(np.ceil(F / (2 * Q)))

        # --- validate/choose coprimes for index maps ---
        r = self._choose_coprime(F, self.r_default)
        Delta = self._choose_coprime(F, self.Delta_default)
        delta = self._choose_coprime(F, self.delta_default)
        delta_p = self._choose_coprime(F, self.delta_p_default)
        t = 0  # fixed offset as per spec

        # --- fixed non-trainable scales ---
        alpha_y = self.beta_y * np.pi
        alpha_z = self.beta_z * (np.pi / np.sqrt(2.0))
        # block-cycled parity scales
        base_seq = [self.beta_p * c for c in self._alpha_p_bases]
        m = self._parity_cycle_len

        # --- sign masks (Hadamard/Paley-inspired) ---
        s_y, s_z, s_p, s_pp = self._hadamard_sign_masks(B=B, Q=Q)

        # --- helper index maps ---
        def sigma(b: int, q: int) -> int:
            return (r * q + t + b * Delta) % F

        def tau(b: int, q: int) -> int:
            return (sigma(b, (q + 1) % Q) + (b * delta) % F) % F

        def tau_p(b: int, q: int) -> int:
            return (sigma(b, (q - 1) % Q) + (b * delta_p) % F) % F

        # --- per-block construction ---
        for b in range(B):
            # local uploads: RZ(alpha_z * s_z * x[tau]) then RY(alpha_y * s_y * x[sigma])
            for q in range(Q):
                idx_z = tau(b, q)
                idx_y = sigma(b, q)
                phi_z = float(alpha_z * s_z[b, q] * x[idx_z])
                theta_y = float(alpha_y * s_y[b, q] * x[idx_y])
                qml.RZ(phi=phi_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # first parity conjugation: U_P^† (RZ...) U_P  implemented as U_P; RZ; adjoint(U_P)
            alpha_p_b = self.beta_p * base_seq[b % m] / self.beta_p  # equal to base_seq[b%m]
            angles_p = [float(alpha_p_b * s_p[b, q] * x[tau(b, q)]) for q in range(Q)]
            self._UP()
            for q in range(Q):
                qml.RZ(phi=angles_p[q], wires=q)
            qml.adjoint(self._UP)()

            # second parity conjugation with V_P and offset cycle
            alpha_pp_b = self.beta_p * base_seq[((b + (m // 2)) % m)] / self.beta_p
            angles_pp = [float(alpha_pp_b * s_pp[b, q] * x[tau_p(b, q)]) for q in range(Q)]
            self._VP()
            for q in range(Q):
                qml.RZ(phi=angles_pp[q], wires=q)
            qml.adjoint(self._VP)()

            # scrambler-conjugated brickwork entangler
            schedule_kind = self._scrambler_schedule[b % len(self._scrambler_schedule)]
            apply_nc = self.enable_nonclifford and schedule_kind == "I" and (b % self.nonclifford_period == 0)
            x_scalar = float(x[sigma(b, 0)])  # deterministic scalar source for RX if used
            self._scrambler(kind=schedule_kind, x_scalar=x_scalar, apply_nc=apply_nc)
            self._entangler(b)
            qml.adjoint(self._scrambler)(schedule_kind, x_scalar, apply_nc)
