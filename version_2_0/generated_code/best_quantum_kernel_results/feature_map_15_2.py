import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class EC3AffWinCoverageGuardV2(BaseFeatureMap):
    """EC3-AffWin-CoverageGuard v2.0 feature map.

    Deterministic, strictly-linear EC3 embedding with AB alternation and
    affine feature windows. Independent of number of qubits.

    Args:
        n_qubits (int): number of qubits
        target_angle (float, optional): target median pair angle (rad) used to
            calibrate the global pair strength gamma deterministically.
            Defaults to 0.45.
        kappa_min (float, optional): lower clip for per-feature scale. Defaults to 0.02.
        kappa_max (float, optional): upper clip for per-feature scale. Defaults to 2.0.
        median_center (bool, optional): if True, center features around 0.5 (default
            for normalized PCA inputs when train statistics are not provided).
            Defaults to True.
        deg (int, optional): expander degree for mixers (number of ring offsets).
            Defaults to 2.
        use_xy_mixer (bool, optional): if True, use XY mixers on B-pass; otherwise use CZ.
            Defaults to True.
    """

    # Non-essential fixed constants
    _MAD_CONST: float = 1.4826  # robust MAD scale factor
    _DEFAULT_UNIFORM_MAD: float = _MAD_CONST * 0.25  # MAD for Uniform[0,1] about 0.5
    _GOLDEN: float = 0.6180339887498949
    _ALPHA_A: float = np.pi  # RX scale on pass A
    _BETA_A: float = np.pi / 3.0  # RZ scale on pass A
    _ALPHA_B: float = np.pi / 2.0  # RX scale on pass B
    _BETA_B: float = np.pi / 4.0  # RZ scale on pass B
    _XY_MIX_ANGLE: float = np.pi / 2.0  # XY mixer angle on pass B (sqrt(iSWAP))
    _GAMMA_MIN: float = 0.15
    _GAMMA_MAX: float = 2.5

    def __init__(
        self,
        n_qubits: int,
        target_angle: float = 0.45,
        kappa_min: float = 0.02,
        kappa_max: float = 2.0,
        median_center: bool = True,
        deg: int = 2,
        use_xy_mixer: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.target_angle: float = float(target_angle)
        self.kappa_min: float = float(kappa_min)
        self.kappa_max: float = float(kappa_max)
        self.median_center: bool = bool(median_center)
        self.deg: int = int(max(1, deg))
        self.use_xy_mixer: bool = bool(use_xy_mixer)

    # ---------------------------
    # Internal utilities
    # ---------------------------
    def _unit_mod(self, a_seed: int, F: int) -> int:
        """Find an element a in U(F) starting from an odd seed.
        Ensures gcd(a, F) == 1.
        """
        a = max(1, a_seed)
        if a % 2 == 0:
            a += 1
        # bounded tries: at most F steps (rarely needed)
        tries = 0
        while math.gcd(a, F) != 1 and tries < F:
            a = (a + 2) % F
            if a == 0:
                a = 1
            if a % 2 == 0:
                a += 1
            tries += 1
        return int(a if a % F != 0 else 1)

    def _ab_params(self, F: int, layer: int, is_A: bool) -> Tuple[int, int]:
        """Deterministic (a, b) for the affine feature window at a given layer/pass.
        a in U(F), b in [0, F-1].
        """
        base_seq = [3, 5, 7, 9, 11, 13, 17, 19, 23, 29]
        idx = (2 * layer + (0 if is_A else 1)) % len(base_seq)
        a_seed = base_seq[idx]
        a = self._unit_mod(a_seed=a_seed, F=F)
        frac = (self._GOLDEN * (layer + 1) * (1.0 if is_A else 1.5)) % 1.0
        b = int(np.floor(frac * F)) % F
        return a, b

    def _ell_p(self, layer: int, is_A: bool) -> int:
        """Count of pass occurrences up to and including this layer (1-indexed)."""
        if is_A:
            return layer // 2 + 1
        return (layer + 1) // 2

    def _feature_window(self, F: int, layer: int, q: int, is_A: bool) -> int:
        """f_ell^p(j) = (a * ((ell_p - 1) Q + j) + b) mod F"""
        a, b = self._ab_params(F=F, layer=layer, is_A=is_A)
        t = (self._ell_p(layer=layer, is_A=is_A) - 1) * self.n_qubits + q
        return int((a * t + b) % F)

    def _kappa_vector(self, F: int) -> np.ndarray:
        """Per-feature scaling using robust MAD heuristic with defaults for normalized inputs."""
        s = np.full(F, self._DEFAULT_UNIFORM_MAD, dtype=float)
        kappa = 1.0 / np.maximum(s, 1e-12)
        return np.clip(kappa, a_min=self.kappa_min, a_max=self.kappa_max)

    def _center(self, x: np.ndarray) -> np.ndarray:
        if not self.median_center:
            return x.astype(float)
        # Default median for normalized PCA features (in absence of train stats)
        return (x.astype(float) - 0.5)

    def _perfect_matching(self, offset: int) -> List[Tuple[int, int]]:
        """Perfect matching pairs with a rotating offset to diversify partners."""
        Q = self.n_qubits
        if Q < 2:
            return []
        pairs: List[Tuple[int, int]] = []
        for k in range(0, Q - (Q % 2), 2):
            u = (offset + k) % Q
            v = (offset + k + 1) % Q
            pairs.append((u, v))
        # If Q is odd (unlikely in our setting), connect last to first
        if Q % 2 == 1:
            pairs.append(((offset + Q - 1) % Q, (offset + 0) % Q))
        return pairs

    def _expander_edges(self) -> List[Tuple[int, int]]:
        """Build mixer expander edges up to degree 'deg' using ring offsets."""
        Q = self.n_qubits
        if Q < 2:
            return []
        seen = set()
        edges: List[Tuple[int, int]] = []
        for s in range(1, min(self.deg, Q - 1) + 1):
            for u in range(Q):
                v = (u + s) % Q
                e = (min(u, v), max(u, v))
                if e in seen or u == v:
                    continue
                seen.add(e)
                edges.append((u, v))
        return edges

    def _calibrate_gamma(self, x_c: np.ndarray, kappa: np.ndarray, F: int) -> float:
        """Calibrate gamma so that median |kappa_u x_u ± kappa_v x_v| maps to target_angle."""
        Q = self.n_qubits
        pairs = self._perfect_matching(offset=0)
        vals = []
        for idx, (u, v) in enumerate(pairs):
            fu = self._feature_window(F=F, layer=0, q=u, is_A=True)
            fv = self._feature_window(F=F, layer=0, q=v, is_A=True)
            su = float(kappa[fu]) * float(x_c[fu])
            sv = float(kappa[fv]) * float(x_c[fv])
            vals.append(abs(su + sv))
            vals.append(abs(su - sv))
        m = np.median(vals) if len(vals) > 0 else 0.0
        if m < 1e-9:
            return float(np.clip(self.target_angle / 0.1, self._GAMMA_MIN, self._GAMMA_MAX))
        return float(np.clip(self.target_angle / m, self._GAMMA_MIN, self._GAMMA_MAX))

    def _single_qubit_upload(self, x_c: np.ndarray, kappa: np.ndarray, F: int, layer: int, is_A: bool) -> None:
        """Apply per-qubit linear data upload E_ell(x) with RX and RZ."""
        if is_A:
            alpha = self._ALPHA_A
            beta = self._BETA_A
        else:
            alpha = self._ALPHA_B
            beta = self._BETA_B
        for q in range(self.n_qubits):
            f = self._feature_window(F=F, layer=layer, q=q, is_A=is_A)
            val = float(kappa[f]) * float(x_c[f])
            if alpha != 0.0:
                qml.RX(phi=alpha * val, wires=q)
            if beta != 0.0:
                qml.RZ(phi=beta * val, wires=q)

    def _ec3_layer(self, x_c: np.ndarray, kappa: np.ndarray, F: int, layer: int, gamma: float) -> None:
        """Apply one EC3 pairwise layer with tri-colour schedule and H-sandwich for ZX/XZ."""
        pairs = self._perfect_matching(offset=layer % self.n_qubits if self.n_qubits > 0 else 0)
        for idx, (u, v) in enumerate(pairs):
            # Windowed feature indices
            is_A = (layer % 2 == 0)
            fu = self._feature_window(F=F, layer=layer, q=u, is_A=is_A)
            fv = self._feature_window(F=F, layer=layer, q=v, is_A=is_A)
            su = float(kappa[fu]) * float(x_c[fu])
            sv = float(kappa[fv]) * float(x_c[fv])
            sign = 1.0 if (idx % 2 == 0) else -1.0
            phi = float(gamma) * (su + sign * sv)
            color = (idx + layer) % 3
            if color == 0:
                qml.IsingZZ(phi=phi, wires=[u, v])
            elif color == 1:
                qml.Hadamard(wires=v)
                qml.IsingZZ(phi=phi, wires=[u, v])
                qml.Hadamard(wires=v)
            else:
                qml.Hadamard(wires=u)
                qml.IsingZZ(phi=phi, wires=[u, v])
                qml.Hadamard(wires=u)

    def _mixer_layer(self, layer: int) -> None:
        """Data-independent mixer: CZ for A-pass; XY for B-pass (if enabled)."""
        is_A = (layer % 2 == 0)
        edges = self._expander_edges()
        if is_A or not self.use_xy_mixer:
            for (u, v) in edges:
                qml.CZ(wires=[u, v])
        else:
            # Optional layer pre-H for diversity
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)
            for (u, v) in edges:
                qml.IsingXY(phi=self._XY_MIX_ANGLE, wires=[u, v])

    # ---------------------------
    # Public API
    # ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return None
        F = int(x.shape[0])
        # Prepare centered features and per-feature scales
        x_c = self._center(x=x)
        kappa = self._kappa_vector(F=F)
        # Layers
        L = 2 * int(np.ceil(F / float(Q)))
        # Pre symmetry-breaker: deterministic Z plates
        for q in range(Q):
            angle = 2.0 * np.pi * (((q + 1) * self._GOLDEN) % 1.0)
            qml.RZ(phi=float(angle), wires=q)
        # Calibrate gamma deterministically from current sample
        gamma = self._calibrate_gamma(x_c=x_c, kappa=kappa, F=F)
        # Interleaved layers
        for l in range(L):
            is_A = (l % 2 == 0)
            # Per-layer single-qubit upload
            self._single_qubit_upload(x_c=x_c, kappa=kappa, F=F, layer=l, is_A=is_A)
            # EC3 entangling block
            self._ec3_layer(x_c=x_c, kappa=kappa, F=F, layer=l, gamma=gamma)
            # Mixer block
            self._mixer_layer(layer=l)
        # Post symmetry-breaker
        for q in range(Q):
            angle = 2.0 * np.pi * ((((q + 1) * self._GOLDEN) + 0.27) % 1.0)
            qml.RZ(phi=float(angle), wires=q)
        return None
