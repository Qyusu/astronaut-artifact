import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, pi
from typing import Optional, Sequence


class CanonHISLCGGammaV11r2(BaseFeatureMap):
    """Canon-HIS-LCG-γ v11r2 feature map.

    This implementation follows the canonical HIS structure with deterministic, bijective
    per-block permutations (PCG64 Fisher–Yates) and an automatic depth-aware fallback via
    sequential single-qubit packing. Extra qubits remain idle when Q > F.

    Args:
        n_qubits (int): number of qubits
        depth_coeff (float, optional): controls nominal block count B≈ceil(depth_coeff*F/(3Q)). Default 2.0
        d2_max (int, optional): max allowed two-qubit depth; used for fallback packing. Default 12
        gamma (float | None, optional): global encoding strength; if None, set to 2.0. Default None
        kappa (float, optional): amplitude-axis scaling factor; recommended {pi/4, pi/2}. Default pi/2
        base_perm_seed (int, optional): base seed for per-block permutations. Default 20250904
        scales (np.ndarray | None, optional): optional per-feature scaling a_j (length = F_kept). Default None
        kept_indices (Sequence[int] | None, optional): indices of kept features after any preprocessing drop. Default None
    """

    def __init__(
        self,
        n_qubits: int,
        depth_coeff: float = 2.0,
        d2_max: int = 12,
        gamma: Optional[float] = None,
        kappa: float = pi / 2,
        base_perm_seed: int = 20250904,
        scales: Optional[np.ndarray] = None,
        kept_indices: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth_coeff: float = float(depth_coeff)
        self.d2_max: int = int(d2_max)
        self.gamma: float = 2.0 if gamma is None else float(gamma)
        self.kappa: float = float(kappa)
        self.base_perm_seed: int = int(base_perm_seed)

        # Optional preprocessing artifacts (training-only in full pipeline)
        self.scales: Optional[np.ndarray] = None if scales is None else np.asarray(scales, dtype=float)
        self.kept_indices: Optional[np.ndarray] = None if kept_indices is None else np.asarray(kept_indices, dtype=int)

        # metadata (non-functional, for diagnostics if needed by caller)
        self.idle_qubits: bool = False
        self.pack_factor: int = 1

    # ----------------------------- helpers -----------------------------
    def _active_wires(self, F: int) -> np.ndarray:
        n_active = min(self.n_qubits, F)
        if self.n_qubits > F:
            self.idle_qubits = True
        else:
            self.idle_qubits = False
        return np.arange(n_active, dtype=int)

    def _ring_cz(self, wires: np.ndarray) -> None:
        m = len(wires)
        if m < 2:
            return
        for i in range(m):
            w1 = int(wires[i])
            w2 = int(wires[(i + 1) % m])
            qml.CZ(wires=[w1, w2])

    def _apply_diffuser(self, wires: np.ndarray) -> None:
        # H^{\otimes Q} – CZ ring – H^{\otimes Q}
        for w in wires:
            qml.Hadamard(wires=int(w))
        self._ring_cz(wires=wires)
        for w in wires:
            qml.Hadamard(wires=int(w))

    def _apply_U_M(self, wires: np.ndarray) -> None:
        # Choose U_M self-inverse: H – CZ ring – H (same as diffuser)
        self._apply_diffuser(wires=wires)

    def _perm_for_block(self, F: int, b: int, stream_id: int) -> np.ndarray:
        # PCG64 Fisher–Yates via Generator.permutation, with deterministic per-stream seeds
        base = np.uint64(self.base_perm_seed)
        salt = np.uint64(0xA5A5A5A5A5A5A5A5 if stream_id == 0 else 0x5A5A5A5A5A5A5A5A)
        seed = int((base ^ salt ^ np.uint64(2 * b + stream_id)) & np.uint64(0xFFFFFFFFFFFFFFFF))
        rng = np.random.Generator(np.random.PCG64(seed))
        return rng.permutation(F)

    # --------------------------- main circuit --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare feature vector (apply deterministic kept_indices and scaling if provided)
        x = np.asarray(x, dtype=float)
        x_vec = x if self.kept_indices is None else x[self.kept_indices]
        if self.scales is not None:
            # elementwise rescaling; assume scales length matches x_vec
            x_vec = x_vec / self.scales
        F = int(x_vec.shape[0])
        if F == 0:
            return

        wires = self._active_wires(F)
        Qa = len(wires)
        if Qa == 0:
            return

        # Determine block count and automatic depth-aware packing
        B_nom = int(ceil(self.depth_coeff * F / (3 * Qa)))
        D2_pred = 3 * B_nom
        pack_k = int(ceil(D2_pred / self.d2_max)) if D2_pred > self.d2_max else 1
        self.pack_factor = pack_k
        B = int(ceil(B_nom / pack_k))

        # Main blocks
        for b in range(B):
            # Per-block bijective permutations (two independent streams)
            P1 = self._perm_for_block(F=F, b=b, stream_id=0)
            P2 = self._perm_for_block(F=F, b=b, stream_id=1)

            # Sequential single-qubit packing to respect depth budget
            # s_b can be extended; here use s_b=1.0 deterministically
            s_b = 1.0
            o_b = (11 * b) % F  # deterministic block offset

            for r in range(pack_k):
                # Upload A_{b,q,r} and first RZ layer (tau)
                for qi, w in enumerate(wires):
                    # deterministic, coverage-focused indexing
                    j_sigma = (o_b + 7 * (qi + r * Qa)) % F
                    j_tau = int(P1[j_sigma])

                    theta_amp = self.kappa * self.gamma * s_b * float(x_vec[j_sigma])
                    # Checkerboard RX/RY by (q + b + r) parity
                    if ((qi + b + r) % 2) == 0:
                        qml.RX(phi=theta_amp, wires=int(w))
                    else:
                        qml.RY(phi=theta_amp, wires=int(w))

                    phi1 = self.gamma * s_b * float(x_vec[j_tau])
                    qml.RZ(phi=phi1, wires=int(w))

            # Diffuser H – CZ – H
            self._apply_diffuser(wires=wires)

            # Compute–uncompute parity injection with second RZ index family
            # U_M is self-inverse here
            self._apply_U_M(wires=wires)
            for r in range(pack_k):
                for qi, w in enumerate(wires):
                    j_sigma = (o_b + 7 * (qi + r * Qa)) % F
                    j_tau2 = int(P2[j_sigma])
                    phi2 = self.gamma * s_b * float(x_vec[j_tau2])
                    qml.RZ(phi=phi2, wires=int(w))
            self._apply_U_M(wires=wires)

        # Extra qubits (if any) are intentionally left idle to preserve kernel semantics.
