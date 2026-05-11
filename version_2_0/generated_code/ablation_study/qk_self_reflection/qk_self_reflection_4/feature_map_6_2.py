import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Optional


class CWHIPZYZCrossQREdgeZZFeatureMap(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑CrossQR + EdgeZZ (final refinement) feature map.

    Linear, non-trainable map with per-position orthonormalization (stable QR), axis-specific
    chirps, Z–Y–Z local blocks, XY ring entanglers with azimuth beta, and small edge ZZ phases.
    Qubit-count agnostic and deterministic.
    """

    def __init__(
        self,
        n_qubits: int,
        orthonorm_mode: str = "independent",  # options: "independent" (default). Others fallback to independent.
        seed: int = 2025,
        scale_overrides: Optional[Dict[str, float]] = None,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            orthonorm_mode (str, optional): orthonormalization packaging mode. Default "independent".
            seed (int, optional): deterministic seed (used for any tie-breaking; bases are analytic). Default 2025.
            scale_overrides (Optional[Dict[str, float]], optional): optional per-channel multipliers for
                dataset scale normalization (keys in {"z1","y","z2","beta","edge"}). Values are
                clipped to [0.6, 1.4]. Default None -> all 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.n_features: int = 80
        self._seed: int = int(seed)
        self.orthonorm_mode: str = str(orthonorm_mode).lower()

        # Base constant scales (linear, non-trainable)
        self.c_base: Dict[str, float] = {
            "z1": 0.10,
            "y": 0.071,
            "z2": 0.04,
            "beta": 0.06,
            "edge": 0.06,
        }
        # Optional dataset scaling overrides
        self._scale: Dict[str, float] = {k: 1.0 for k in self.c_base.keys()}
        if scale_overrides is not None:
            for k, v in scale_overrides.items():
                if k in self._scale:
                    self._scale[k] = float(np.clip(v, 0.6, 1.4))
        self.c_eff: Dict[str, float] = {k: self.c_base[k] * self._scale[k] for k in self.c_base}

        # Entangler base angle
        self.theta0: float = float(np.pi / 4.0)

        # Deterministic row-offset strides (coprime with 80) per channel
        self._row_stride: Dict[str, int] = {
            "z1": 3,
            "y": 7,
            "z2": 11,
            "beta": 13,
            "edge": 17,
        }
        # Chirp circular shift stride per channel (coprime with 80)
        self._chirp_stride: Dict[str, int] = {
            "z1": 9,
            "y": 21,
            "z2": 27,
            "beta": 33,
            "edge": 39,
        }

        # Precompute analytic orthonormal bases (rows orthonormal) for channels
        self._Bz = self._dct_ii(self.n_features)
        self._By = self._dst_ii(self.n_features)
        self._Bbeta = self._dct_iv(self.n_features)
        self._Be = self._Bz.T  # DCT-III as transpose of orthonormal DCT-II

        # Layers to cover all 80 features
        self._L: int = int(np.ceil(self.n_features / max(1, self.n_qubits)))

        # Precompute chirps for all layers and channels
        self._chirps: Dict[str, np.ndarray] = {}
        for ch in ("z1", "y", "z2", "beta", "edge"):
            self._chirps[ch] = np.stack(
                [self._balanced_chirp(layer=ell, stride=self._chirp_stride[ch]) for ell in range(self._L)],
                axis=0,
            )  # shape (L, 80)

        # Precompute Cross-QR orthonormal columns U per (layer, qubit): shape (L, Q, 5, 80)
        self._U = np.zeros((self._L, self.n_qubits, 5, self.n_features), dtype=np.float64)
        self._precompute_cross_qr()

    # -------------------- analytic bases --------------------
    def _dct_ii(self, N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        C = np.cos(np.pi / N * (n + 0.5) * k)
        C[0, :] *= np.sqrt(1.0 / N)
        C[1:, :] *= np.sqrt(2.0 / N)
        return C

    def _dct_iv(self, N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        C = np.cos(np.pi / N * (n + 0.5) * (k + 0.5))
        C *= np.sqrt(2.0 / N)
        return C

    def _dst_ii(self, N: int) -> np.ndarray:
        n = np.arange(N, dtype=np.float64)
        k = np.arange(N, dtype=np.float64)[:, None]
        S = np.sin(np.pi / N * (n + 1.0) * (k + 0.5))
        S *= np.sqrt(2.0 / N)
        return S

    # -------------------- chirp and packaging --------------------
    def _balanced_chirp(self, layer: int, stride: int) -> np.ndarray:
        base = np.ones(self.n_features, dtype=np.float64)
        base[self.n_features // 2 :] = -1.0
        shift = (layer * stride) % self.n_features
        return np.roll(base, shift)

    def _sign_fix(self, u: np.ndarray) -> np.ndarray:
        # Ensure first nonzero entry is non-negative for determinism
        idx = np.flatnonzero(np.abs(u) > 1e-12)
        if idx.size > 0 and u[idx[0]] < 0:
            return -u
        return u

    def _cross_qr_for(self, ell: int, pos: int) -> np.ndarray:
        # Build raw vectors v1..v5 per channel with chirps and row selections
        r = {
            "z1": (pos + self._row_stride["z1"]) % self.n_features,
            "y": (pos + self._row_stride["y"]) % self.n_features,
            "z2": (pos + self._row_stride["z2"]) % self.n_features,
            "beta": (pos + self._row_stride["beta"]) % self.n_features,
            "edge": (pos + self._row_stride["edge"]) % self.n_features,
        }
        v1 = self._chirps["z1"][ell, r["z1"]] * self._Bz[r["z1"], :]
        v2 = self._chirps["y"][ell, r["y"]] * self._By[r["y"], :]
        v3 = self._chirps["z2"][ell, r["z2"]] * self._Bz[r["z2"], :]
        v4 = self._chirps["beta"][ell, r["beta"]] * self._Bbeta[r["beta"], :]
        v5 = self._chirps["edge"][ell, r["edge"]] * self._Be[r["edge"], :]
        P = np.stack([v1, v2, v3, v4, v5], axis=1)  # (80,5)

        # Stable thin QR (suppress benign numerical warnings from LAPACK)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            Q, R = np.linalg.qr(P, mode="reduced")  # Q: (80,5), R: (5,5)
        U = Q.copy()

        # Degeneracy guard with deterministic fallback
        diag = np.abs(np.diag(R))
        m = float(np.max(diag)) if diag.size > 0 else 0.0
        eps_rel = 1e-3
        Vcols = [v1, v2, v3, v4, v5]
        for j in range(5):
            if m == 0.0 or diag[j] < eps_rel * m:
                vj = Vcols[j]
                nv = float(np.linalg.norm(vj))
                if nv > 0.0:
                    U[:, j] = vj / nv
        # Deterministic sign for each column
        for j in range(5):
            U[:, j] = self._sign_fix(U[:, j])
        return U.T  # (5,80)

    def _precompute_cross_qr(self) -> None:
        rng = np.random.default_rng(self._seed)
        for ell in range(self._L):
            for q in range(self.n_qubits):
                pos = ((ell * self.n_qubits) + q) % self.n_features
                if self.orthonorm_mode == "independent":
                    U = self._cross_qr_for(ell=ell, pos=pos)
                else:
                    # Fallback to independent for unsupported modes to keep determinism
                    U = self._cross_qr_for(ell=ell, pos=pos)
                self._U[ell, q, :, :] = U

    # -------------------- runtime circuit --------------------
    def _center_input(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        # Expect shape (80,)
        if x.size != self.n_features:
            raise ValueError(f"Expected input of length {self.n_features}, got {x.size}.")
        return x - 0.5

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data compressed to 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        L = self._L
        xt = self._center_input(x)
        two_pi = 2.0 * np.pi

        for ell in range(L):
            # Precompute per-qubit linear projections (u_i^T x)
            # proj shape (Q, 5)
            proj = np.einsum("qfe,e->qf", self._U[ell], xt)

            # Local single-qubit ZYZ blocks
            for q in range(Q):
                th_z1 = two_pi * self.c_eff["z1"] * proj[q, 0]
                th_y = two_pi * self.c_eff["y"] * proj[q, 1]
                th_z2 = two_pi * self.c_eff["z2"] * proj[q, 2]
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=float(th_z1), wires=q)
                qml.RY(phi=float(th_y), wires=q)
                qml.RZ(phi=float(th_z2), wires=q)

            # XY ring entanglers with data-dependent azimuth beta
            if Q > 1:
                betas = two_pi * self.c_eff["beta"] * proj[:, 3]
                edges = [(q, (q + 1) % Q) for q in range(Q)]
                for q, nbr in edges:
                    beta = float(betas[q])
                    theta = self.theta0
                    qml.IsingXX(phi=theta * np.cos(beta), wires=[q, nbr])
                    qml.IsingYY(phi=theta * np.sin(beta), wires=[q, nbr])

                # Edge ZZ phases (small)
                phis = two_pi * self.c_eff["edge"] * proj[:, 4]
                for q, nbr in edges:
                    qml.IsingZZ(phi=float(phis[q]), wires=[q, nbr])
