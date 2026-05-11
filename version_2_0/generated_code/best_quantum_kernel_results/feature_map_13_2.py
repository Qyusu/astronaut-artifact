import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class EdgeSweepPrePostABFeatureMap(BaseFeatureMap):
    """EdgeSweep‑PrePost‑AB (Tileable Variant) feature map.

    - Deterministic tiling of features to Q=n_qubits wires, two-pass A/B re-uploads.
    - FFT-like expander stride for entangling matchings (powers-of-two steps).
    - EC3 tri-colour RZZ (ZZ, ZX, XZ) via basis changes.
    - Pre/Post alternation of data RZZ block relative to a CZ mixer plate.
    - XY mixing enabled on B layers.

    Args:
        n_qubits (int): number of qubits (Q)
        layers (int | None): circuit depth. If None, set to 2*ceil(80/Q).
        gamma0 (float): base entangler strength; effective gamma = gamma0/sqrt(3).
        theta_max (float): clipping ceiling for pairwise RZZ angles.
        xy_phi (float): strength of XY mixing on B layers.
        center_data (bool): center inputs by subtracting 0.5.
        padding (str): tiling padding policy ("wrap", "pad_fixed", or "adaptive").
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int | None = None,
        gamma0: float = 0.85,
        theta_max: float = float(np.pi / 4),
        xy_phi: float = float(np.pi / 6),
        center_data: bool = True,
        padding: str = "wrap",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        if layers is None:
            # default for MNIST-80 PCA
            self.layers: int = int(2 * np.ceil(80 / max(1, n_qubits)))
        else:
            self.layers: int = int(layers)
        self.gamma: float = float(gamma0 / np.sqrt(3.0))
        self.theta_max: float = float(theta_max)
        self.xy_phi: float = float(xy_phi)
        self.center_data: bool = bool(center_data)
        self.padding: str = str(padding)

        # Fixed single-qubit encoder strengths (not exposed)
        self.alpha_A: float = float(np.pi / 2)
        self.beta_A: float = float(np.pi)
        self.alpha_B: float = float(np.pi / np.sqrt(2))
        self.beta_B: float = float(np.pi / np.sqrt(3))

        # Deterministic defaults for scaling
        self._mad_default: float = 0.25
        self._median_default: float = 0.5
        self._kappa_min: float = 0.2
        self._kappa_max: float = 2.0
        self._eps: float = 1e-9

    # ----------------------- helpers -----------------------
    def _tile_indices(self, n_features: int, Q: int, padding: str) -> List[List[int]]:
        """Deterministic tiling of feature indices into N_chunks tiles of size Q."""
        if n_features <= 0:
            return [[]]
        n_chunks = int(np.ceil(n_features / Q))
        if padding == "wrap":
            ext = [(i % n_features) for i in range(n_chunks * Q)]
        elif padding == "pad_fixed":
            ext = list(range(n_features)) + [n_features - 1] * (n_chunks * Q - n_features)
        else:  # adaptive (deterministic)
            base = n_features // n_chunks
            rem = n_features % n_chunks
            sizes = [base + 1 if k < rem else base for k in range(n_chunks)]
            ext = []
            start = 0
            for sz in sizes:
                chunk = list(range(start, start + sz))
                start += sz
                if sz < Q:
                    # locally wrap to fill Q
                    chunk = [chunk[i % sz] for i in range(Q)] if sz > 0 else [0] * Q
                ext.extend(chunk)
            if len(ext) < n_chunks * Q:
                ext += [ext[-1]] * (n_chunks * Q - len(ext))
        return [ext[k * Q : (k + 1) * Q] for k in range(n_chunks)]

    def _pow2_steps(self, Q: int) -> List[int]:
        """Powers-of-two steps for FFT-like matchings (bounded)."""
        steps: List[int] = []
        s = 1
        while s < max(2, Q):
            steps.append(s)
            s *= 2
            if len(steps) >= 8:  # conservative cap for stability
                break
        return steps or [1]

    def _matching_for_step(self, Q: int, step: int) -> List[Tuple[int, int]]:
        """Perfect matching induced by stride `step` on Q wires (pair i with i+step)."""
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        for i in range(Q):
            j = (i + step) % Q
            if i < j:
                pairs.append((i, j))
        return pairs

    def _ring_matching(self, Q: int, offset: int) -> List[Tuple[int, int]]:
        """Ring nearest-neighbour perfect matching with parity offset (0 or 1)."""
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        start = offset % 2
        for i in range(start, Q - 1, 2):
            pairs.append((i, i + 1))
        if start == 1:
            # wrap-around pair to keep degree 1
            pairs.append((Q - 1, 0))
        return pairs

    def _per_upload_kappa(self, active_idx: List[int], n_features: int) -> np.ndarray:
        """Deterministic per-upload kappa: base scaling clipped, then L2-normalized."""
        base = (1.0 / (self._mad_default + self._eps))
        base = float(np.clip(base, self._kappa_min, self._kappa_max))
        kappa = np.full((len(active_idx),), base, dtype=float)
        norm = float(np.linalg.norm(kappa))
        if norm < self._eps:
            return kappa
        return kappa / norm

    # ----------------------- main circuit -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the EdgeSweep‑PrePost‑AB feature map.

        Args:
            x (np.ndarray): input data, shape (80,) by default; values in [0,1].
        """
        Q = int(self.n_qubits)
        if Q <= 0:
            return
        n_features = int(x.shape[0])

        # preprocess sample
        xx = x.astype(float)
        if self.center_data:
            xx = xx - self._median_default

        # tiling and stride schedule
        tiles = self._tile_indices(n_features=n_features, Q=Q, padding=self.padding)
        steps = self._pow2_steps(Q)

        # total logical layers
        L = int(self.layers)
        n_chunks = len(tiles)

        for layer in range(L):
            is_A = (layer % 2 == 0)
            chunk_id = layer // 2 % max(1, n_chunks)
            active_idx = tiles[chunk_id]

            # per-upload kappa (L2 normalized over active set)
            kappa_up = self._per_upload_kappa(active_idx=active_idx, n_features=n_features)

            # single-qubit encoders E_ell(x)
            for j in range(Q):
                f = active_idx[j]
                scale = kappa_up[j]
                if is_A:
                    phi_rx = self.alpha_A * scale * xx[f]
                    phi_rz = self.beta_A * scale * xx[f]
                    qml.RX(phi=phi_rx, wires=j)
                    qml.RZ(phi=phi_rz, wires=j)
                else:
                    phi_ry = self.alpha_B * scale * xx[f]
                    phi_rz = self.beta_B * scale * xx[f]
                    qml.RY(phi=phi_ry, wires=j)
                    qml.RZ(phi=phi_rz, wires=j)

            # global Hadamards (C_ell)
            for j in range(Q):
                qml.Hadamard(wires=j)

            # mixers and data entanglers
            # FFT-like matching for data RZZ
            step = steps[layer % len(steps)]
            data_pairs = self._matching_for_step(Q=Q, step=step)
            # CZ mixer plate on ring with parity offset (Pre/Post alternation controller)
            cz_pairs = self._ring_matching(Q=Q, offset=layer % 2)

            def apply_rzz_block() -> None:
                tri = layer % 3  # EC3 tri-colour schedule
                for (u, v) in data_pairs:
                    fu, fv = active_idx[u], active_idx[v]
                    ku, kv = kappa_up[u], kappa_up[v]
                    xu, xv = xx[fu], xx[fv]
                    kpair = 0.5 * (ku + kv)
                    if tri == 0:
                        s_val = xu + xv
                        angle = float(np.clip(self.gamma * kpair * s_val, -self.theta_max, self.theta_max))
                        qml.IsingZZ(phi=angle, wires=[u, v])
                    elif tri == 1:
                        # ZX via H on v
                        qml.Hadamard(wires=v)
                        s_val = xu - xv
                        angle = float(np.clip(self.gamma * kpair * s_val, -self.theta_max, self.theta_max))
                        qml.IsingZZ(phi=angle, wires=[u, v])
                        qml.Hadamard(wires=v)
                    else:
                        # XZ via H on u
                        qml.Hadamard(wires=u)
                        s_val = -xu + xv
                        angle = float(np.clip(self.gamma * kpair * s_val, -self.theta_max, self.theta_max))
                        qml.IsingZZ(phi=angle, wires=[u, v])
                        qml.Hadamard(wires=u)

            def apply_cz_mixer() -> None:
                for (u, v) in cz_pairs:
                    qml.CZ(wires=[u, v])

            def apply_xy_mixer() -> None:
                if not is_A:
                    for (u, v) in cz_pairs:
                        qml.IsingXY(phi=self.xy_phi, wires=[u, v])

            # Pre/Post alternation relative to CZ plate
            if is_A:
                apply_rzz_block()
                apply_cz_mixer()
            else:
                apply_cz_mixer()
                apply_rzz_block()

            # XY mixing on B layers
            apply_xy_mixer()
