import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class ALTYYXXAnchorG2Cv3FeatureMap(BaseFeatureMap):
    """ALT-YY|XX-ANCHOR-G2C v3 feature map.

    Deterministic, seeded compression with SRHT (default) or orthonormal-Gaussian rows,
    optional block-averaging, and anchor vs entangler decomposition with alternating
    YY/XX entanglers and global-to-cluster connectivity.

    Args:
        n_qubits (int): Number of qubits (channels).
        depth (int, optional): Number of re-uploading/entangling layers. Defaults to 3.
        seed (int, optional): Master seed for deterministic transforms. Defaults to 1337.
        compress_method (str, optional): 'srht' (default) or 'orthonormal'. Defaults to 'srht'.
        use_block_avg (bool, optional): Apply block-averaging before projection. Defaults to True.
        anchor_strength (float, optional): Small anchor amplitude scaling. Defaults to 0.02.
        encode_scale (float, optional): Main encoding scale multiplier (angles ~ pi*scale*feat). Defaults to 1.0.
        ent_strength (float, optional): Entangler strength multiplier. Defaults to 0.85.
        prune_ratio (float, optional): Fraction of entangler pairs to prune based on |feat_i*feat_j|. Defaults to 0.0.
        energy_preserving (bool, optional): SRHT energy preservation scaling. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        seed: int = 1337,
        compress_method: str = "srht",
        use_block_avg: bool = True,
        anchor_strength: float = 0.02,
        encode_scale: float = 1.0,
        ent_strength: float = 0.85,
        prune_ratio: float = 0.0,
        energy_preserving: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        self.seed: int = int(seed)
        self.compress_method: str = str(compress_method).lower()
        if self.compress_method not in {"srht", "orthonormal"}:
            self.compress_method = "srht"
        self.use_block_avg: bool = bool(use_block_avg)
        self.anchor_strength: float = float(anchor_strength)
        self.encode_scale: float = float(encode_scale)
        self.ent_strength: float = float(ent_strength)
        self.prune_ratio: float = float(np.clip(prune_ratio, 0.0, 0.95))
        self.energy_preserving: bool = bool(energy_preserving)

        # constants
        self._M_input: int = 80  # PCA-compressed dimension
        self._Npad: int = 128    # SRHT pad size (next power of two)

    # ------------------------
    # Compression utilities
    # ------------------------
    def _block_average(self, x: np.ndarray) -> np.ndarray:
        """Deterministic block-averaging per guidelines.
        Returns a vector of length B_stage.
        """
        M = self._M_input
        n = self.n_qubits
        if not self.use_block_avg:
            return x.copy()

        # Piecewise prescription
        if n >= 60:
            B_stage = M
        elif 32 <= n < 60:
            B_stage = min(M, 2 * n)
        else:
            B_stage = 64 if M > 64 else min(32, M)

        # Safety fallback to general rule
        B_stage = int(np.clip(B_stage, 16, M))

        b = int(np.ceil(M / B_stage))
        out = []
        for i in range(B_stage):
            s = i * b
            e = min((i + 1) * b, M)
            if s >= M:
                out.append(0.0)
            else:
                out.append(float(np.mean(x[s:e])))
        return np.array(out, dtype=float)

    def _fht_inplace(self, a: np.ndarray) -> None:
        """In-place Fast Hadamard Transform (Walsh-Hadamard), length must be power of two."""
        n = a.shape[0]
        h = 1
        while h < n:
            for i in range(0, n, h * 2):
                for j in range(i, i + h):
                    x = a[j]
                    y = a[j + h]
                    a[j] = x + y
                    a[j + h] = x - y
            h *= 2

    def _srht_project(self, x: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        # optional block-averaging
        xb = self._block_average(x)
        # zero-pad to Npad
        xpad = np.zeros(self._Npad, dtype=float)
        L = xb.shape[0]
        xpad[:L] = xb
        # sign diagonal D
        signs = rng.choice([-1.0, 1.0], size=self._Npad)
        v = xpad * signs
        # Hadamard transform
        v = v.copy()
        self._fht_inplace(v)
        v = v / np.sqrt(self._Npad)
        # deterministic subsampling to B_stage indices
        B_stage = min(max(2 * self.n_qubits, 16), self._M_input)
        B_stage = int(np.clip(B_stage, 16, self._M_input))
        idx = rng.choice(self._Npad, size=B_stage, replace=False)
        idx.sort()
        y = v[idx]
        if self.energy_preserving and B_stage > 0:
            y = y * np.sqrt(self._Npad / B_stage)
        # if further reduction to n_qubits is required, use seeded orthonormal map
        if self.n_qubits < B_stage:
            G = rng.normal(size=(B_stage, self.n_qubits))
            # QR to get orthonormal columns (B_stage x n)
            Q, _ = np.linalg.qr(G, mode="reduced")
            # project: (n x B_stage) @ (B_stage,)
            y = (Q.T @ y)
        elif self.n_qubits > B_stage:
            # zero-pad up to n_qubits (deterministic, no extra randomness)
            y = np.pad(y, (0, self.n_qubits - B_stage))
        return y.astype(float)

    def _orthonormal_gaussian_project(self, x: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        M = x.shape[0]
        # exact orthonormal rows via QR of G^T
        G = rng.normal(size=(self.n_qubits, M))
        # QR on G^T to obtain orthonormal rows
        Q, _ = np.linalg.qr(G.T, mode="reduced")  # Q: (M x n)
        C = Q.T  # (n x M)
        y = C @ x
        return y.astype(float)

    def _compress(self, x: np.ndarray) -> np.ndarray:
        if self.compress_method == "srht":
            return self._srht_project(x)
        else:
            # Option B: orthonormal Gaussian rows; ignore block-avg for this path
            return self._orthonormal_gaussian_project(x)

    # ------------------------
    # Circuit utilities
    # ------------------------
    def _prepare_channels(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (main_channels, anchor_channels), both length n_qubits.
        Main channels are scaled for primary encoding; anchors are mean-centered and small-amplitude.
        """
        proj = self._compress(x)
        # mean-center for anchor and main; avoid zero division
        proj_center = proj - float(np.mean(proj))
        # normalize for stability, clip to [-1,1] range
        max_abs = float(np.max(np.abs(proj_center)))
        if max_abs > 1e-12:
            main = np.clip(proj_center / max_abs, -1.0, 1.0)
        else:
            main = proj_center
        # anchor: small, zero-mean, also limited to [-1,1]
        anchor = main.copy()
        return main.astype(float), anchor.astype(float)

    def _entangler_pairs(self, n: int, stride: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if n < 2:
            return pairs
        used = set()
        for i in range(n):
            j = (i + stride) % n
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in used:
                pairs.append((a, b))
                used.add((a, b))
        return pairs

    def _prune_pairs(self, pairs: List[Tuple[int, int]], feat: np.ndarray) -> List[Tuple[int, int]]:
        if not pairs or self.prune_ratio <= 0.0:
            return pairs
        scores = np.array([abs(float(feat[i] * feat[j])) for (i, j) in pairs], dtype=float)
        k = int(np.ceil((1.0 - self.prune_ratio) * len(pairs)))
        if k <= 0:
            return []
        idx = np.argsort(-scores)[:k]
        return [pairs[t] for t in idx]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a single sample with shape (80,).
        """
        # robust input handling
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._M_input:
            # if unexpected shape, truncate or pad deterministically with zeros
            if x.shape[0] > self._M_input:
                x = x[: self._M_input]
            else:
                x = np.pad(x, (0, self._M_input - x.shape[0]))

        main, anchor = self._prepare_channels(x)
        n = self.n_qubits

        # Precompute angles for efficiency
        # main encodings
        angle_main = self.encode_scale * np.pi * main
        angle_aux = self.encode_scale * np.pi * np.roll(main, 1)
        # anchor (small leakage)
        angle_anchor = 2.0 * np.pi * self.anchor_strength * anchor

        # Initialize with a layer of anchor RY to seed anchors
        for q in range(n):
            qml.RY(phi=float(angle_anchor[q]), wires=q)

        # Depth-wise alternation between rotations and YY/XX entanglers
        for layer in range(self.depth):
            even_layer = (layer % 2 == 0)

            # Single-qubit data encodings (axis alternation)
            if even_layer:
                # Z then X
                for q in range(n):
                    qml.RZ(phi=float(angle_main[q]), wires=q)
                    qml.RX(phi=float(angle_aux[q]), wires=q)
            else:
                # Y then Z with a shifted channel
                for q in range(n):
                    qml.RY(phi=float(angle_aux[q]), wires=q)
                    qml.RZ(phi=float(angle_main[q]), wires=q)

            # Entanglers: global-to-cluster via stride schedule
            stride = (1 << layer) % max(2, n)
            if stride in (0, 1):
                stride = 2 if n >= 3 else 1

            pairs_primary = self._entangler_pairs(n=n, stride=stride)
            pairs_primary = self._prune_pairs(pairs=pairs_primary, feat=main)

            # Secondary local pairs (nearest neighbors) to complement connectivity
            pairs_secondary = self._entangler_pairs(n=n, stride=1)
            pairs_secondary = self._prune_pairs(pairs=pairs_secondary, feat=main)

            # Deduplicate while preserving order
            seen = set()
            ent_pairs: List[Tuple[int, int]] = []
            for p in pairs_primary + pairs_secondary:
                a, b = p if p[0] < p[1] else (p[1], p[0])
                if (a, b) not in seen:
                    ent_pairs.append((a, b))
                    seen.add((a, b))

            # Apply YY or XX alternating per layer; data-dependent angle from product features
            for (i, j) in ent_pairs:
                ang = float(self.ent_strength * np.pi * (main[i] * main[j]))
                if even_layer:
                    qml.IsingXX(phi=ang, wires=[i, j])
                else:
                    qml.IsingYY(phi=ang, wires=[i, j])

            # Light anchor refresh to keep anchors distinguishable
            for q in range(n):
                qml.RY(phi=float(0.5 * angle_anchor[q]), wires=q)

        # Final phase re-upload to enrich interference patterns
        for q in range(n):
            qml.RZ(phi=float(0.5 * angle_main[q]), wires=q)
