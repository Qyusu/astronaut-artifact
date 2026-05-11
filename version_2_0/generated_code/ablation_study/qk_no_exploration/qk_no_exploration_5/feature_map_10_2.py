import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class BlendYYXXAnchorG2CV3FeatureMap(BaseFeatureMap):
    """BLEND-YY+XX-ANCHOR-G2C-V3 feature map.

    Deterministic, seeded linear compression (SRHT default) with optional block-averaging,
    alternating single-qubit encodings, anchor scheduling, and blended YY/XX entanglers with
    global-to-cluster coverage.

    Args:
        n_qubits (int): number of qubits (channels)
        depth (int, optional): number of reupload/entangler layers. Defaults to 4.
        seed (int, optional): master seed for reproducibility. Defaults to 1337.
        compress_method (str, optional): 'srht' or 'orthonormal'. Defaults to 'srht'.
        use_block_avg (bool, optional): apply block-averaging before projection. Defaults to True.
        anchor_strength (float, optional): small anchor amplitude (epsilon_anchor). Defaults to 0.04.
        encode_scale (float, optional): scale for single-qubit data angles. Defaults to 1.2.
        ent_strength (float, optional): entangler angle scale. Defaults to 0.9.
        prune_ratio (float, optional): fraction of entangler pairs pruned by score. Defaults to 0.0.
        energy_preserving (bool, optional): SRHT energy-preserving scaling. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        seed: int = 1337,
        compress_method: str = "srht",
        use_block_avg: bool = True,
        anchor_strength: float = 0.04,
        encode_scale: float = 1.2,
        ent_strength: float = 0.9,
        prune_ratio: float = 0.0,
        energy_preserving: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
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
        self._M_input: int = 80
        self._Npad: int = 128
        # anchor schedule strides (coprime with n_x surrogate). Sigma_t=1 implicit.
        self._sigma_p_default: int = 3
        self._a0_offset: int = (self.seed % max(1, self.n_qubits))

    # ------------------------
    # Compression utilities
    # ------------------------
    def _block_average(self, x: np.ndarray) -> np.ndarray:
        M = self._M_input
        n = self.n_qubits
        if not self.use_block_avg:
            return x.copy()
        if n >= 60:
            B_stage = M
        elif 32 <= n < 60:
            B_stage = min(M, 2 * n)
        else:
            B_stage = 64 if M > 64 else min(32, M)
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
        xb = self._block_average(x)
        xpad = np.zeros(self._Npad, dtype=float)
        xpad[: xb.shape[0]] = xb
        signs = rng.choice([-1.0, 1.0], size=self._Npad)
        v = xpad * signs
        v = v.copy()
        self._fht_inplace(v)
        v = v / np.sqrt(self._Npad)
        B_stage = int(np.clip(min(max(2 * self.n_qubits, 16), self._M_input), 16, self._M_input))
        idx = rng.choice(self._Npad, size=B_stage, replace=False)
        idx.sort()
        y = v[idx]
        if self.energy_preserving and B_stage > 0:
            y = y * np.sqrt(self._Npad / B_stage)
        if self.n_qubits < B_stage:
            G = rng.normal(size=(B_stage, self.n_qubits))
            Q, _ = np.linalg.qr(G, mode="reduced")  # (B_stage x n)
            y = (Q.T @ y)
        elif self.n_qubits > B_stage:
            y = np.pad(y, (0, self.n_qubits - B_stage))
        return y.astype(float)

    def _orthonormal_gaussian_project(self, x: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        M = x.shape[0]
        eff_n = min(self.n_qubits, M)
        G = rng.normal(size=(eff_n, M))
        Q, _ = np.linalg.qr(G.T, mode="reduced")  # (M x eff_n)
        C = Q.T  # (eff_n x M)
        y = C @ x
        if self.n_qubits > eff_n:
            y = np.pad(y, (0, self.n_qubits - eff_n))
        return y.astype(float)

    def _compress(self, x: np.ndarray) -> np.ndarray:
        if self.compress_method == "srht":
            return self._srht_project(x)
        return self._orthonormal_gaussian_project(x)

    # ------------------------
    # Entangler/anchor utilities
    # ------------------------
    def _prepare_channels(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        proj = self._compress(x)
        proj_center = proj - float(np.mean(proj))
        max_abs = float(np.max(np.abs(proj_center)))
        if max_abs > 1e-12:
            main = np.clip(proj_center / max_abs, -1.0, 1.0)
        else:
            main = proj_center
        anchor = main.copy()
        return main.astype(float), anchor.astype(float)

    def _strides(self, n: int) -> List[int]:
        if n >= 6:
            return [1, 3]
        if n >= 4:
            return [1, 2]
        return [1]

    def _pairs_for_stride(self, n: int, s: int, phase: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if n < 2:
            return pairs
        for i in range(phase, n, 2):
            j = (i + s) % n
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            pairs.append((a, b))
        # unique pairs
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for p in pairs:
            if p not in seen:
                uniq.append(p)
                seen.add(p)
        return uniq

    def _kappa_multiplier(self, index: int) -> float:
        # small rational diversity sequence
        seq = [1.0, 4.0 / 3.0, 5.0 / 4.0, 6.0 / 5.0, 7.0 / 6.0]
        return float(seq[index % len(seq)])

    def _prune_pairs(self, pairs: List[Tuple[int, int]], feat: np.ndarray) -> List[Tuple[int, int]]:
        if not pairs or self.prune_ratio <= 0.0:
            return pairs
        scores = np.array([abs(float(feat[i] * feat[j])) for (i, j) in pairs], dtype=float)
        k = int(np.ceil((1.0 - self.prune_ratio) * len(pairs)))
        if k <= 0:
            return []
        idx = np.argsort(-scores)[:k]
        return [pairs[t] for t in idx]

    def _anchor_index(self, q: int, layer: int, micro_idx: int, n: int) -> int:
        # a(q,l,p,t) with sigma_t=1, sigma_l=0, sigma_p=3 (coprime to 10; generally good)
        a0 = self._a0_offset
        sigma_p = self._sigma_p_default
        return int((a0 + layer * sigma_p + micro_idx + q) % n)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample compressed to 80 features.
        """
        # input handling
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._M_input:
            if x.shape[0] > self._M_input:
                x = x[: self._M_input]
            else:
                x = np.pad(x, (0, self._M_input - x.shape[0]))

        main, anchor = self._prepare_channels(x)
        n = self.n_qubits

        # angles
        angle_main = self.encode_scale * np.pi * main
        angle_aux = self.encode_scale * np.pi * np.roll(main, 1)

        # initial anchor seeding
        for q in range(n):
            aidx = self._anchor_index(q=q, layer=0, micro_idx=0, n=n)
            anch = 2.0 * np.pi * self.anchor_strength * anchor[aidx]
            qml.RY(phi=float(anch), wires=q)

        # layer-wise encoding and entanglers
        strides = self._strides(n)
        for layer in range(self.depth):
            even_layer = (layer % 2 == 0)
            # single-qubit data re-upload (axis alternation)
            if even_layer:
                for q in range(n):
                    qml.RZ(phi=float(angle_main[q]), wires=q)
                    qml.RX(phi=float(angle_aux[q]), wires=q)
            else:
                for q in range(n):
                    qml.RY(phi=float(angle_aux[q]), wires=q)
                    qml.RZ(phi=float(angle_main[q]), wires=q)

            # micro-steps cover long-range + local with deterministic 2-coloring per stride
            micro_steps: List[Tuple[int, int]] = []
            for s in strides:
                micro_steps.append((s, 0))
                micro_steps.append((s, 1))

            for m_idx, (s, phase) in enumerate(micro_steps):
                # small anchor refresh with deterministic schedule
                for q in range(n):
                    aidx = self._anchor_index(q=q, layer=layer + 1, micro_idx=m_idx + 1, n=n)
                    anch = 2.0 * np.pi * self.anchor_strength * anchor[aidx]
                    qml.RY(phi=float(0.5 * anch), wires=q)

                pairs = self._pairs_for_stride(n=n, s=s, phase=phase)
                pairs = self._prune_pairs(pairs=pairs, feat=main)

                # apply blended XX+YY with rational kappa diversity
                for p_idx, (i, j) in enumerate(pairs):
                    kappa = self._kappa_multiplier(index=p_idx + layer * 31 + m_idx * 7)
                    # sum and difference channels
                    ch_sum = float(main[i] + main[j])
                    ch_diff = float(main[i] - main[j])
                    # scale angles moderately to avoid over-rotation
                    ang_xx = float(0.5 * self.ent_strength * np.pi * kappa * ch_sum)
                    ang_yy = float(0.5 * self.ent_strength * np.pi * kappa * ch_diff)
                    if even_layer:
                        qml.IsingXX(phi=ang_xx, wires=[i, j])
                        qml.IsingYY(phi=ang_yy, wires=[i, j])
                    else:
                        qml.IsingYY(phi=ang_yy, wires=[i, j])
                        qml.IsingXX(phi=ang_xx, wires=[i, j])

        # final phase sprinkle
        for q in range(n):
            qml.RZ(phi=float(0.5 * angle_main[q]), wires=q)
