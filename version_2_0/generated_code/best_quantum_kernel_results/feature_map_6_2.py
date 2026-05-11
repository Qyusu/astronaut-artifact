import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class TriMix2PassEC3XXAltFeatureMap(BaseFeatureMap):
    """TriMix‑2Pass‑EC3‑XXAlt (Q0‑tiled, block‑local, de‑aliased, quantized‑robust).

    Canonical, strictly linear encoder with deterministic OOD checks and a block‑local
    U_block applied on Q0=8 wires. The circuit is qubit‑count agnostic: for n_qubits >= 8,
    disjoint 8‑wire blocks are used in parallel when available; remaining feature blocks
    are applied sequentially (reusing the same block wires); for n_qubits < 8, a single
    partial block uses all available wires.

    Args:
        n_qubits (int): number of qubits
        feature_dim (int, optional): number of classical features. Defaults to 80.
        per_feature_scales (Optional[np.ndarray], optional): S_f max-abs scales of shape (feature_dim,).
            If None, uses ones (no OOD for inputs in [0,1]). Canonical encoder is x_f = raw_f / (4*S_f).
            OOD policy: if any |raw_f| > S_f at runtime, a RuntimeError is raised. Defaults to None.
        enable_triplets (bool, optional): enable sparse 3-body MultiRZ injections. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        feature_dim: int = 80,
        per_feature_scales: Optional[np.ndarray] = None,
        enable_triplets: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.feature_dim: int = int(feature_dim)
        self.enable_triplets: bool = bool(enable_triplets)

        # canonical constants (fixed, non-trainable)
        self._Q0: int = 8  # canonical block size
        # single-feature coefficients (rad)
        self._alpha_A: float = 1.0
        self._alpha_B: float = 1.0
        self._beta_A: float = 1.0
        self._beta_B: float = 1.0
        # pairwise coefficients (rad)
        self._gamma_A: float = 0.5
        self._gamma_B: float = 0.5
        # triplet coefficient (rad)
        self._gamma_3: float = 0.25
        # algebraic multipliers (irrational, deterministic)
        self._m_red: float = 1.0
        self._m_blue: float = 1.0 / np.sqrt(2.0)
        self._m_green: float = (np.sqrt(5.0) - 1.0) / 2.0
        self._color_multipliers: Tuple[float, float, float] = (
            self._m_red,
            self._m_blue,
            self._m_green,
        )
        # Z micro parity multipliers per layer parity
        self._micro_even: float = 1.0
        self._micro_odd: float = 1.0 / np.sqrt(2.0)
        # expander steps per color (block-local ring)
        self._steps: Tuple[int, ...] = (1, 2, 3)

        # encoder scales
        if per_feature_scales is None:
            self.per_feature_scales: np.ndarray = np.ones(self.feature_dim, dtype=float)
            # Only enforce OOD if user provided explicit scales
            self._enforce_ood: bool = False
        else:
            s = np.asarray(per_feature_scales, dtype=float)
            if s.ndim != 1:
                raise ValueError("per_feature_scales must be 1D")
            if s.shape[0] != self.feature_dim:
                raise ValueError("per_feature_scales length must equal feature_dim")
            s[s == 0.0] = 1.0
            self.per_feature_scales: np.ndarray = s
            self._enforce_ood: bool = True

    # -------------- helpers --------------
    def _edge_pairs(self, size: int, step: int) -> List[Tuple[int, int]]:
        """Generate a disjoint set of pairs (u,v) on a ring of length 'size' with distance 'step'."""
        used = set()
        pairs: List[Tuple[int, int]] = []
        for i in range(size):
            if i in used:
                continue
            j = (i + step) % size
            if j == i or j in used:
                continue
            pairs.append((i, j))
            used.add(i)
            used.add(j)
        return pairs

    def _apply_single_qubit_uploads(self, wires: List[int], x_block: np.ndarray, pass_id: str, layer_parity: int) -> None:
        """Apply local single-qubit uploads per pass."""
        if pass_id == "A":
            for q, w in enumerate(wires):
                val = float(x_block[q])
                qml.RY(phi=self._alpha_A * val, wires=w)
                qml.RZ(phi=self._beta_A * val * (self._micro_even if (layer_parity % 2 == 0) else self._micro_odd), wires=w)
        elif pass_id == "B":
            for q, w in enumerate(wires):
                val = float(x_block[q])
                qml.RX(phi=self._alpha_B * val, wires=w)
                qml.RZ(phi=self._beta_B * val * (self._micro_even if (layer_parity % 2 == 0) else self._micro_odd), wires=w)

    def _apply_pairwise_ec3(self, wires: List[int], x_block: np.ndarray, pass_id: str) -> None:
        """Apply tri-color pairwise injections: ZZ (pass A) and XX via conjugation (pass B)."""
        M = len(wires)
        steps = tuple(s for s in self._steps if 0 < s < M)
        if not steps:
            return
        for c_idx, step in enumerate(steps):
            m_c = self._color_multipliers[c_idx % 3]
            pairs = self._edge_pairs(size=M, step=step)
            for (u_loc, v_loc) in pairs:
                u = wires[u_loc]
                v = wires[v_loc]
                xu = float(x_block[u_loc])
                xv = float(x_block[v_loc])
                # deterministic ± schedule by color index
                if c_idx % 2 == 0:
                    comb = xu - xv
                else:
                    comb = xu + xv
                if pass_id == "A":
                    angle = self._gamma_A * m_c * comb
                    qml.IsingZZ(phi=angle, wires=[u, v])
                else:  # pass B uses XX via H conjugation
                    angle = self._gamma_B * m_c * comb
                    qml.Hadamard(wires=u)
                    qml.Hadamard(wires=v)
                    qml.IsingZZ(phi=angle, wires=[u, v])
                    qml.Hadamard(wires=u)
                    qml.Hadamard(wires=v)

            # sparse triplets after each third-color (once per color sweep if enabled)
            if self.enable_triplets and (c_idx % 3 == 2):
                # choose non-overlapping triplets along the block
                i = 0
                while i + 2 < M:
                    a, b, c = wires[i], wires[i + 1], wires[i + 2]
                    xa = float(x_block[i])
                    xb = float(x_block[i + 1])
                    xc = float(x_block[i + 2])
                    theta = self._gamma_3 * (1.0 * xa + (1.0 / np.sqrt(2.0)) * xb + ((np.sqrt(5.0) - 1.0) / 2.0) * xc)
                    qml.MultiRZ(theta=theta, wires=[a, b, c])
                    i += 3

    def _u_block(self, block_wires: List[int], x_block: np.ndarray) -> None:
        """Canonical U_block on a set of wires using block-local EC3 and alternating XX."""
        # Pass A: local uploads + ZZ
        self._apply_single_qubit_uploads(wires=block_wires, x_block=x_block, pass_id="A", layer_parity=0)
        self._apply_pairwise_ec3(wires=block_wires, x_block=x_block, pass_id="A")
        # Pass B: local uploads + XX (via H)
        self._apply_single_qubit_uploads(wires=block_wires, x_block=x_block, pass_id="B", layer_parity=1)
        self._apply_pairwise_ec3(wires=block_wires, x_block=x_block, pass_id="B")

    # -------------- main --------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # runtime OOD check (deterministic, linear encoder policy)
        x = np.asarray(x, dtype=float)
        F = x.shape[0]
        if F != self.feature_dim:
            # allow fallback: align to configured dim via trunc/pad zeros deterministically
            if F > self.feature_dim:
                x = x[: self.feature_dim]
            else:
                x = np.pad(x, (0, self.feature_dim - F), mode="constant", constant_values=0.0)
        # Enforce OOD only when explicit scales were provided; allow tiny numerical tolerance
        if getattr(self, "_enforce_ood", False):
            if np.any(np.abs(x) > (self.per_feature_scales + 1e-12)):
                raise RuntimeError("TriMix-XXAlt OOD: runtime feature exceeds published S_f scale")

        # canonical linear encoder: x_enc in approximately [-0.5, 0.5]
        x_enc = x / (4.0 * self.per_feature_scales)

        # determine block wires
        if self.n_qubits >= self._Q0:
            block_size = self._Q0
            n_full_blocks = self.n_qubits // self._Q0
            wire_blocks: List[List[int]] = [
                list(range(b * self._Q0, (b + 1) * self._Q0)) for b in range(n_full_blocks)
            ]
            if n_full_blocks == 0:
                # should not happen due to branch, safety
                wire_blocks = [list(range(self.n_qubits))]
        else:
            block_size = self.n_qubits
            wire_blocks = [list(range(self.n_qubits))]

        # slice features into Q0-sized blocks
        total_blocks = int(np.ceil(self.feature_dim / block_size)) if block_size > 0 else 0
        # apply blocks sequentially; if multiple physical blocks exist, use them in round-robin
        for r in range(total_blocks):
            start = r * block_size
            stop = min((r + 1) * block_size, self.feature_dim)
            x_block = np.zeros(block_size, dtype=float)
            x_block[: stop - start] = x_enc[start:stop]
            block_idx = r % len(wire_blocks)
            wires = wire_blocks[block_idx]
            self._u_block(block_wires=wires, x_block=x_block)
