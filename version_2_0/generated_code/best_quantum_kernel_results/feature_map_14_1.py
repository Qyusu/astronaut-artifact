import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml


class ABInterleaveEC3DualExpCanonicalBlockRefined(BaseFeatureMap):
    """AB‑Interleave‑EC3‑DualExp‑CanonicalBlock‑Refined feature map.

    Design summary (implementation oriented):
    - AB-Interleave: start in H superposition, alternate A (data-encoding) and B (mixing) layers.
    - DualExp encoding: per-qubit RZ and RX with centered features.
    - EC3 intra-block entanglement: degree-3 circulant expander per block with layer-shifted offsets.
    - CanonicalBlock-Refined: contiguous blocks, periodic cross-block merges.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int): total depth (A/B alternation). Default 10.
        block_size (Optional[int]): canonical block size. If None, set to min(8, n_qubits) with lower bound 2.
        alpha_z (float): scale for per-qubit RZ encoding on centered features. Default 0.9.
        alpha_x (float): scale for per-qubit RX encoding on centered features. Default 1.1.
        beta_zz (float): scale for pairwise ZZ encoding via CNOT-RZ-CNOT. Default 0.8.
        gamma_mix (float): CRX mixing angle used in B-layers. Default 0.4.
        mix_y (float): single-qubit RY mixer angle used in B-layers. Default 0.3.
        t_merge (int): cross-block merge period (in A-layers). Default 3.
        s_cross (int): number of cross-block edges per adjacent block pair during merge rounds. Default 1.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 10,
        block_size: Optional[int] = None,
        alpha_z: float = 0.9,
        alpha_x: float = 1.1,
        beta_zz: float = 0.8,
        gamma_mix: float = 0.4,
        mix_y: float = 0.3,
        t_merge: int = 3,
        s_cross: int = 1,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        # choose a practical default block size (<=8 typical), clipped to [2, n_qubits]
        if block_size is None:
            bs = min(8, max(2, n_qubits))
        else:
            bs = int(block_size)
        self.block_size: int = int(max(2, min(n_qubits, bs)))
        # encoding/mixing strengths (kept in small-angle regime for stability)
        self.alpha_z: float = float(alpha_z)
        self.alpha_x: float = float(alpha_x)
        self.beta_zz: float = float(beta_zz)
        self.gamma_mix: float = float(gamma_mix)
        self.mix_y: float = float(mix_y)
        # canonical cross-block merge settings
        self.t_merge: int = int(max(1, t_merge))
        self.s_cross: int = int(max(1, s_cross))

    # -------------------- internal helpers --------------------
    def _blocks(self, Q: int) -> List[Tuple[int, int]]:
        """Partition into contiguous blocks [start, end).
        Returns list of (s, e).
        """
        blocks: List[Tuple[int, int]] = []
        if Q <= 0:
            return blocks
        B = int(np.ceil(Q / self.block_size))
        for b in range(B):
            s = b * self.block_size
            e = min((b + 1) * self.block_size, Q)
            if s < e:
                blocks.append((s, e))
        return blocks

    def _apply_zz(self, i: int, j: int, theta: float) -> None:
        """Implement exp(-i theta/2 Z_i Z_j) via CNOT-RZ-CNOT if |theta|>1e-12."""
        if abs(theta) <= 1e-12 or i == j:
            return
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=theta, wires=j)
        qml.CNOT(wires=[i, j])

    def _intrablock_ec3_edges(self, s: int, e: int, layer: int) -> List[Tuple[int, int]]:
        """Degree-3 circulant-like edges inside a block with layer-dependent shift."""
        k = e - s
        if k < 2:
            return []
        max_deg = min(3, k - 1)
        offsets = list(range(1, max_deg + 1))  # [1,2,3] up to k-1
        edges = set()
        shift = layer % k
        for r in offsets:
            for idx in range(k):
                i = s + idx
                j = s + ((idx + r + shift) % k)
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                edges.add((a, b))
        return list(edges)

    def _cross_block_edges(self, blocks: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """One or more cross edges between adjacent blocks (circularly)."""
        if len(blocks) <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        B = len(blocks)
        for b in range(B):
            s1, e1 = blocks[b]
            s2, e2 = blocks[(b + 1) % B]
            # primary bridge
            edges.append((e1 - 1, s2))
            # optional additional bridges
            for c in range(1, self.s_cross):
                i2 = max(s1, e1 - 1 - c)
                j2 = min(s2 + c, e2 - 1)
                if i2 >= s1 and j2 < e2:
                    a, b2 = (i2, j2) if i2 < j2 else (j2, i2)
                    edges.append((a, b2))
        # deduplicate
        edges = list({(min(i, j), max(i, j)) for (i, j) in edges if i != j})
        return edges

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = self.n_qubits
        if Q <= 0:
            return

        # Input handling and centering into [-0.5, 0.5]
        x = np.asarray(x, dtype=float).reshape(-1)
        F: int = int(x.shape[0])
        if F == 0:
            # fallback no-data circuit: just a layer of H
            for q in range(Q):
                qml.Hadamard(wires=q)
            return
        z = x - 0.5

        # Initial AB-Interleave: start in uniform superposition
        for q in range(Q):
            qml.Hadamard(wires=q)

        # Prepare block structure and feature scheduling stride
        blocks = self._blocks(Q)
        stride = int(np.ceil(F / Q))

        for layer in range(self.n_layers):
            is_A_layer = (layer % 2 == 0)

            # Per-layer feature assignment: interleave features across layers and qubits
            f_for_q = [int((q + layer * stride) % F) for q in range(Q)]

            if is_A_layer:
                # DualExp single-qubit encodings
                for q in range(Q):
                    v = float(z[f_for_q[q]])
                    qml.RZ(phi=self.alpha_z * v, wires=q)
                    qml.RX(phi=self.alpha_x * v, wires=q)

                # Intra-block EC3 entangling with data-dependent ZZ angles
                for (s, e) in blocks:
                    edges = self._intrablock_ec3_edges(s, e, layer)
                    for (i, j) in edges:
                        vi = float(z[f_for_q[i]])
                        vj = float(z[f_for_q[j]])
                        theta = self.beta_zz * (vi * vj)
                        self._apply_zz(i, j, theta)

                # Periodic cross-block merges (smaller angle)
                if (layer % self.t_merge) == (self.t_merge - 1):
                    cb_edges = self._cross_block_edges(blocks)
                    for (i, j) in cb_edges:
                        vi = float(z[f_for_q[i]])
                        vj = float(z[f_for_q[j]])
                        theta = 0.5 * self.beta_zz * (vi * vj)
                        self._apply_zz(i, j, theta)
            else:
                # Mixing B-layer: light single-qubit RY + ring CRX entanglers
                for q in range(Q):
                    qml.RY(phi=self.mix_y, wires=q)
                if Q >= 2:
                    for q in range(Q):
                        ctrl = q
                        tgt = (q + 1) % Q
                        qml.CRX(phi=self.gamma_mix, wires=[ctrl, tgt])
                # Symmetry breaking with sparse H on even indices every other B-layer
                if (layer % 4) == 1:
                    for q in range(0, Q, 2):
                        qml.Hadamard(wires=q)
