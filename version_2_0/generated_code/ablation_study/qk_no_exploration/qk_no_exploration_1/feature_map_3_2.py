import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class ODREMCFQCyclePSv3FeatureMap(BaseFeatureMap):
    """ODREM-CF-QCycle-PSv3 feature map.

    Implements:
      - Global deterministic scramble of 80-D inputs (optional)
      - Layer-wise orthogonal mixing Q_ell (permutation + sign flips)
      - Block-cyclic feature assignment covering 3*n_qubits features per layer
      - Data encoders RY-RX-RZ with heterogeneous axis scales
      - Deterministic pre/post local frames from {I, H, S, HS}
      - Targeted non-Clifford T insertions on a cycling subset of qubits
      - Heterogeneous ZZ entanglers over cycling graphs (ring, 2-hop, star)

    Notes:
      - Defaults target a 10-qubit noiseless simulator and are dynamic in n_qubits.
      - No measurements are included.

    Args:
        n_qubits (int): number of qubits
        m_layers (int): number of layers (depth). Default 6.
        t_fraction (float): fraction of qubits receiving T per layer in [0,1]. Default 0.25.
        entangler_scale (float): global scale s for ZZ entangler angles. Default 1.0.
        encode_scale (float): base scale for data rotation angles. Default pi.
        use_scramble (bool): apply fixed global input scramble permutation. Default True.
        use_frames (bool): enable pre/post local frames around T and entanglers. Default True.
    """

    def __init__(
        self,
        n_qubits: int,
        m_layers: int = 6,
        t_fraction: float = 0.25,
        entangler_scale: float = 1.0,
        encode_scale: float = np.pi,
        use_scramble: bool = True,
        use_frames: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.m_layers: int = int(m_layers)
        self.t_fraction: float = float(max(0.0, min(1.0, t_fraction)))
        self.entangler_scale: float = float(entangler_scale)
        self.encode_scale: float = float(encode_scale)
        self.use_scramble: bool = bool(use_scramble)
        self.use_frames: bool = bool(use_frames)

        # fixed-size constants for 80-D pre-processing
        self._dim: int = 80
        self._two_pi: float = 2.0 * np.pi

        # build fixed global scramble permutation P0 deterministically
        self._scramble_perm: np.ndarray = self._fixed_scramble_perm(self._dim)

    # ----------------------- classical helpers -----------------------
    def _fixed_scramble_perm(self, d: int) -> np.ndarray:
        # deterministic in-place swap-based permutation without RNG
        perm = list(range(d))
        for i in range(d):
            j = (53 * i + 17) % d
            perm[i], perm[j] = perm[j], perm[i]
        return np.array(perm, dtype=int)

    def _orthogonal_mix(self, layer: int, x: np.ndarray) -> np.ndarray:
        # Q_layer: permutation + sign flips (orthogonal)
        idx = np.arange(self._dim)
        # layer-dependent pairwise swap pattern
        for k in range(0, self._dim - 1, 2):
            if ((k // 2 + layer) % 2) == 0:
                idx[k], idx[k + 1] = idx[k + 1], idx[k]
        y = x[idx]
        # sign flips
        signs = 1.0 - 2.0 * (((np.arange(self._dim) + layer) % 2).astype(float))
        return y * signs

    def _block_cyclic_indices(self, layer: int, n: int) -> List[int]:
        # S_ell = [ (start + t) mod 80 for t in 0..(3n-1) ]
        L = 3 * n
        start = (L * layer) % self._dim
        return [int((start + t) % self._dim) for t in range(L)]

    def _layer_axis_scales(self, layer: int) -> Tuple[float, float, float]:
        # heterogeneous but small variations across layers
        m = max(1, self.m_layers)
        w = self._two_pi * (layer % m) / float(m)
        cY = self.encode_scale * (1.00 + 0.05 * np.sin(w))
        cX = self.encode_scale * (0.80 + 0.05 * np.cos(w))
        cZ = self.encode_scale * (0.60 + 0.05 * np.sin(w + 0.7))
        return float(cY), float(cX), float(cZ)

    def _t_subset(self, layer: int, n: int) -> List[int]:
        if self.t_fraction <= 0.0 or n == 0:
            return []
        k = int(np.ceil(self.t_fraction * n))
        step = 3
        if np.gcd(step, n) != 1:
            step = 2 if np.gcd(2, n) == 1 else 1
        start = (layer * step) % n
        return [int((start + i * step) % n) for i in range(k)]

    def _frame_types(self, layer: int, n: int, tset: List[int]) -> List[str]:
        # base pattern cycling over I,H,S,HS; ensure T-qubits get H or HS
        types = []
        for q in range(n):
            r = (layer + 2 * q) % 4
            g = 'I' if r == 0 else ('H' if r == 1 else ('S' if r == 2 else 'HS'))
            types.append(g)
        for q in tset:
            # enforce Z->X or Z->Y on T-qubits
            types[q] = 'H' if (q % 2 == 0) else 'HS'
        return types

    def _apply_frame(self, gtype: str, q: int) -> None:
        if gtype == 'I':
            return
        if gtype == 'H':
            qml.Hadamard(wires=q)
        elif gtype == 'S':
            qml.S(wires=q)
        elif gtype == 'HS':
            qml.Hadamard(wires=q)
            qml.S(wires=q)

    def _apply_inverse_frame(self, gtype: str, q: int) -> None:
        if gtype == 'I':
            return
        if gtype == 'H':
            qml.Hadamard(wires=q)
        elif gtype == 'S':
            qml.adjoint(qml.S)(wires=q)
        elif gtype == 'HS':
            qml.adjoint(qml.S)(wires=q)
            qml.Hadamard(wires=q)

    def _graph_edges(self, layer: int, n: int) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        mode = layer % 3  # 0: ring, 1: 2-hop ring, 2: star
        edges: List[Tuple[int, int]] = []
        if mode == 0:
            for i in range(n):
                j = (i + 1) % n
                if i < j:
                    edges.append((i, j))
        elif mode == 1 and n > 2:
            for i in range(n):
                j = (i + 2) % n
                if i < j:
                    edges.append((i, j))
        else:  # star
            for j in range(1, n):
                edges.append((0, j))
        return edges

    def _edge_angle(self, layer: int, eidx: int) -> float:
        # heterogeneous yet small angles for stability
        base = 0.30  # rad
        hetero = 1.0 / np.sqrt(1.0 + float(eidx))
        mod = 1.0 + 0.12 * np.sin(0.7 * (layer + 1) + 0.3 * (eidx + 1))
        return float(self.entangler_scale * base * hetero * mod)

    # ----------------------- quantum construction -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for ODREM-CF-QCycle-PSv3.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        if x is None:
            return
        # 1) optional global scramble
        x_in = x
        if self.use_scramble:
            x_in = x_in[self._scramble_perm]

        n = self.n_qubits

        for layer in range(self.m_layers):
            # 2) orthogonal layer mixing
            y = self._orthogonal_mix(layer=layer, x=x_in)

            # 3) block-cyclic assignment for 3n coordinates
            idxs = self._block_cyclic_indices(layer=layer, n=n)

            # 4) data-encoding rotations per qubit
            cY, cX, cZ = self._layer_axis_scales(layer=layer)
            for q in range(n):
                iY = idxs[(3 * q + 0) % len(idxs)]
                iX = idxs[(3 * q + 1) % len(idxs)]
                iZ = idxs[(3 * q + 2) % len(idxs)]
                qml.RY(phi=cY * float(y[iY]), wires=q)
                qml.RX(phi=cX * float(y[iX]), wires=q)
                qml.RZ(phi=cZ * float(y[iZ]), wires=q)

            # 5) pre-frame
            tset = self._t_subset(layer=layer, n=n)
            frames = self._frame_types(layer=layer, n=n, tset=tset) if self.use_frames else ['I'] * n
            for q in range(n):
                self._apply_frame(gtype=frames[q], q=q)

            # 6) targeted non-Clifford T on subset
            for q in tset:
                qml.T(wires=q)

            # 7) ZZ entangler with heterogeneous angles over cycling graphs
            edges = self._graph_edges(layer=layer, n=n)
            for eidx, (i, j) in enumerate(edges):
                phi = self._edge_angle(layer=layer, eidx=eidx)
                qml.IsingZZ(phi=phi, wires=[i, j])

            # 8) post-frame (inverse of pre-frame)
            for q in range(n):
                self._apply_inverse_frame(gtype=frames[q], q=q)
