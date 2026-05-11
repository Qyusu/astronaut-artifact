import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import hashlib
from typing import List, Optional


class TriadPRPLCMotifTiledECDyadicsFeatureMap(BaseFeatureMap):
    """Triad‑PRP‑LC Motif‑Tiled + EC‑Dyadics feature map.

    Deterministic per-tile diversification with pseudo-random permutations (PRP),
    layer color shifts across {X,Y,Z}, a per-tile Clifford toggle, and dyadic
    entangling patterns. Works with any number of qubits.

    Args:
        n_qubits (int): number of qubits
        reps (int, optional): number of triad repetitions per tile (depth control). Default: 1
        motif_size (Optional[int], optional): target motif size per tile; if None, set adaptively.
            Default: None (auto)
        enc_strength (float, optional): global multiplier for data encoding angles. Default: 1.0
        features_per_rotation (int, optional): sparse features blended per single-qubit rotation. Default: 2
        inter_coupling_strength (float, optional): angle for optional inter-motif sparse couplings. Default: 0.2*np.pi
        r_block (int, optional): inter-motif coupling periodicity (every r_block motifs). Default: 8
        master_seed (int, optional): master seed for deterministic diversification. Default: 1337
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 1,
        motif_size: Optional[int] = None,
        enc_strength: float = 1.0,
        features_per_rotation: int = 2,
        inter_coupling_strength: float = 0.2 * np.pi,
        r_block: int = 8,
        master_seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = max(1, int(reps))
        self.master_seed: int = int(master_seed)
        self.features_per_rotation: int = max(1, int(features_per_rotation))
        self.enc_strength: float = float(enc_strength)
        self.inter_coupling_strength: float = float(inter_coupling_strength)
        self.r_block: int = max(1, int(r_block))

        # adaptive motif size (device independent, good defaults)
        if motif_size is None:
            if n_qubits >= 16:
                m = 16
            elif n_qubits >= 8:
                m = max(4, n_qubits // 2)
            else:
                m = n_qubits
        else:
            m = max(2, min(int(motif_size), n_qubits))
        self.motif_size: int = m

        # axis-specific angle scales (Triad coloring: X, Y, Z)
        self.scale_rx: float = self.enc_strength * np.pi
        self.scale_ry: float = self.enc_strength * np.pi
        self.scale_rz: float = self.enc_strength * 2.0 * np.pi

        # small deterministic dither to break exact symmetries
        self.dither_scale: float = 0.03

    # --------------------------
    # Helper utilities (deterministic PRP and hashing)
    # --------------------------
    def _hash_int(self, s: str) -> int:
        return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)

    def _rng(self, seed_int: int) -> np.random.Generator:
        # reduce to 63-bit for PCG64 seeding
        return np.random.default_rng(seed_int % (2**63 - 1))

    def _tile_wires(self) -> List[List[int]]:
        # ceil partition into motifs of size self.motif_size
        tiles: List[List[int]] = []
        m = self.motif_size
        n = self.n_qubits
        start = 0
        while start < n:
            end = min(start + m, n)
            tiles.append(list(range(start, end)))
            start = end
        return tiles

    def _perm_for_layer(self, tile_seed: int, layer: int, size: int) -> List[int]:
        rng = self._rng(self._hash_int(f"perm|{tile_seed}|{layer}"))
        return list(rng.permutation(size))

    def _color_for_layer(self, tile_seed: int, layer: int) -> int:
        # 0 -> X, 1 -> Y, 2 -> Z
        return self._hash_int(f"color|{tile_seed}|{layer}") % 3

    def _axis_scale(self, color: int) -> float:
        if color == 0:
            return self.scale_rx
        if color == 1:
            return self.scale_ry
        return self.scale_rz

    def _dither(self, tile_seed: int, layer: int, wire_local: int) -> float:
        h = self._hash_int(f"dither|{tile_seed}|{layer}|{wire_local}")
        sgn = -1.0 if (h & 1) else 1.0
        return sgn * self.dither_scale

    def _sparse_feature_blend(
        self,
        x: np.ndarray,
        tile_seed: int,
        layer: int,
        wire_local: int,
        how_many: int,
    ) -> float:
        # Deterministically select 'how_many' unique feature indices and +/- signs, blend into [-1,1]-scaled sum.
        D = int(x.shape[0])
        rng = self._rng(self._hash_int(f"blend|{tile_seed}|{layer}|{wire_local}|{D}"))
        idx = rng.choice(D, size=min(how_many, D), replace=False)
        signs = rng.integers(low=0, high=2, size=idx.shape[0]) * 2 - 1  # in {-1, +1}
        vals = (2.0 * x[idx] - 1.0) * signs
        if vals.size == 0:
            return 0.0
        return float(np.sum(vals) / np.sqrt(vals.size))

    def _dyadic_level(self, tile_seed: int, layer: int, size: int) -> int:
        levels = max(1, int(np.ceil(np.log2(size))))
        return self._hash_int(f"dyad|{tile_seed}|{layer}|{size}") % levels

    # --------------------------
    # Circuit construction
    # --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Safety: ensure flat float array
        x = np.asarray(x, dtype=float).ravel()

        tiles = self._tile_wires()
        T = len(tiles)

        # Per-tile deterministic Clifford toggle for decorrelation
        for t, wires_t in enumerate(tiles):
            if len(wires_t) == 0:
                continue
            p_local = t % len(wires_t)
            w = wires_t[p_local]
            if (t % 2) == 0:
                qml.S(wires=w)
            else:
                qml.adjoint(qml.S)(wires=w)

        # Triad repetitions
        for l in range(self.reps):
            for t, wires_t in enumerate(tiles):
                size_t = len(wires_t)
                if size_t == 0:
                    continue

                tile_seed = self._hash_int(f"tile|{self.master_seed}|{t}")
                perm = self._perm_for_layer(tile_seed=tile_seed, layer=l, size=size_t)
                color = self._color_for_layer(tile_seed=tile_seed, layer=l)
                scale = self._axis_scale(color=color)

                # Triad Part A: data-dependent single-qubit rotations (PRP + color shift)
                for j, local_idx in enumerate(perm):
                    wire = wires_t[local_idx]
                    blend = self._sparse_feature_blend(
                        x=x, tile_seed=tile_seed, layer=l, wire_local=local_idx, how_many=self.features_per_rotation
                    )
                    theta = scale * blend + self._dither(tile_seed=tile_seed, layer=l, wire_local=local_idx)
                    if color == 0:
                        qml.RX(phi=theta, wires=wire)
                    elif color == 1:
                        qml.RY(phi=theta, wires=wire)
                    else:
                        qml.RZ(phi=theta, wires=wire)

                # Triad Part B: alternating orthonormal mixers (Hadamard pattern)
                # Even/odd partition using permutation order for diversity
                for j, local_idx in enumerate(perm):
                    if (j + l) % 2 == 0:
                        qml.Hadamard(wires=wires_t[local_idx])

                # Triad Part C: EC-Dyadic entanglers (deterministic CZ pattern by XOR level)
                if size_t >= 2:
                    level = self._dyadic_level(tile_seed=tile_seed, layer=l, size=size_t)
                    stride = 1 << level
                    for i in range(size_t):
                        j_partner = i ^ stride
                        if j_partner < size_t and i < j_partner:
                            qml.CZ(wires=[wires_t[i], wires_t[j_partner]])

            # Optional sparse inter-motif couplings every r_block motifs (global correlation)
            if T >= 2 and (l % 1) == 0:  # once per repetition layer
                for t in range(0, T - 1):
                    if (t % self.r_block) == 0:
                        a = tiles[t][-1]
                        b = tiles[t + 1][0]
                        qml.IsingZZ(phi=self.inter_coupling_strength, wires=[a, b])
