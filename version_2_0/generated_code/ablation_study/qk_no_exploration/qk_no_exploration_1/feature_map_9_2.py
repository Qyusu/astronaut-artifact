import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import hashlib
from typing import Optional


class TriadPRPLC_GFCheckerDyadicsFeatureMap(BaseFeatureMap):
    """Triad-PRP-LC + GF-Checker Dyadics feature map.

    Deterministic PRP permutations with layer coloring, global-frame checkerboard
    dyadic entanglers, and micro-bus phase injections. Linear in data, non-trainable,
    scalable to any number of qubits.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): number of triad layers (depth). Default: 4.
        angle_scale (float, optional): base angle scale lambda in [0.2, 0.55]. Default: 0.35.
        features_per_rotation (int, optional): number of PCA features blended per single-qubit rotation. Default: 3.
        entangling_angle (float, optional): Ising ZZ angle for dyadic couplings. Default: 0.25*np.pi.
        bus_period (int, optional): micro-bus event period in layers. Default: 2.
        bus_size (int, optional): number of features in bus dot-product. Default: 12.
        bus_strength (float, optional): bus strength multiplier for phase/couplings. Default: 0.25*np.pi.
        master_seed (int, optional): master seed for deterministic PRP and hashing. Default: 2025.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        angle_scale: float = 0.35,
        features_per_rotation: int = 3,
        entangling_angle: float = 0.25 * np.pi,
        bus_period: int = 2,
        bus_size: int = 12,
        bus_strength: float = 0.25 * np.pi,
        master_seed: int = 2025,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.angle_scale: float = float(angle_scale)
        self.features_per_rotation: int = max(1, int(features_per_rotation))
        self.entangling_angle: float = float(entangling_angle)
        self.bus_period: int = max(1, int(bus_period))
        self.bus_size: int = max(1, int(bus_size))
        self.bus_strength: float = float(bus_strength)
        self.master_seed: int = int(master_seed)

        # axis-specific scales (layer-color compatible)
        self.scale_rx: float = self.angle_scale * np.pi
        self.scale_ry: float = self.angle_scale * np.pi
        self.scale_rz: float = 2.0 * self.angle_scale * np.pi

        # deterministic micro dither to break symmetries
        self.dither_scale: float = 0.02

    # --------------------------
    # Deterministic helpers (PRP and hashing)
    # --------------------------
    def _hash_int(self, s: str) -> int:
        return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)

    def _rng(self, seed_int: int) -> np.random.Generator:
        return np.random.default_rng(seed_int % (2**63 - 1))

    def _perm_for_layer(self, layer: int, size: int) -> np.ndarray:
        rng = self._rng(self._hash_int(f"perm|{self.master_seed}|{layer}|{size}"))
        return rng.permutation(size)

    def _blend_features(self, x: np.ndarray, tag: str, k: int) -> float:
        # select k distinct feature indices with signs in {-1,+1}, blend into [-1,1] scale
        D = int(x.shape[0])
        if D == 0:
            return 0.0
        rng = self._rng(self._hash_int(f"blend|{tag}|{D}"))
        idx = rng.choice(D, size=min(k, D), replace=False)
        signs = rng.integers(low=0, high=2, size=idx.shape[0]) * 2 - 1
        vals = (2.0 * x[idx] - 1.0) * signs
        return float(np.sum(vals) / np.sqrt(max(1, vals.size)))

    def _dither(self, layer: int, wire_pos: int) -> float:
        h = self._hash_int(f"dith|{self.master_seed}|{layer}|{wire_pos}")
        return (-1.0 if (h & 1) else 1.0) * self.dither_scale

    # --------------------------
    # Global frame (GF) with checkerboard option
    # --------------------------
    def _apply_frame(self, frame_id: int, wires: np.ndarray) -> None:
        # frame_id cycle: 0 -> I, 1 -> H^⊗n, 2 -> (S H)^⊗n, 3 -> checkerboard Ry(pi/2) on even positions
        if frame_id == 1:
            for w in wires:
                qml.Hadamard(wires=w)
        elif frame_id == 2:
            for w in wires:
                qml.S(wires=w)
                qml.Hadamard(wires=w)
        elif frame_id == 3:
            for idx, w in enumerate(wires):
                if (idx % 2) == 0:
                    qml.RY(phi=0.5 * np.pi, wires=w)

    def _unapply_frame(self, frame_id: int, wires: np.ndarray) -> None:
        if frame_id == 1:
            for w in wires:
                qml.Hadamard(wires=w)
        elif frame_id == 2:
            for w in wires:
                qml.adjoint(qml.Hadamard)(wires=w)
                qml.adjoint(qml.S)(wires=w)
        elif frame_id == 3:
            for idx, w in enumerate(wires):
                if (idx % 2) == 0:
                    qml.RY(phi=-0.5 * np.pi, wires=w)

    # --------------------------
    # Micro-bus event (deterministic sparse global correlation)
    # --------------------------
    def _bus_phase(self, x: np.ndarray, layer: int) -> float:
        blend = self._blend_features(x=x, tag=f"bus|{self.master_seed}|{layer}", k=self.bus_size)
        return self.bus_strength * blend

    # --------------------------
    # Circuit construction
    # --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure flat float array in [0,1]
        x = np.asarray(x, dtype=float).ravel()
        n = self.n_qubits
        all_wires = np.arange(n, dtype=int)

        # Triad layers
        for l in range(self.n_layers):
            perm = self._perm_for_layer(layer=l, size=n)
            color = l % 3  # layer coloring to change rotation order

            # A) Data-dependent single-qubit rotations (linear encoding)
            for j, pos in enumerate(perm):
                w = int(all_wires[pos])
                # axis-specific blended projections (deterministic, sparse, linear)
                bx = self._blend_features(x=x, tag=f"X|{l}|{pos}|{self.master_seed}", k=self.features_per_rotation)
                by = self._blend_features(x=x, tag=f"Y|{l}|{pos}|{self.master_seed}", k=self.features_per_rotation)
                bz = self._blend_features(x=x, tag=f"Z|{l}|{pos}|{self.master_seed}", k=self.features_per_rotation)
                # angles with small symmetry-breaking dither
                thx = self.scale_rx * bx + self._dither(layer=l, wire_pos=pos)
                thy = self.scale_ry * by - self._dither(layer=l, wire_pos=pos)
                thz = self.scale_rz * bz

                # layer-colored order
                if color == 0:
                    qml.RY(phi=thy, wires=w)
                    qml.RX(phi=thx, wires=w)
                    qml.RZ(phi=thz, wires=w)
                elif color == 1:
                    qml.RX(phi=thx, wires=w)
                    qml.RZ(phi=thz, wires=w)
                    qml.RY(phi=thy, wires=w)
                else:
                    qml.RZ(phi=thz, wires=w)
                    qml.RY(phi=thy, wires=w)
                    qml.RX(phi=thx, wires=w)

            # B) Fast mixer on a subset (Hadamards on alternating sites)
            for idx, w in enumerate(all_wires):
                if ((idx + l) % 2) == 0:
                    qml.Hadamard(wires=int(w))

            # C) Global-frame checkerboard dyadic entanglers
            frame_id = l % 4  # cycle frames
            self._apply_frame(frame_id=frame_id, wires=all_wires)

            # checkerboard pairs, alternating offset by layer
            offset = l % 2
            for i in range(offset, n - 1, 2):
                a = int(all_wires[i])
                b = int(all_wires[i + 1])
                qml.IsingZZ(phi=self.entangling_angle, wires=[a, b])

            self._unapply_frame(frame_id=frame_id, wires=all_wires)

            # D) Deterministic micro-bus event every bus_period layers
            if ((l + 1) % self.bus_period) == 0 and n >= 2:
                phi_bus = self._bus_phase(x=x, layer=l)
                # two disjoint roots when available
                roots = [int(all_wires[(3 * l + 1) % n])]
                if n >= 4:
                    roots.append(int(all_wires[(5 * l + 2) % n]))
                used = set()
                for r in roots:
                    if r in used:
                        continue
                    used.add(r)
                    # local phase
                    qml.RZ(phi=phi_bus, wires=r)
                    # sparse correlated couplings to neighbors (inject weak global correlation)
                    p1 = int(all_wires[(r + 1) % n])
                    if p1 not in used:
                        qml.IsingZZ(phi=0.5 * phi_bus, wires=[r, p1])
                    if n >= 3:
                        p2 = int(all_wires[(r + 2) % n])
                        if p2 not in used:
                            qml.IsingZZ(phi=0.5 * phi_bus, wires=[r, p2])
