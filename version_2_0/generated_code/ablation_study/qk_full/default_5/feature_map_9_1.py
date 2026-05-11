import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class StepGraceAmpEchoV3FeatureMap(BaseFeatureMap):
    """STEP‑GRACE‑AmpEcho v3: Pareto‑Aware, Orthogonal‑Safeguarded Multi‑Scale Amplitude+Phase Map.

    Dynamic, qubit-count-agnostic feature map combining multi-scale linear uploads with
    heterogeneous entanglers, asymmetric echo micro-layers, sparse parity gadgets, optional
    ZZ couplings, and a deterministic orthogonal safety net.

    The map is non-trainable; all angles are linear in x.

    Recommended defaults target 10-qubit simulators, while remaining robust for any n_qubits.
    """

    # Fixed channel scales (chosen to place typical |u·x| in [0, 1] to angles ~ [0, 0.8π])
    _THETA_Y: float = 0.8 * np.pi
    _THETA_Z: float = 0.7 * np.pi
    _THETA_E1: float = 0.6 * np.pi
    _THETA_E2: float = 0.6 * np.pi
    _THETA_PAR: float = 0.5 * np.pi
    _THETA_ZZ: float = 0.35 * np.pi
    _THETA_ORTH: float = 0.75 * np.pi

    # Layer multiplier m_l = 1 + slope*l capped
    _LAYER_SLOPE: float = 0.10
    _LAYER_CAP: float = 1.40

    # Multi-scale strides
    _STRIDES: Tuple[int, int, int] = (1, 2, 4)

    # Two alternating ring-circulant schedules (coprime to d=80 typical)
    _PHI_EVEN = {1: 13, 2: 23, 4: 29}
    _PHI_ODD = {1: 17, 2: 19, 4: 31}

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 6,
        parity_density: float | None = None,
        parity_size: int = 4,
        rzz_density: float | None = None,
        start_parity_layer: int = 2,
        k_orth: int = 8,
        B_orth: int = 3,
    ) -> None:
        """Initialize the STEP‑GRACE‑AmpEcho v3 feature map.

        Args:
            n_qubits (int): number of qubits (dynamic; any >= 1).
            n_layers (int, optional): circuit depth (number of layers). Defaults to 6.
            parity_density (float | None, optional): fraction of wires covered per layer
                by parity gadgets (approximate). If None, a default based on n_qubits is chosen
                following the v3 Pareto defaults. Defaults to None.
            parity_size (int, optional): parity block size k in {3,4,5}. Defaults to 4.
            rzz_density (float | None, optional): per-layer fraction of ZZ pairs inserted.
                If None, a default based on n_qubits is chosen following v3 defaults. Defaults to None.
            start_parity_layer (int, optional): layers >= this index may include parity gadgets.
                Defaults to 2.
            k_orth (int, optional): number of orthogonal safety rows. Defaults to 8.
            B_orth (int, optional): insert orth rows every B_orth layers. Defaults to 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        self.parity_size: int = int(np.clip(parity_size, 2, max(2, n_qubits)))
        self.start_parity_layer: int = int(max(0, start_parity_layer))
        self.k_orth: int = int(max(0, k_orth))
        self.B_orth: int = int(max(1, B_orth))

        # Conservative, Pareto-aware defaults
        if parity_density is None:
            if n_qubits <= 16:
                parity_density = 0.50
            elif n_qubits <= 32:
                parity_density = 0.33
            else:
                parity_density = 0.25
        if rzz_density is None:
            if n_qubits <= 16:
                rzz_density = 0.00
            elif n_qubits <= 32:
                rzz_density = 0.05
            else:
                rzz_density = 0.10
        self.parity_density: float = float(np.clip(parity_density, 0.0, 1.0))
        self.rzz_density: float = float(np.clip(rzz_density, 0.0, 1.0))

        # Cache orth rows for the typical input dimension d=80; recompute on the fly if d differs.
        self._cached_orth_d: int | None = 80
        self._orth_rows: List[np.ndarray] = self._make_orth_rows(d=80, k=self.k_orth) if self.k_orth > 0 else []

    # ------------------------
    # Helper utilities
    # ------------------------
    @staticmethod
    def _l1_normalize(v: np.ndarray) -> np.ndarray:
        s = np.sum(np.abs(v))
        if s < 1e-12:
            # fallback to uniform positive row
            return np.ones_like(v) / float(len(v))
        return v / s

    @staticmethod
    def _mod_idx(i: int, d: int) -> int:
        return int(i % d)

    def _make_row(self, idx: int, stride: int, d: int) -> np.ndarray:
        """Three-tap smoothed delta centered at idx with hop 'stride', L1-normalized."""
        v = np.zeros(d, dtype=float)
        v[self._mod_idx(idx - stride, d)] = 0.25
        v[self._mod_idx(idx, d)] = 0.50
        v[self._mod_idx(idx + stride, d)] = 0.25
        return self._l1_normalize(v)

    def _row_from_schedule(self, l: int, q: int, stride: int, tau: int, d: int, psi: int) -> np.ndarray:
        phi = self._PHI_EVEN[stride] if (l % 2 == 0) else self._PHI_ODD[stride]
        kappa = (7 * l + 11 * q + 3 * tau * stride) % d
        idx = (phi * l + psi * q + kappa) % d
        return self._make_row(idx=idx, stride=stride, d=d)

    def _make_orth_rows(self, d: int, k: int) -> List[np.ndarray]:
        """Deterministic DCT-like prototypes, sparsified and L1-normalized."""
        rows: List[np.ndarray] = []
        if k <= 0:
            return rows
        # Use DCT-II prototypes with increasing frequency
        for j in range(k):
            v = np.cos((np.pi / d) * (np.arange(d) + 0.5) * (j + 1))
            # sparsify: hard threshold at 10% of max abs
            thr = 0.10 * np.max(np.abs(v))
            v[np.abs(v) < thr] = 0.0
            rows.append(self._l1_normalize(v))
        return rows

    def _brick_entangler(self, offset: int, gate: str) -> None:
        """Apply a brickwork of two-qubit gates with given offset.

        Args:
            offset (int): 0 or 1 typically; pairs (i, i+1) for i in range(offset, ... step 2)
            gate (str): 'CZ' or 'CNOT'
        """
        if self.n_qubits < 2:
            return
        start = offset % 2
        pairs = []
        for i in range(start, self.n_qubits - 1, 2):
            pairs.append((i, i + 1))
        # close the ring if parity matches and n_qubits is even
        if self.n_qubits % 2 == 0 and start == 1:
            pairs.append((self.n_qubits - 1, 0))
        for i, j in pairs:
            if gate == 'CZ':
                qml.CZ(wires=[i, j])
            elif gate == 'CNOT':
                qml.CNOT(wires=[i, j])
            else:
                raise ValueError("Unsupported gate in brick entangler.")

    def _parity_block(self, wires_block: List[int], angle: float) -> None:
        """Compute parity into the last wire, apply RZ, uncompute (CNOT staircase)."""
        if len(wires_block) < 2:
            # single-qubit fallback
            qml.RZ(phi=angle, wires=wires_block[0])
            return
        # fan-in
        for a, b in zip(wires_block[:-1], wires_block[1:]):
            qml.CNOT(wires=[a, b])
        # apply phase on the accumulator
        qml.RZ(phi=angle, wires=wires_block[-1])
        # uncompute
        for a, b in reversed(list(zip(wires_block[:-1], wires_block[1:]))):
            qml.CNOT(wires=[a, b])

    def _choose_parity_blocks(self, n_blocks: int) -> List[List[int]]:
        """Choose approximately equi-spaced contiguous k-size blocks around the ring."""
        if self.n_qubits < 2 or n_blocks <= 0:
            return []
        blocks: List[List[int]] = []
        step = max(1, int(np.floor(self.n_qubits / max(1, n_blocks))))
        for b in range(n_blocks):
            start = (b * step) % self.n_qubits
            blk = [(start + t) % self.n_qubits for t in range(self.parity_size)]
            blocks.append(blk)
        return blocks

    def _choose_zz_pairs(self, n_pairs: int) -> List[Tuple[int, int]]:
        """Deterministic subset of ZZ pairs: use next-nearest neighbors (i, i+2)."""
        if self.n_qubits < 2 or n_pairs <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        step = max(1, int(np.floor(self.n_qubits / max(1, n_pairs))))
        for t in range(n_pairs):
            i = (t * step) % self.n_qubits
            j = (i + 2) % self.n_qubits
            if i != j and (i, j) not in pairs and (j, i) not in pairs:
                pairs.append((i, j))
        return pairs

    def _twirl(self, layer: int) -> None:
        """H/HS heterogeneous twirl across wires."""
        for q in range(self.n_qubits):
            if (layer + q) % 2 == 0:
                qml.Hadamard(wires=q)
            else:
                qml.Hadamard(wires=q)
                qml.S(wires=q)

    # ------------------------
    # Main circuit
    # ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d: int = int(x.shape[0])
        # stride derived from d and n_qubits
        psi: int = int(np.ceil(d / max(1, self.n_qubits)))

        # Ensure orth rows are available for this d
        if self.k_orth > 0 and (self._cached_orth_d != d or len(self._orth_rows) == 0):
            self._orth_rows = self._make_orth_rows(d=d, k=self.k_orth)
            self._cached_orth_d = d

        # Layers
        for l in range(self.n_layers):
            m_l = min(1.0 + self._LAYER_SLOPE * l, self._LAYER_CAP)

            # 1) Amplitude-like upload: RY with multi-scale row per wire
            for q in range(self.n_qubits):
                u_y = self._row_from_schedule(l=l, q=q, stride=self._STRIDES[0], tau=0, d=d, psi=psi)
                ang = m_l * self._THETA_Y * float(np.dot(u_y, x))
                qml.RY(phi=ang, wires=q)

            # Optional orthogonal safety injection every B_orth layers (RY then RZ)
            if self.k_orth > 0 and (l % self.B_orth == 0):
                for q in range(self.n_qubits):
                    j = q % len(self._orth_rows)
                    uo = self._orth_rows[j]
                    a_ry = 0.60 * m_l * self._THETA_ORTH * float(np.dot(uo, x))
                    a_rz = 0.40 * m_l * self._THETA_ORTH * float(np.dot(uo, x))
                    qml.RY(phi=a_ry, wires=q)
                    qml.RZ(phi=a_rz, wires=q)

            # 2) Twirl T1
            self._twirl(layer=l)

            # 3) Z-phase multi-scale pass (s=1)
            for q in range(self.n_qubits):
                u_z1 = self._row_from_schedule(l=l, q=q, stride=self._STRIDES[0], tau=1, d=d, psi=psi)
                qml.RZ(phi=m_l * self._THETA_Z * float(np.dot(u_z1, x)), wires=q)

            # 4) U_A echo: E1 -> RX -> E2
            self._brick_entangler(offset=(l % 2), gate='CZ')
            for q in range(self.n_qubits):
                u_e1 = self._row_from_schedule(l=l, q=q, stride=self._STRIDES[2], tau=2, d=d, psi=psi)
                qml.RX(phi=m_l * self._THETA_E1 * float(np.dot(u_e1, x)), wires=q)
            self._brick_entangler(offset=((l + 1) % 2), gate='CNOT')

            # 5) Twirl T2 and second Z-phase pass (s=2)
            self._twirl(layer=l + 1)
            for q in range(self.n_qubits):
                u_z2 = self._row_from_schedule(l=l, q=q, stride=self._STRIDES[1], tau=3, d=d, psi=psi)
                qml.RZ(phi=m_l * self._THETA_Z * float(np.dot(u_z2, x)), wires=q)

            # 6) U_B echo: E2 -> RY -> E1
            self._brick_entangler(offset=((l + 1) % 2), gate='CNOT')
            for q in range(self.n_qubits):
                u_e2 = self._row_from_schedule(l=l, q=q, stride=self._STRIDES[1], tau=4, d=d, psi=psi)
                qml.RY(phi=m_l * self._THETA_E2 * float(np.dot(u_e2, x)), wires=q)
            self._brick_entangler(offset=(l % 2), gate='CZ')

            # 7) Optional sparse parity gadgets per layer (after L0)
            if self.parity_density > 0.0 and l >= self.start_parity_layer:
                approx_blocks = int(np.floor((self.parity_density * self.n_qubits) / max(1, self.parity_size)))
                blocks = self._choose_parity_blocks(n_blocks=approx_blocks)
                for bi, blk in enumerate(blocks):
                    # Row for block: center at the first wire index effect
                    center_q = blk[0]
                    u_par = self._row_from_schedule(l=l, q=center_q, stride=self._STRIDES[0], tau=5 + bi, d=d, psi=psi)
                    ang_par = m_l * self._THETA_PAR * float(np.dot(u_par, x))
                    self._parity_block(wires_block=blk, angle=ang_par)

            # 8) Optional sparse ZZ couplings
            if self.rzz_density > 0.0:
                n_pairs = int(np.round(self.rzz_density * self.n_qubits))
                pairs = self._choose_zz_pairs(n_pairs=n_pairs)
                for pi, (i, j) in enumerate(pairs):
                    # Pair-specific row (use q=i as anchor)
                    u_zz = self._row_from_schedule(l=l, q=i, stride=self._STRIDES[0], tau=11 + pi, d=d, psi=psi)
                    ang_zz = m_l * self._THETA_ZZ * float(np.dot(u_zz, x))
                    qml.IsingZZ(phi=ang_zz, wires=[i, j])

            # 9) Final short Z polish (s=4) to complete multi-scale coverage
            for q in range(self.n_qubits):
                u_z3 = self._row_from_schedule(l=l, q=q, stride=self._STRIDES[2], tau=21, d=d, psi=psi)
                qml.RZ(phi=0.5 * m_l * self._THETA_Z * float(np.dot(u_z3, x)), wires=q)
