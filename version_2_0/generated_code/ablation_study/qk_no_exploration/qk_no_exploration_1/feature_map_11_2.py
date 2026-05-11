import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional
import pennylane as qml


class WLFSRTriadGFCheckerSCMB(BaseFeatureMap):
    """WLFSR‑Triad + GF‑Checker Dyadics with Slow‑Cadence Micro‑Bus (Stability‑Aware).

    Deterministic Walsh-row triads per stability buckets (n_ref), dyadic-offset
    ZZ entanglers with GF(2) checker masking and 3-color implementation, plus a
    slow-cadence micro-bus CZ chain around a small RZ injection.

    Args:
        n_qubits (int): number of qubits
        n_layers (Optional[int]): number of layers; if None, computed from coverage rule
        layers_scale (float): scale for coverage-based layer count
        lambda_rot (float): rotation strength multiplier for single-qubit encoders
        lambda_ent (float): base strength for ZZ entanglers (pre-decay)
        micro_beta (float): micro-bus strength (max amplitude ≈ micro_beta)
        micro_cadence (int): apply micro-bus every `micro_cadence` layers
        n_ref (int): stability reference qubit count for bucketization (n ≤ n_ref recommended)
    """

    # Fixed design constants
    _K: int = 80  # input feature dimension (PCA compressed)

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        layers_scale: float = 1.2,
        lambda_rot: float = 0.9,
        lambda_ent: float = 0.22,
        micro_beta: float = 0.1 * math.pi,
        micro_cadence: int = 2,
        n_ref: int = 64,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers_scale: float = float(layers_scale)
        self.lambda_rot: float = float(lambda_rot)
        self.lambda_ent: float = float(lambda_ent)
        self.micro_beta: float = float(micro_beta)
        self.micro_cadence: int = int(max(1, micro_cadence))
        self.n_ref: int = int(max(1, n_ref))

        # Walsh pool size R (power of two, at least 128 to avoid sequency bias on small K)
        self.R: int = max(128, 1 << int(math.ceil(math.log2(self._K))))
        self._N: int = self.R  # alias

        # Build deterministic column selection from R to K (even spacing)
        self._col_idx: np.ndarray = self._build_col_selector(N=self._N, K=self._K)

        # Precompute Walsh row signs restricted to selected columns (R x K, entries in {+1,-1})
        self._c_bank: np.ndarray = self._build_walsh_rows(self._N, self._col_idx)

        # Triad blocks (orthonormal blocks by contiguous row slices, size 3 with wrap fill)
        self._triad_blocks: List[List[int]] = self._build_triad_blocks(R=self.R, block_size=3)
        self._num_blocks: int = len(self._triad_blocks)

        # Stability-aware bucketization (n_ref buckets) and per-qubit block lists
        self._blocks_per_qubit: List[List[int]] = self._assign_blocks_to_qubits(
            n=self.n_qubits, n_ref=self.n_ref, R=self.R, triad_blocks=self._triad_blocks
        )
        # Per-qubit deterministic phases
        self._phases: np.ndarray = self._build_qubit_phases(self._blocks_per_qubit)

        # Streaming stride (coprime to num_blocks for coverage)
        self._stream_stride: int = self._choose_stride(self._num_blocks)

        # Dyadic offsets for ZZ matchings
        self._dyadic_offsets: List[int] = self._build_dyadic_offsets(self.n_qubits)

        # Micro-bus vector (deterministic ±1 pattern, normalized)
        rng = np.random.RandomState(17)
        v = rng.choice([-1.0, 1.0], size=self._K).astype(float)
        self._v_bus: np.ndarray = v / math.sqrt(self._K)

        # Auto layers if not specified: ceil(scale * num_blocks / n)
        if n_layers is None:
            auto_layers = int(math.ceil(self.layers_scale * max(1, self._num_blocks) / max(1, self.n_qubits)))
            self.n_layers: int = max(1, auto_layers)
        else:
            self.n_layers = int(max(1, n_layers))

    # -------------------------------------------------
    # Circuit
    # -------------------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Center and scale input (x in [0,1])
        xin = np.asarray(x, dtype=float).reshape(-1)
        y = np.zeros(self._K, dtype=float)
        y[: min(self._K, xin.size)] = xin[: min(self._K, xin.size)]
        y = y - 0.5  # zero-center
        # normalized feature for dot products
        y_scaled = y  # kept as centered; projections will be mean-abs scaled implicitly

        for ell in range(self.n_layers):
            # Per-layer rotation coefficients (deterministic, low-chaos irrationals)
            cZ = self.lambda_rot * math.pi * self._frac(math.sqrt(2.0) * (ell + 1))
            golden = (1.0 + math.sqrt(5.0)) * 0.5
            cX = self.lambda_rot * math.pi * self._frac(golden * (ell + 1))
            cY = self.lambda_rot * math.pi * self._frac(math.sqrt(3.0) * (ell + 1))

            # Entangler angle with slow decay
            theta_ent = (self.lambda_ent * math.pi) / math.sqrt(1.0 + float(ell))

            # Single-qubit uploads via triads
            for q in range(self.n_qubits):
                blocks_q = self._blocks_per_qubit[q]
                m_q = len(blocks_q)
                if m_q == 0:
                    continue
                bidx = blocks_q[(ell * self._stream_stride + int(self._phases[q])) % m_q]
                triad_rows = self._triad_blocks[bidx]

                rZ = triad_rows[0 % len(triad_rows)]
                rX = triad_rows[1 % len(triad_rows)]
                rY = triad_rows[2 % len(triad_rows)]

                vz = float(np.dot(self._c_bank[rZ], y_scaled))
                vx = float(np.dot(self._c_bank[rX], y_scaled))
                vy = float(np.dot(self._c_bank[rY], y_scaled))

                thetaZ = cZ * vz
                thetaX = cX * vx
                thetaY = cY * vy

                qml.RY(phi=thetaY, wires=q)
                qml.RX(phi=thetaX, wires=q)
                qml.RZ(phi=thetaZ, wires=q)

            # Dyadic-offset ZZ entanglers with GF-checker masking and 3-color split
            if self._dyadic_offsets:
                for offset in self._dyadic_offsets:
                    edges = self._matching_edges(offset=offset, n=self.n_qubits)
                    # GF(2) checker mask: keep roughly half the edges, alternating with layer/offset
                    edges = [(i, j) for (i, j) in edges if (((i * j + offset + ell) & 1) == 0)]
                    if not edges:
                        continue
                    # 3-color by chunking (deterministic)
                    nE = len(edges)
                    c1 = nE // 3
                    c2 = (2 * nE) // 3
                    E1 = edges[:c1]
                    E2 = edges[c1:c2]
                    E3 = edges[c2:]

                    for (i, j) in E1:
                        qml.IsingZZ(phi=theta_ent, wires=[i, j])
                    for (i, j) in E2:
                        qml.Hadamard(wires=i)
                        qml.IsingZZ(phi=theta_ent, wires=[i, j])
                        qml.Hadamard(wires=i)
                    for (i, j) in E3:
                        qml.Hadamard(wires=j)
                        qml.IsingZZ(phi=theta_ent, wires=[i, j])
                        qml.Hadamard(wires=j)

            # Slow-cadence micro-bus (every micro_cadence layers)
            if (ell % self.micro_cadence) == 0:
                bus_wire = (ell // self.micro_cadence) % self.n_qubits
                # angle bounded by micro_beta in magnitude due to v_bus normalization
                bus_val = float(np.dot(self._v_bus, y_scaled))
                bus_angle = self.micro_beta * bus_val
                # CZ chain, inject small RZ on bus, undo chain
                for w in range(self.n_qubits - 1):
                    qml.CZ(wires=[w, w + 1])
                qml.Hadamard(wires=bus_wire)
                qml.RZ(phi=bus_angle, wires=bus_wire)
                qml.Hadamard(wires=bus_wire)
                for w in range(self.n_qubits - 1):
                    qml.CZ(wires=[w, w + 1])

    # -------------------------------------------------
    # Build components
    # -------------------------------------------------
    @staticmethod
    def _build_col_selector(N: int, K: int) -> np.ndarray:
        idx = np.floor(np.arange(K) * (N / K)).astype(int)
        # ensure uniqueness; fill deterministically if collisions occur
        seen = set()
        unique = []
        for v in idx:
            if v not in seen:
                seen.add(int(v))
                unique.append(int(v))
        if len(unique) < K:
            pool = [i for i in range(N) if i not in seen]
            unique += pool[: K - len(unique)]
        return np.array(unique[:K], dtype=int)

    def _build_walsh_rows(self, N: int, cols: np.ndarray) -> np.ndarray:
        R = N
        K = cols.shape[0]
        out = np.empty((R, K), dtype=float)
        for r in range(R):
            for j, c in enumerate(cols):
                out[r, j] = 1.0 if (((r & int(c)).bit_count() % 2) == 0) else -1.0
        # scale rows so dot(out[r], y) approximates normalized projection
        return out / math.sqrt(K)

    @staticmethod
    def _build_triad_blocks(R: int, block_size: int = 3) -> List[List[int]]:
        blocks: List[List[int]] = []
        num_full = R // block_size
        tail = R % block_size
        for t in range(num_full):
            base = t * block_size
            blocks.append([base + i for i in range(block_size)])
        if tail > 0:
            base = num_full * block_size
            tail_rows = [base + i for i in range(tail)]
            # wrap fill deterministically
            wrap_needed = block_size - tail
            tail_rows += [i for i in range(wrap_needed)]
            blocks.append(tail_rows)
        return blocks

    @staticmethod
    def _assign_blocks_to_qubits(
        n: int, n_ref: int, R: int, triad_blocks: List[List[int]]
    ) -> List[List[int]]:
        # Bucketization of rows into n_ref contiguous buckets
        bsz = int(math.ceil(R / max(1, n_ref)))
        def bucket_of_row(r: int) -> int:
            j = r // bsz
            return min(j, n_ref - 1)
        # Map bucket -> qubit deterministically
        def qubit_of_bucket(j: int) -> int:
            return min(int((j * n) // max(1, n_ref)), n - 1) if n > 0 else 0
        # Assign blocks based on their first row's bucket
        blocks_per_qubit: List[List[int]] = [[] for _ in range(max(1, n))]
        for b_idx, rows in enumerate(triad_blocks):
            j = bucket_of_row(rows[0])
            q = qubit_of_bucket(j)
            blocks_per_qubit[q].append(b_idx)
        # Fallback if any qubit has no blocks (rare when n <= n_ref)
        if n > 0:
            all_blocks = list(range(len(triad_blocks)))
            for q in range(n):
                if len(blocks_per_qubit[q]) == 0:
                    blocks_per_qubit[q] = [b for b in all_blocks if (b % n) == q]
                    if len(blocks_per_qubit[q]) == 0:
                        blocks_per_qubit[q] = all_blocks.copy()
        return blocks_per_qubit

    @staticmethod
    def _build_qubit_phases(blocks_per_qubit: List[List[int]]) -> np.ndarray:
        phases = np.zeros(len(blocks_per_qubit), dtype=int)
        for q, blist in enumerate(blocks_per_qubit):
            m = max(1, len(blist))
            phases[q] = (7 * (q + 1) + 1) % m
        return phases

    @staticmethod
    def _choose_stride(num_blocks: int) -> int:
        if num_blocks <= 1:
            return 1
        s = 3
        while math.gcd(s, num_blocks) != 1:
            s += 2
        return s

    @staticmethod
    def _build_dyadic_offsets(n: int) -> List[int]:
        offsets: List[int] = []
        max_off = n // 2
        p = 0
        while (1 << p) <= max_off:
            offsets.append(1 << p)
            p += 1
        return offsets

    @staticmethod
    def _matching_edges(offset: int, n: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n <= 1:
            return edges
        for i in range(n):
            j = (i + offset) % n
            if i < j:
                edges.append((i, j))
        return edges

    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)
