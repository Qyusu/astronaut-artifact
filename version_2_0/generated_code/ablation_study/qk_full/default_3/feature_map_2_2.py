import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple


class OACSCRAMPaMLiteFeatureMap(BaseFeatureMap):
    """OA‑CSCRAM‑PaM‑Lite feature map.

    Device-agnostic logical-style preprocessing with orthonormal channel projections
    and deterministic brickwork parity + diffuser built from CZ and IsingZZ.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of repeated encoding blocks. Defaults to 2.
        theta0 (float, optional): IsingZZ diffuser angle. Defaults to np.pi/6.
        alpha (float, optional): global scale for RY channel angles. Defaults to 1.0.
        beta (float, optional): global scale for RZ channel angles. Defaults to 1.0.
    """

    # robust z-score defaults for [0,1] normalized PCA inputs
    _MU_DEFAULT: float = 0.5
    _SIG_DEFAULT: float = 0.25  # conservative; avoids tiny denominators

    # robust amplitude scalers from Normal(0,1): m99(|Z|)≈2.576 => s≈pi/(2*m99)
    _S_RY_DEFAULT: float = float(np.pi / (2.0 * 2.576))
    _S_RZ_DEFAULT: float = float(np.pi / (2.0 * 2.576))

    def __init__(
        self,
        n_qubits: int,
        n_blocks: int = 2,
        theta0: float = float(np.pi / 6.0),
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.theta0: float = float(theta0)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)

        # preprocessing stats (training-set surrogates; can be overridden externally if needed)
        self._d: int = 80
        self._mu: np.ndarray = np.full(self._d, self._MU_DEFAULT, dtype=float)
        self._sig: np.ndarray = np.full(self._d, self._SIG_DEFAULT, dtype=float)
        self._s_ry: float = self._S_RY_DEFAULT
        self._s_rz: float = self._S_RZ_DEFAULT

        # build low-coherence orthonormal bases for RY and RZ channels
        self._W_ry, self._W_rz = self._make_orthonormal_bases(dim=self._d, seed=777)

        # OA-like strides over logical feature space (size d)
        self._strides: List[int] = self._make_coprime_strides(self._d, self.n_blocks)

        # seeds for deterministic index mixing
        self._seeds = {
            "ry": 11,
            "rz1": 17,
            "rz2": 29,
        }

    def _make_coprime_strides(self, d: int, n_blocks: int) -> List[int]:
        cop = [k for k in range(1, d) if gcd(k, d) == 1]
        if not cop:
            cop = [1]
        return [cop[i % len(cop)] for i in range(n_blocks)]

    def _rand_orthogonal(self, dim: int, rng: np.random.Generator) -> np.ndarray:
        A = rng.normal(size=(dim, dim))
        Q, R = np.linalg.qr(A)
        # fix sign ambiguity for determinism
        s = np.sign(np.diag(R))
        s[s == 0] = 1.0
        Q = Q * s
        return Q.astype(float)

    def _mutual_coherence(self, A: np.ndarray, B: np.ndarray) -> float:
        M = A.T @ B
        return float(np.max(np.abs(M)))

    def _make_orthonormal_bases(self, dim: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        W_ry = self._rand_orthogonal(dim, rng)
        # choose among a few candidates for W_rz to minimize mutual coherence
        best_W_rz = None
        best_mu = 1e9
        for k in range(3):
            cand = self._rand_orthogonal(dim, rng)
            mu = self._mutual_coherence(W_ry, cand)
            if mu < best_mu:
                best_mu = mu
                best_W_rz = cand
        return W_ry, best_W_rz  # both (dim, dim)

    def _proj_channels(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # z-score with safeguards
        z = (x - self._mu) / (self._sig + 1e-9)
        a_ry = self._s_ry * (self._W_ry @ z)
        a_rz = self._s_rz * (self._W_rz @ z)
        return a_ry, a_rz  # shape (80,), (80,)

    def _feature_index(self, kind: str, b: int, q: int, d: int, s_b: int) -> int:
        base = self._seeds[kind]
        # OA-style mixing across block and wire with stride over logical space
        return int((base + b * (2 * base + 1) + q * s_b + (b + 1) * (q + 3)) % d)

    def _brickwork_layers_ring(self, Q: int, start_parity: int) -> List[List[Tuple[int, int]]]:
        # two disjoint layers on a ring: even and odd, starting with start_parity in {0,1}
        layers: List[List[Tuple[int, int]]] = []
        even_pairs: List[Tuple[int, int]] = []
        for i in range(0, Q - 1, 2):
            even_pairs.append((i, i + 1))
        layers.append(even_pairs if start_parity % 2 == 0 else [])
        odd_pairs: List[Tuple[int, int]] = []
        for i in range(1, Q - 1, 2):
            odd_pairs.append((i, i + 1))
        # close the ring on odd layer
        odd_pairs.append((Q - 1, 0))
        layers.append(odd_pairs if start_parity % 2 == 1 else [])
        # ensure both layers are present in order: even then odd; if one is empty, keep empty
        if start_parity % 2 == 0:
            return [even_pairs, odd_pairs]
        else:
            return [[], odd_pairs]

    def _apply_scrambler(self, inverse: bool = False) -> None:
        # C_b: H on all, S on odd wires; inverse reverses order with S^dag then H
        if not inverse:
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)
                if q % 2 == 1:
                    qml.S(wires=q)
        else:
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    qml.adjoint(qml.S)(wires=q)
                qml.Hadamard(wires=q)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the OA‑CSCRAM‑PaM‑Lite feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        d = self._d

        # project channels (deterministic; training-time stats can override class members)
        a_ry, a_rz = self._proj_channels(x.astype(float))

        for b in range(self.n_blocks):
            s_b = self._strides[b % len(self._strides)]

            # Local single-qubit uploads
            for q in range(Q):
                idx_ry = self._feature_index("ry", b=b, q=q, d=d, s_b=s_b)
                idx_rz1 = self._feature_index("rz1", b=b, q=q, d=d, s_b=s_b)
                qml.RY(phi=self.alpha * float(a_ry[idx_ry]), wires=q)
                qml.RZ(phi=self.beta * float(a_rz[idx_rz1]), wires=q)

            # U_M parity compute-rotate-uncompute using brickwork pairs (both layers)
            layers = self._brickwork_layers_ring(Q, start_parity=b % 2)
            for layer in layers:
                for u, v in layer:
                    qml.CNOT(wires=[u, v])
                    idx_rz2 = self._feature_index("rz2", b=b, q=v, d=d, s_b=s_b)
                    qml.RZ(phi=self.beta * float(a_rz[idx_rz2]), wires=v)
                    qml.CNOT(wires=[u, v])

            # Diffuser: C_b · E_b · RZZ_b(theta0) · C_b^†
            self._apply_scrambler(inverse=False)

            # E_b: CZ brickwork (both layers to cover ring)
            even_pairs = [(i, i + 1) for i in range(0, Q - 1, 2)]
            odd_pairs = [(i, i + 1) for i in range(1, Q - 1, 2)] + ([(Q - 1, 0)] if Q > 1 else [])
            for (u, v) in even_pairs:
                qml.CZ(wires=[u, v])
            for (u, v) in odd_pairs:
                qml.CZ(wires=[u, v])

            # RZZ on same graph
            for (u, v) in even_pairs:
                qml.IsingZZ(phi=self.theta0, wires=[u, v])
            for (u, v) in odd_pairs:
                qml.IsingZZ(phi=self.theta0, wires=[u, v])

            self._apply_scrambler(inverse=True)
