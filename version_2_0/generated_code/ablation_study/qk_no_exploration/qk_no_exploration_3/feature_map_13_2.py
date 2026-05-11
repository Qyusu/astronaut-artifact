import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml


class MUB6PentaEchoXYZQCalLinFeatureMap(BaseFeatureMap):
    """MUB6-PentaEcho-XYZ-QCal-Lin feature map.

    - Patch-tiling with deterministic inter-patch expander-style coupling
    - 3-axis single-qubit linear embedding per layer
    - Two-qubit penta-echo palette with small-angle splitting and optional asymmetry
    - Optional triads disabled by default ("Lin" variant relies on pair commutators)
    - Works for any n_qubits; defaults tuned for n_qubits=10 noiseless simulation
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 5,
        patch_size: int = 8,
        f_pair: int = 2,
        d_exp: int = 4,
        s_pair: float = 0.05,
        s_triad: float = 0.20,
        triad_density: float = 0.0,
        axis_scales: tuple | None = None,
        asym_delta: float = 0.05,
        seed: int | None = 11,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            layers (int, optional): number of feature-map layers. Defaults to 5.
            patch_size (int, optional): size of each patch template p. Defaults to 8.
            f_pair (int, optional): number of disjoint intra-patch pair matchings per layer. Defaults to 2.
            d_exp (int, optional): desired inter-patch expander degree (3 or 4 recommended). Defaults to 4.
            s_pair (float, optional): pair-encoding strength. Defaults to 0.05.
            s_triad (float, optional): triad-encoding strength (used if triads enabled). Defaults to 0.20.
            triad_density (float, optional): fraction of triads per patch per layer (0..1). Defaults to 0.0.
            axis_scales (tuple|None, optional): RX/RY/RZ scales. Defaults to (pi/6, pi/6, pi/6).
            asym_delta (float, optional): penta-echo deterministic asymmetry (sum of weights fixed). Defaults to 0.05.
            seed (int|None, optional): RNG seed for deterministic weight generation. Defaults to 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.patch_size: int = int(max(2, patch_size))
        self.f_pair: int = int(max(1, f_pair))
        self.d_exp: int = int(max(0, d_exp))
        self.s_pair: float = float(s_pair)
        self.s_triad: float = float(s_triad)
        self.triad_density: float = float(max(0.0, min(1.0, triad_density)))
        if axis_scales is None:
            axis_scales = (np.pi / 6.0, np.pi / 6.0, np.pi / 6.0)
        self.axis_scales: tuple = tuple(float(v) for v in axis_scales)
        self.asym_delta: float = float(max(0.0, min(0.25, asym_delta)))
        self.seed: int | None = int(seed) if seed is not None else None

        # internal lazy state
        self._D: int | None = None
        self._rng: np.random.Generator | None = None
        self._W_axes: list[np.ndarray] | None = None  # (n,3,D) per layer
        self._B: list[np.ndarray] | None = None  # (n,D) per layer for pairs
        self._C: list[np.ndarray] | None = None  # (n,D) per layer for triads
        self._weights_initialized: bool = False

    # ----------------------- helpers -----------------------
    @staticmethod
    def _norm_rows(mat: np.ndarray) -> np.ndarray:
        eps = 1e-12
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms < eps, eps, norms)
        return mat / norms

    def _lazy_init_weights(self, D: int) -> None:
        if self._weights_initialized:
            return
        self._D = D
        self._rng = np.random.default_rng(self.seed)
        self._W_axes, self._B, self._C = [], [], []
        for _ in range(self.layers):
            W = self._rng.normal(0.0, 1.0, size=(self.n_qubits, 3, D))
            W = W.reshape(self.n_qubits * 3, D)
            W = self._norm_rows(W).reshape(self.n_qubits, 3, D)
            B = self._norm_rows(self._rng.normal(0.0, 1.0, size=(self.n_qubits, D)))
            C = self._norm_rows(self._rng.normal(0.0, 1.0, size=(self.n_qubits, D)))
            self._W_axes.append(W)
            self._B.append(B)
            self._C.append(C)
        self._weights_initialized = True

    @staticmethod
    def _build_patches(n: int, patch_size: int) -> list[list[int]]:
        patches: list[list[int]] = []
        start = 0
        while start < n:
            patches.append(list(range(start, min(start + patch_size, n))))
            start += patch_size
        return patches

    @staticmethod
    def _ring_matching(indices: list[int], offset: int) -> list[tuple[int, int]]:
        # disjoint nearest-neighbor pairs with given local offset
        pairs: list[tuple[int, int]] = []
        m = len(indices)
        if m < 2:
            return pairs
        start = offset % 2
        for k in range(start, m - 1, 2):
            pairs.append((indices[k], indices[k + 1]))
        return pairs

    def _penta_weights(self) -> list[float]:
        # weights sum to 5; asymmetry distributed on second and fourth segments
        d = self.asym_delta
        return [1.0, 1.0 + d, 1.0, 1.0 - d, 1.0]

    def _apply_conjugated_zz(self, pauli: str, i: int, j: int, angle: float) -> None:
        # Conjugate ZZ to target two-qubit Pauli product
        def _pre() -> None:
            if pauli == "ZZ":
                return
            if pauli == "XX":
                qml.Hadamard(wires=i)
                qml.Hadamard(wires=j)
            elif pauli == "YY":
                qml.adjoint(qml.S)(wires=i)
                qml.adjoint(qml.S)(wires=j)
                qml.Hadamard(wires=i)
                qml.Hadamard(wires=j)
            elif pauli == "ZX":
                qml.Hadamard(wires=j)
            elif pauli == "XZ":
                qml.Hadamard(wires=i)

        _pre()
        qml.IsingZZ(phi=angle, wires=[i, j])
        qml.adjoint(_pre)()

    def _penta_echo_pair(self, i: int, j: int, gamma: float, frames: list[str], w: list[float]) -> None:
        # 5-segment palindromic echo with small angles
        for m, pauli in enumerate(frames):
            eps = (w[m] * gamma) / 5.0
            if eps != 0.0:
                self._apply_conjugated_zz(pauli=pauli, i=i, j=j, angle=eps)

    def _interpatch_generators(self, P: int) -> list[int]:
        if P <= 1:
            return []
        if P < 6 or self.d_exp <= 1:
            return [1]
        gens: list[int] = [1, -1]
        if self.d_exp >= 3:
            gens.append(P // 2)
        if self.d_exp >= 4:
            gens.append(-(P // 2))
        # canonicalize to modulo P in [-(P-1), P-1]
        return gens

    def _mixer_pre_patch(self, layer_index: int, patch: list[int]) -> None:
        # light CZ mixer inside patch (alternating parity)
        if len(patch) < 2:
            return
        parity = layer_index % 2
        for t in range(parity, len(patch) - 1, 2):
            qml.CZ(wires=[patch[t], patch[t + 1]])

    def _mixer_post_single(self, layer_index: int, q: int) -> None:
        # MUB-like light Clifford post-mix per qubit
        r = (q + 2 * layer_index) % 3
        if r == 0:
            qml.Hadamard(wires=q)
        elif r == 1:
            qml.S(wires=q)
        # r==2: identity

    # --------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        Input x is 80D in [0,1]; we center to [-1,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        x = np.asarray(x, dtype=float).reshape(-1)
        x_lin = 2.0 * x - 1.0

        # lazy init
        self._lazy_init_weights(D=x_lin.size)
        assert self._W_axes is not None and self._B is not None and self._C is not None

        # global Hadamards
        for q in range(n):
            qml.Hadamard(wires=q)

        # patching
        patches = self._build_patches(n=n, patch_size=self.patch_size)
        P = len(patches)
        gens = self._interpatch_generators(P=P)
        frames_cycle = [
            ["ZZ", "XX", "YY", "ZX", "XZ"],  # default palette
            ["ZZ", "XZ", "ZX", "XX", "ZZ"],  # alternate to vary commutators
        ]
        w_penta = self._penta_weights()

        for l in range(self.layers):
            W = self._W_axes[l]
            B = self._B[l]
            C = self._C[l]

            # pre-mix within patches
            for patch in patches:
                self._mixer_pre_patch(layer_index=l, patch=patch)

            # 3-axis local embedding
            sx, sy, sz = self.axis_scales
            proj_x = W[:, 0, :] @ x_lin
            proj_y = W[:, 1, :] @ x_lin
            proj_z = W[:, 2, :] @ x_lin
            for q in range(n):
                if sx != 0.0:
                    qml.RX(phi=sx * proj_x[q], wires=q)
                if sy != 0.0:
                    qml.RY(phi=sy * proj_y[q], wires=q)
                if sz != 0.0:
                    qml.RZ(phi=sz * proj_z[q], wires=q)

            # intra-patch penta-echo pairs
            bproj = B @ x_lin
            frames = frames_cycle[l % len(frames_cycle)]
            for patch in patches:
                for fidx in range(self.f_pair):
                    pairs = self._ring_matching(indices=patch, offset=fidx)
                    for (i, j) in pairs:
                        sigma = 1.0 if ((i + j + l) % 2 == 0) else -1.0
                        gamma = self.s_pair * (bproj[i] + sigma * bproj[j]) / np.sqrt(2.0)
                        self._penta_echo_pair(i=i, j=j, gamma=gamma, frames=frames, w=w_penta)

            # optional triads within patches
            if self.triad_density > 0.0 and n >= 3:
                cproj = C @ x_lin
                for patch in patches:
                    m = len(patch)
                    if m < 3:
                        continue
                    tcount = max(1, int(round(self.triad_density * m / 3.0)))
                    step = max(1, m // tcount)
                    for t in range(tcount):
                        a = patch[(t * step) % m]
                        b = patch[(t * step + 1) % m]
                        c = patch[(t * step + 2) % m]
                        eta = self.s_triad * (cproj[a] + cproj[b] + cproj[c]) / np.sqrt(3.0)
                        qml.PauliRot(theta=eta, pauli_word="ZZZ", wires=[a, b, c])

            # inter-patch expander coupling (deterministic schedule)
            if P >= 2 and len(gens) > 0:
                g = gens[l % len(gens)]
                for a in range(P):
                    b = (a + g) % P
                    if a < b:
                        # choose local indices deterministically and vary with layer
                        pa = patches[a]
                        pb = patches[b]
                        if len(pa) == 0 or len(pb) == 0:
                            continue
                        idx = (l + a) % min(len(pa), len(pb))
                        i, j = pa[idx], pb[idx]
                        sigma = 1.0 if ((i + j + l) % 2 == 0) else -1.0
                        gamma = self.s_pair * (bproj[i] + sigma * bproj[j]) / np.sqrt(2.0)
                        self._penta_echo_pair(i=i, j=j, gamma=gamma, frames=frames, w=w_penta)

            # post single-qubit mixer (light Clifford)
            for q in range(n):
                self._mixer_post_single(layer_index=l, q=q)
