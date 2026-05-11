import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml


class ALTYYXXSigmaDeltaTCDitherGPruneFeatureMap(BaseFeatureMap):
    """ALT-(YY|XX)+ΣΔ-TC+Dither+GPrune (Validated, Commutator-Corrected & Shot-Aware) feature map.

    Core design:
    - Linear angle encoding with ΣΔ pre-emphasis and deterministic rationalization+dither.
    - Single-qubit RX/RZ carry data; small constant RY acts as bias/stability (π/16 for even layers, π/24 for odd).
    - Alternating two-qubit Ising entanglers per layer: YY on even layers, XX on odd layers, plus a ZZ pass.
    - Gate pruning: two-qubit gates with |angle| <= prune_tol are skipped; a commutator-aware adjustment lowers the
      pruning threshold when adjacent single-qubit activity is high on the edge qubits.
    - Fully dynamic in number of qubits; uses ring connectivity. No measurements are applied.

    Args:
        n_qubits (int): number of qubits.
        num_layers (int, optional): number of encoding layers. Defaults to 3.
        single_scale (float, optional): scaling for single-qubit data angles. Defaults to 1.6.
        xx_scale (float, optional): scaling for IsingXX angles. Defaults to 0.9.
        yy_scale (float, optional): scaling for IsingYY angles. Defaults to 0.9.
        zz_scale (float, optional): scaling for IsingZZ angles. Defaults to 0.6.
        prune_tol (float, optional): pruning threshold for two-qubit angles. Defaults to 0.02.
        quantization_Q (int, optional): denominator for rationalization of inputs in [0,1]. Defaults to 211.
        dither_eps (float, optional): amplitude of deterministic dither. Defaults to 1/32.
        dither_type (str, optional): dither type in {'scrambled_halton','halton','vdc','golden','none'}. Defaults to 'scrambled_halton'.
    """

    def __init__(
        self,
        n_qubits: int,
        num_layers: int = 3,
        single_scale: float = 1.6,
        xx_scale: float = 0.9,
        yy_scale: float = 0.9,
        zz_scale: float = 0.6,
        prune_tol: float = 0.02,
        quantization_Q: int = 211,
        dither_eps: float = 1.0 / 32.0,
        dither_type: str = "scrambled_halton",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.num_layers: int = max(1, int(num_layers))
        self.single_scale: float = float(single_scale)
        self.xx_scale: float = float(xx_scale)
        self.yy_scale: float = float(yy_scale)
        self.zz_scale: float = float(zz_scale)
        self.prune_tol: float = float(prune_tol)
        self.quantization_Q: int = int(quantization_Q)
        self.dither_eps: float = float(dither_eps)
        self.dither_type: str = str(dither_type)

        # fixed internal constants
        self.input_dim: int = 80
        self._seed_base: int = 20251004
        self._leak: float = 0.85  # ΣΔ leak
        self._single_clip: float = 1.7  # spectral safety for single-qubit angles
        self._pair_clip: float = 1.15  # spectral safety for two-qubit angles

        # connectivity (ring); skip entanglers if n_qubits < 2
        if self.n_qubits >= 2:
            self.edges = [(i, (i + 1) % self.n_qubits) for i in range(self.n_qubits)]
        else:
            self.edges = []

        # adjacency for commutator-aware pruning (edges that touch a given qubit)
        self.edge_neighbors = self._build_edge_neighbors()

        # primes for dither/halton
        self._prime_list = self._first_primes(max(2 * self.input_dim, 200))

        # precompute deterministic projection weights
        self._init_weights()

    # -------------------- setup helpers --------------------
    def _build_edge_neighbors(self):
        neighbors = []
        for idx, (a, b) in enumerate(getattr(self, "edges", [])):
            nbs = []
            for jdx, (c, d) in enumerate(getattr(self, "edges", [])):
                if idx == jdx:
                    continue
                if (a == c) or (a == d) or (b == c) or (b == d):
                    nbs.append(jdx)
            neighbors.append(nbs)
        return neighbors

    def _first_primes(self, n: int):
        # simple sieve for first n primes
        primes = []
        candidate = 2
        while len(primes) < n:
            is_prime = True
            for p in primes:
                if p * p > candidate:
                    break
                if candidate % p == 0:
                    is_prime = False
                    break
            if is_prime:
                primes.append(candidate)
            candidate += 1
        return primes

    def _init_weights(self) -> None:
        """Deterministic Rademacher weights for linear projections."""
        L, Q, d = self.num_layers, self.n_qubits, self.input_dim
        # single-qubit weights (RX, RZ): (L, Q, 2, d)
        self.w_single = np.empty((L, Q, 2, d), dtype=float)
        for l in range(L):
            for q in range(Q):
                for ax in range(2):  # 0: RX, 1: RZ
                    seed = (self._seed_base + 1315423911 * (l + 1) + 2654435761 * (q + 7) + 82520 * (ax + 11)) & 0xFFFFFFFF
                    rng = np.random.RandomState(seed)
                    self.w_single[l, q, ax] = rng.choice([-1.0, 1.0], size=d) / np.sqrt(d)

        # pair weights for entanglers: (L, E, 3, d) -> XX, YY, ZZ
        E = len(self.edges)
        self.w_pair = np.empty((L, E, 3, d), dtype=float) if E > 0 else np.zeros((L, 0, 3, d), dtype=float)
        for l in range(L):
            for e_idx in range(E):
                for gtype in range(3):  # 0:XX, 1:YY, 2:ZZ
                    seed = (self._seed_base + 40503 * (l + 3) + 48611 * (e_idx + 5) + 1223 * (gtype + 13)) & 0xFFFFFFFF
                    rng = np.random.RandomState(seed)
                    self.w_pair[l, e_idx, gtype] = rng.choice([-1.0, 1.0], size=d) / np.sqrt(d)

        # temporal coding gains per layer
        self.tc_gain = np.array([1.0 / np.sqrt(l + 1.0) for l in range(L)], dtype=float)

    # -------------------- dither & preprocessing --------------------
    def _radical_inverse(self, i: int, base: int, perm: np.ndarray | None = None) -> float:
        # Halton radical inverse with optional digit permutation (Owen-like scrambling)
        inv_base = 1.0 / float(base)
        f = inv_base
        x = 0.0
        n = i
        while n > 0:
            n, digit = divmod(n, base)
            if perm is not None:
                digit = int(perm[digit])
            x += digit * f
            f *= inv_base
        return x

    def _get_scramble_perm(self, base: int, seed: int) -> np.ndarray:
        rng = np.random.RandomState((seed ^ (base * 1103515245)) & 0xFFFFFFFF)
        perm = np.arange(base)
        rng.shuffle(perm)
        return perm

    def _make_dither(self, d: int) -> np.ndarray:
        if self.dither_type == "none":
            return np.zeros(d)
        if self.dither_type == "golden":
            idx = np.arange(1, d + 1, dtype=float)
            phi = (np.sqrt(5.0) - 1.0) / 2.0
            return self.dither_eps * np.sin(2.0 * np.pi * phi * idx)
        # halton-based dithers
        dith = np.zeros(d, dtype=float)
        for i in range(d):
            base = self._prime_list[i + 1]  # skip prime=2 at i=0 occasionally; use varying bases
            if self.dither_type == "halton":
                val = self._radical_inverse(i + 1, base, perm=None)
            elif self.dither_type == "scrambled_halton":
                perm = self._get_scramble_perm(base=base, seed=self._seed_base + 7919)
                val = self._radical_inverse(i + 1, base, perm=perm)
            else:  # fallback vdc base-2
                val = self._radical_inverse(i + 1, 2, perm=None)
            dith[i] = self.dither_eps * (2.0 * val - 1.0)
        return dith

    def _quantize_dither(self, x: np.ndarray) -> np.ndarray:
        v = np.asarray(x, dtype=float).reshape(-1)
        if v.size != self.input_dim:
            # pad or truncate deterministically to match 80 dims
            if v.size < self.input_dim:
                v = np.pad(v, (0, self.input_dim - v.size), mode="constant", constant_values=0.0)
            else:
                v = v[: self.input_dim]
        v = np.clip(v, 0.0, 1.0)
        dith = self._make_dither(self.input_dim)
        v = np.clip(v + dith, 0.0, 1.0)
        v = np.round(self.quantization_Q * v) / float(self.quantization_Q)
        return np.clip(v, 0.0, 1.0)

    def _sigma_delta_stream(self, v: np.ndarray) -> np.ndarray:
        # leaky ΣΔ around 0.5 and zero-mean unit-RMS scaling
        centered = v - 0.5
        z = np.empty_like(centered)
        s = 0.0
        for i in range(centered.size):
            s = self._leak * s + centered[i]
            z[i] = s
        rms = np.sqrt(np.mean(z * z) + 1e-12)
        z *= 1.0 / rms
        return z

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Builds the feature-map unitary. No measurements are performed.

        Args:
            x (np.ndarray): input data with shape (80,).
        """
        # preprocess input
        v = self._quantize_dither(x)
        z = self._sigma_delta_stream(v)

        # apply layers
        for l in range(self.num_layers):
            gain = self.tc_gain[l]

            # per-qubit single-qubit rotations (data in RX/RZ; small constant RY for bias)
            local_activity = np.zeros(self.n_qubits, dtype=float)
            for q in range(self.n_qubits):
                theta_rx = 2.0 * np.pi * self.single_scale * gain * float(np.dot(self.w_single[l, q, 0], z))
                theta_rz = 2.0 * np.pi * self.single_scale * gain * float(np.dot(self.w_single[l, q, 1], z))
                theta_rx = float(np.clip(theta_rx, -self._single_clip, self._single_clip))
                theta_rz = float(np.clip(theta_rz, -self._single_clip, self._single_clip))

                # constant bias RY for stability (alternating magnitude)
                theta_ry_const = (np.pi / 16.0) if (l % 2 == 0) else (np.pi / 24.0)

                qml.RY(phi=theta_ry_const, wires=int(q))
                qml.RZ(phi=theta_rz, wires=int(q))
                qml.RX(phi=theta_rx, wires=int(q))

                local_activity[q] = abs(theta_rx) + abs(theta_rz) + abs(theta_ry_const)

            # two-qubit entanglers (ring). Alternate YY/XX per layer, always include ZZ.
            if len(self.edges) == 0:
                continue

            # commutator-aware pruning: edges connected to high-activity qubits get stricter threshold
            def edge_threshold(i: int, j: int) -> float:
                act = max(local_activity[i], local_activity[j])
                return self.prune_tol * (0.8 if act > 0.6 else 1.0)

            if l % 2 == 0:
                # YY pass then ZZ
                for e_idx, (i, j) in enumerate(self.edges):
                    phi_yy = 2.0 * np.pi * self.yy_scale * gain * float(np.dot(self.w_pair[l, e_idx, 1], z))
                    phi_yy = float(np.clip(phi_yy, -self._pair_clip, self._pair_clip))
                    if abs(phi_yy) > edge_threshold(i, j):
                        qml.IsingYY(phi=phi_yy, wires=(int(i), int(j)))
                for e_idx, (i, j) in enumerate(self.edges):
                    phi_zz = 2.0 * np.pi * self.zz_scale * gain * float(np.dot(self.w_pair[l, e_idx, 2], z))
                    phi_zz = float(np.clip(phi_zz, -self._pair_clip, self._pair_clip))
                    if abs(phi_zz) > self.prune_tol:
                        qml.IsingZZ(phi=phi_zz, wires=(int(i), int(j)))
            else:
                # XX pass then ZZ
                for e_idx, (i, j) in enumerate(self.edges):
                    phi_xx = 2.0 * np.pi * self.xx_scale * gain * float(np.dot(self.w_pair[l, e_idx, 0], z))
                    phi_xx = float(np.clip(phi_xx, -self._pair_clip, self._pair_clip))
                    if abs(phi_xx) > edge_threshold(i, j):
                        qml.IsingXX(phi=phi_xx, wires=(int(i), int(j)))
                for e_idx, (i, j) in enumerate(self.edges):
                    phi_zz = 2.0 * np.pi * self.zz_scale * gain * float(np.dot(self.w_pair[l, e_idx, 2], z))
                    phi_zz = float(np.clip(phi_zz, -self._pair_clip, self._pair_clip))
                    if abs(phi_zz) > self.prune_tol:
                        qml.IsingZZ(phi=phi_zz, wires=(int(i), int(j)))

        # feature map constructs unitary only; no return value needed
        return None
