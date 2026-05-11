import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, gcd, sqrt, floor


class CompositeDriftDualAxisSlidingPackTriMixFeatureMap(BaseFeatureMap):
    """Composite‑Drift Dual‑Axis SlidingPack TriMix (No‑Dup, Δ‑Cycle)
    with Spectral Prefiltering, Calibration & Diagnostics.

    Implements a deterministic, width-agnostic quantum feature map. It applies:
    - Blockwise spectral prefiltering (complementary X/Y bases)
    - No-dup upload mapping across layers
    - TriMix A→H→B→H→C→H per block with sliding/brickwork entanglers
    - Deterministic Δ-cycle offset sets and low-discrepancy permutations
    - Angle attenuation, clamping, and light deterministic calibration

    Args:
        n_qubits (int): number of qubits
        n_features (int, optional): input feature count (default 80)
        layers_x (int | None, optional): X-pass layer count; default ceil(n_features/n_qubits)
        layers_y (int | None, optional): Y-pass layer count; default ceil(n_features/n_qubits)
        gamma0 (float, optional): base two-qubit entangler scale (default pi/8)
        theta0 (float, optional): brickwork XY base angle (default pi/9)
        lambda_att (float, optional): depth attenuation factor per layer (default 0.93)
        chi0 (float, optional): per-wire phase drift factor (default 0.19)
        epsilon (float, optional): micro-dither strength for embedding (default 0.10)
        delta_c (float, optional): small RX wrapper scale for C-layers (default 0.10)
        phi_max (float, optional): max two-qubit angle clamp (default pi/3)
        window (int | None, optional): sliding-pack window width W; default uses all qubits
    """

    def __init__(
        self,
        n_qubits: int,
        n_features: int = 80,
        layers_x: int | None = None,
        layers_y: int | None = None,
        gamma0: float = np.pi / 8,
        theta0: float = np.pi / 9,
        lambda_att: float = 0.93,
        chi0: float = 0.19,
        epsilon: float = 0.10,
        delta_c: float = 0.10,
        phi_max: float = np.pi / 3,
        window: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = int(n_features)
        self.layers_x: int = int(ceil(self.n_features / max(1, self.n_qubits))) if layers_x is None else int(layers_x)
        self.layers_y: int = int(ceil(self.n_features / max(1, self.n_qubits))) if layers_y is None else int(layers_y)
        self.gamma0: float = float(gamma0)
        self.theta0: float = float(theta0)
        self.lambda_att: float = float(lambda_att)
        self.chi0: float = float(chi0)
        self.epsilon: float = float(epsilon)
        self.delta_c: float = float(delta_c)
        self.phi_max: float = float(phi_max)
        # window equals the logical pack width; default use all qubits for portability
        self.W: int = int(self.n_qubits if window is None else max(1, min(self.n_qubits, int(window))))

        # constants
        self._phi = (1.0 + np.sqrt(5.0)) / 2.0  # golden ratio
        self._prime_list = [97, 127, 193, 257, 401]
        # primitive roots for selected primes (deterministic table)
        self._primitive_roots = {97: 5, 127: 3, 193: 5, 257: 3, 401: 3}

        # pick prime p0 and primitive root r
        self.p0 = self._select_prime(self.n_features, self.n_qubits)
        self.r_primitive = self._primitive_roots[self.p0]

        # sliding increment nu chosen from low-discrepancy style set, coprime with Q
        self.nu = self._select_nu(self.n_qubits)
        # local permutation from first W elements of van der Corput sequence
        self.pi_local = self._vdc_permutation(self.W)

        # Δ-set construction with coprimality to W
        self.delta_set = self._build_delta_set(self.W)

        # spectral prefilters for X and Y passes (W = Q here). Orthonormal + positive envelope
        self.Tx, self.Wspec_x = self._build_prefilter(self.W, pass_kind="X")
        self.Ty, self.Wspec_y = self._build_prefilter(self.W, pass_kind="Y")

        # light deterministic calibration to keep angles well-conditioned
        self._calibrate_angles()

        # diagnostics specification (can be queried externally if needed)
        self.spec = {
            "p0": self.p0,
            "r": self.r_primitive,
            "nu": self.nu,
            "pi_local": self.pi_local,
            "delta_set": tuple(self.delta_set),
            "Tx_shape": tuple(self.Tx.shape),
            "Ty_shape": tuple(self.Ty.shape),
            "Wspec_x_mean": float(np.mean(self.Wspec_x)),
            "Wspec_y_mean": float(np.mean(self.Wspec_y)),
            "gamma0": float(self.gamma0),
            "phi_max": float(self.phi_max),
        }

    # ---------------------- helpers: deterministic primitives ----------------------
    def _select_prime(self, F: int, Q: int) -> int:
        thr = max(F, Q) + 5
        for p in self._prime_list:
            if p > thr:
                return p
        return self._prime_list[-1]

    def _select_nu(self, Q: int) -> int:
        candidates = [1, 3, 7, 11, 13, 17, 19, 23]
        for v in candidates:
            if gcd(v, max(1, Q)) == 1:
                return v
        return 1

    def _vdc_permutation(self, W: int) -> list[int]:
        # van der Corput base-2 ordering for indices 0..W-1
        def vdc(i: int) -> float:
            x, denom = 0.0, 1.0
            n = i
            while n:
                denom *= 2.0
                x += (n & 1) / denom
                n >>= 1
            return x

        vals = [(i, vdc(i)) for i in range(W)]
        vals.sort(key=lambda t: t[1])
        return [i for i, _ in vals]

    def _is_pow2(self, n: int) -> bool:
        return (n & (n - 1) == 0) and n > 0

    def _hadamard_matrix(self, n: int) -> np.ndarray:
        # normalized Walsh-Hadamard for n power of two
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H / np.sqrt(n)

    def _dct2_matrix(self, n: int) -> np.ndarray:
        # Orthonormal DCT-II
        mat = np.zeros((n, n), dtype=float)
        factor0 = 1.0 / np.sqrt(n)
        factor = np.sqrt(2.0 / n)
        for k in range(n):
            for t in range(n):
                val = np.cos(np.pi * (t + 0.5) * k / n)
                mat[k, t] = (factor0 if k == 0 else factor) * val
        return mat

    def _build_prefilter(self, B: int, pass_kind: str) -> tuple[np.ndarray, np.ndarray]:
        a = 0.18
        sigma = max(1.0, B / 5.0)
        center = (B - 1) / 2.0

        # base transform
        if pass_kind == "X":
            T = self._dct2_matrix(B)
            shift = 0
        else:  # Y pass
            if self._is_pow2(B):
                T = self._hadamard_matrix(B)
            else:
                T = self._dct2_matrix(B)
            shift = int(ceil(B / self._phi))

        # spectral envelope
        j = np.arange(B)
        gauss = np.exp(-((j - center) ** 2) / (2.0 * sigma * sigma))
        Wspec = 1.0 + a * gauss
        if pass_kind == "Y":
            Wspec = np.roll(Wspec, shift)

        # variance preservation: scale envelope to unit RMS
        scale = np.sqrt(np.mean(Wspec**2))
        Wspec = Wspec / (scale if scale > 0 else 1.0)

        return T, Wspec

    def _legendre_sign(self, f: int) -> int:
        # Deterministic ±1 via Legendre symbol with respect to small prime (p0)
        # Map feature index to 1..p0-1
        p = self.p0
        a = (f % p) or 1
        val = pow(a, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _frac(self, x: float) -> float:
        return x - np.floor(x)

    def _alpha_beta(self, f: int, pass_kind: str) -> tuple[float, float]:
        # Per-feature scales
        if pass_kind == "X":
            alpha = (np.pi / 2.0) * (0.8 + 0.4 * self._frac(f * np.sqrt(2.0)))
            beta = np.pi * (0.8 + 0.4 * self._frac(f * np.sqrt(3.0)))
        else:
            alpha = (np.pi / np.sqrt(2.0)) * (0.8 + 0.4 * self._frac(f * np.sqrt(5.0)))
            beta = (np.pi / np.sqrt(3.0)) * (0.8 + 0.4 * self._frac(f * np.sqrt(7.0)))
        return float(alpha), float(beta)

    def _build_delta_set(self, W: int) -> list[int]:
        base = [1, int(ceil(W / self._phi)), int(ceil(W / np.pi))]
        out = []
        for d in base:
            di = max(1, d)
            while gcd(di, max(1, W)) != 1:
                di += 1
            out.append(di % W if W > 0 else 1)
        return out

    def _offset_set(self, ell: int, family: str) -> list[int]:
        # Deterministic composite bidirectional Δ-cycle
        W = self.W
        if W <= 1:
            return []
        kcap = 3 if W >= 8 else 2
        seeds = [1, 2, 3] if family == "A" else [1, 3, 5]
        out = []
        p0 = self.p0
        r = self.r_primitive
        # additive component
        d = self.delta_set[(ell - 1) % len(self.delta_set)]
        pow_pos = pow(r, ell % (p0 - 1), p0)
        pow_neg = pow(r, (p0 - 1 - (ell % (p0 - 1))) % (p0 - 1), p0)
        for base in seeds:
            for mult in (pow_pos, pow_neg):
                m = (mult * base) % p0
                for add_sgn in (+1, -1):
                    a = (m + add_sgn * ell * d) % p0
                    s = int(a % W)
                    if s != 0 and s not in out:
                        out.append(s)
                    if len(out) >= kcap:
                        return out
        # ensure not empty; fallback offsets
        if not out:
            out = [1] if W > 1 else []
        return out

    def _eta_norm(self, offsets: list[int]) -> float:
        if not offsets:
            return 1.0
        bvals = [1.0 / (1.0 + float(s)) for s in offsets]
        meanb = float(np.mean(bvals)) if bvals else 1.0
        eta = 1.0 / (meanb if meanb > 1e-9 else 1.0)
        return float(np.clip(eta, 0.9, 1.2))

    def _calibrate_angles(self) -> None:
        # Deterministic, light proxy calibration without data/measurements.
        # Keep typical two-qubit angles well below clamp.
        Q = self.n_qubits
        W = self.W
        # approximate maximum class factor
        max_offsets = self._offset_set(1, "C")
        eta = self._eta_norm(max_offsets)
        if not max_offsets:
            return
        bmax = eta * (1.0 / (1.0 + float(min(max_offsets))))
        # worst-case ZZ angle at layer 1
        phi_est = 2.0 * self.gamma0 * bmax * (1.0 + self.delta_c)
        it = 0
        while abs(phi_est) > 0.85 * self.phi_max and it < 4:
            self.gamma0 *= 0.85
            self.phi_max *= 0.95
            phi_est = 2.0 * self.gamma0 * bmax * (1.0 + self.delta_c)
            it += 1
        # keep a lower bound on gamma0
        self.gamma0 = max(self.gamma0, np.pi / 16.0)

    # ---------------------- main circuit construction ----------------------
    def _pack_wires(self, ell: int) -> list[int]:
        # Sliding offset and deterministic local permutation
        Q = self.n_qubits
        if self.W >= Q:
            # pack covers all qubits: rotate then permute
            o = (self.nu * ell) % Q
            rotated = [(o + i) % Q for i in range(Q)]
            return [rotated[j] for j in self.pi_local[:Q]]
        else:
            o = (self.nu * ell) % Q
            base = [((o + i) % Q) for i in range(self.W)]
            return [base[j] for j in self.pi_local]

    def _apply_scrambler(self, wire: int, parity_key: int) -> None:
        # alternate S and T deterministically
        if parity_key % 2 == 0:
            qml.S(wires=wire)
        else:
            # T may not exist on some backends; fallback to S if unavailable
            if hasattr(qml, "T"):
                qml.T(wires=wire)
            else:
                qml.S(wires=wire)

    def _embed_block(self, x_block: np.ndarray, pack: list[int], ell: int, pass_kind: str) -> None:
        Q = self.n_qubits
        # spectral prefilter
        if pass_kind == "X":
            x_hat = self.Tx @ x_block
            x_tilde = self.Wspec_x * x_hat
        else:
            x_hat = self.Ty @ x_block
            x_tilde = self.Wspec_y * x_hat

        # per-wire uploads with micro-dither and scramblers
        for j in range(Q):
            f_idx = j  # local index within this block
            # map to global feature index handled outside when building x_block
            x_enc = float(x_tilde[j])
            sZ = self._legendre_sign(f_idx)
            sR = self._legendre_sign(f_idx + 1)
            alpha, beta = self._alpha_beta(f_idx, pass_kind)
            w = pack[j]
            qml.RZ(phi=beta * (1.0 + self.epsilon * sZ) * x_enc, wires=w)
            if pass_kind == "X":
                qml.RX(phi=alpha * (1.0 + self.epsilon * sR) * x_enc, wires=w)
            else:
                qml.RY(phi=alpha * (1.0 + self.epsilon * sR) * x_enc, wires=w)
            self._apply_scrambler(wire=w, parity_key=j + ell)

    def _layer_A(self, pack: list[int], ell: int) -> None:
        offs = self._offset_set(ell, "A")
        Q = self.n_qubits
        for s in offs:
            for j in range(Q):
                w1, w2 = pack[j], pack[(j + s) % Q]
                qml.CZ(wires=[w1, w2])

    def _layer_B(self, pack: list[int], ell: int) -> None:
        Q = self.n_qubits
        k_eff = max(1, len(self._offset_set(ell, "A")))
        s_k = sqrt(k_eff / max(1, Q))
        theta = self.theta0 * (self.lambda_att ** (ell - 1)) * s_k
        # add light per-wire phase drift U_chi
        for j in range(Q):
            w = pack[j]
            qml.RZ(phi=(2.0 * np.pi * self.chi0 * self._frac(j / self._phi)), wires=w)
        # brickwork: alternate XX/YY
        for j in range(0, Q - 1, 2):
            qml.IsingXX(phi=theta, wires=[pack[j], pack[j + 1]])
        for j in range(1, Q - 1, 2):
            qml.IsingYY(phi=theta, wires=[pack[j], pack[j + 1]])

    def _layer_C(self, pack: list[int], ell: int) -> None:
        Q = self.n_qubits
        offs = self._offset_set(ell, "C")
        if not offs:
            return
        eta = self._eta_norm(offs)
        # small RX wrappers
        for j in range(Q):
            qml.RX(phi=self.delta_c, wires=pack[j])
        for s in offs:
            bcls = eta * (1.0 / (1.0 + float(s)))
            hmod = np.sin(2.0 * np.pi * (s + ell) / self._phi)
            if ell % 2 == 0:
                angle = 2.0 * self.gamma0 * bcls * (1.0 + self.delta_c * hmod)
                angle = float(np.clip(angle, -self.phi_max, self.phi_max))
                for j in range(Q):
                    qml.IsingZZ(phi=angle, wires=[pack[j], pack[(j + s) % Q]])
            else:
                angle = (2.0 * self.gamma0 / self._phi) * bcls * (1.0 + self.delta_c * hmod)
                angle = float(np.clip(angle, -self.phi_max, self.phi_max))
                for j in range(Q):
                    qml.IsingXX(phi=angle, wires=[pack[j], pack[(j + s) % Q]])
        for j in range(Q):
            qml.RX(phi=self.delta_c, wires=pack[j])

    def _apply_triple_H(self) -> None:
        # helper to apply H on all qubits
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data, PCA-compressed to 80 dims in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare and pad/truncate x to n_features
        F = self.n_features
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < F:
            pad = np.zeros(F, dtype=float)
            pad[: x.size] = x
            x = pad
        elif x.size > F:
            x = x[:F]

        Q = self.n_qubits
        # process two passes sequentially
        for pass_kind, L in (("X", self.layers_x), ("Y", self.layers_y)):
            for ell in range(1, L + 1):
                # build packed wires
                pack = self._pack_wires(ell)
                # build this layer's feature block (no-dup within pass)
                start = (ell - 1) * Q
                end = start + Q
                if start >= F:
                    x_block = np.zeros(Q, dtype=float)
                else:
                    slice_block = x[start:end] if end <= F else np.pad(x[start:F], (0, end - F))
                    x_block = slice_block.astype(float)

                # upload (with spectral prefilter)
                self._embed_block(x_block=x_block, pack=pack, ell=ell, pass_kind=pass_kind)

                # TriMix: A → H → B → H → C → H
                self._layer_A(pack=pack, ell=ell)
                self._apply_triple_H()
                self._layer_B(pack=pack, ell=ell)
                self._apply_triple_H()
                self._layer_C(pack=pack, ell=ell)
                self._apply_triple_H()
