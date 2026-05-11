import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml
import math


class TriMix2CHEarlyDeltaCycleFeatureMap(BaseFeatureMap):
    """TriMix-2CH-Early Δ-Cycle feature map.

    Implements the TriMix scaffolding with two passes (X and Y), linear single-qubit
    embeddings, deterministic two-local mixers (A, B, C), pass-specific sliding pack,
    affine intra-window permutations, depth attenuation, phase clamps, and a spectral
    prefilter with envelope.
    """

    def __init__(
        self,
        n_qubits: int,
        Q: Optional[int] = None,
        k_offsets_A: int = 2,
        k_offsets_C: int = 2,
        use_dct_prefilter: bool = True,
        eta_env: float = 0.10,
        lambda_att: float = 0.93,
        theta0: float = float(np.pi / 9.0),
        gamma0: float = float(np.pi / 8.0),
        early_frac: float = 0.25,
        eps_dither: float = 0.10,
        eps_dither_early: float = 0.06,
        delta_c: float = 0.10,
        chi0: float = 0.19,
    ) -> None:
        """Initialize the TriMix2CHEarlyDeltaCycle feature map class.

        Args:
            n_qubits (int): number of qubits
            Q (Optional[int], optional): logical upload capacity per layer/pass (window base width). Defaults to n_qubits.
            k_offsets_A (int, optional): number of CZ offset classes in A-mixer. Defaults to 2.
            k_offsets_C (int, optional): number of Ising offset classes in C-layer. Defaults to 2.
            use_dct_prefilter (bool, optional): use DCT-II prefilter if True, else Hadamard. Defaults to True.
            eta_env (float, optional): envelope strength for spectral prefilter. Defaults to 0.10.
            lambda_att (float, optional): depth attenuation factor per layer. Defaults to 0.93.
            theta0 (float, optional): base XY mixer strength. Defaults to pi/9.
            gamma0 (float, optional): base Ising mixer strength. Defaults to pi/8.
            early_frac (float, optional): fraction of early layers for extra single-qubit channel. Defaults to 0.25.
            eps_dither (float, optional): micro-dither magnitude for main channels. Defaults to 0.10.
            eps_dither_early (float, optional): micro-dither magnitude for early channel. Defaults to 0.06.
            delta_c (float, optional): C-layer chirp scale. Defaults to 0.10.
            chi0 (float, optional): small RX wrapper base for C-blocks. Defaults to 0.19.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.Q: int = int(Q) if Q is not None else int(n_qubits)
        self.k_offsets_A: int = int(max(0, k_offsets_A))
        self.k_offsets_C: int = int(max(0, k_offsets_C))
        self.use_dct_prefilter: bool = bool(use_dct_prefilter)
        self.eta_env: float = float(eta_env)
        self.lambda_att: float = float(lambda_att)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.early_frac: float = float(early_frac)
        self.eps_dither: float = float(eps_dither)
        self.eps_dither_early: float = float(eps_dither_early)
        self.delta_c: float = float(delta_c)
        self.chi0: float = float(chi0)

        # Fixed constants (non-essential set in class body)
        self._phi_g: float = (1.0 + math.sqrt(5.0)) / 2.0
        self._phi_max_Z: float = 0.9
        self._phi_max_X: float = 0.9 / self._phi_g
        self._sign_prime_main: int = 97  # for Legendre/Jacobi-like sign pattern
        self._sign_prime_early: int = 131

        # Pass-specific sliding steps ν_X, ν_Y co-prime to Q and distinct
        self._nu_X, self._nu_Y = self._pick_coprime_steps(self.Q)

        # Δ-set for composite drift (elements co-prime to W will be rechecked per layer)
        self._delta_base: List[int] = [1, 3, 5]

    # ----------------------- Helper utilities -----------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _coprime(self, a: int, b: int) -> bool:
        return self._gcd(a, b) == 1

    def _pick_coprime_steps(self, Q: int) -> Tuple[int, int]:
        """Pick two distinct steps coprime with Q for sliding packs."""
        candidates = [1, 2, 3, 5, 7, 9, 11]
        steps = [c for c in candidates if self._coprime(c, Q)]
        if not steps:
            return 1, 1
        if len(steps) == 1:
            return steps[0], steps[0]
        return steps[0], steps[1]

    def _units_mod(self, W: int) -> List[int]:
        return [u for u in range(1, max(2, W)) if self._coprime(u, W)]

    def _legendre_sign(self, f: int, p: int) -> int:
        # s = 1 if f is quadratic residue mod p (excluding 0), else -1
        f_mod = f % p
        if f_mod == 0:
            return 1
        # Euler's criterion
        s = pow(f_mod, (p - 1) // 2, p)
        return 1 if s == 1 else -1

    def _frac(self, v: float) -> float:
        return v - math.floor(v)

    def _prefilter_env(self, x_slice: np.ndarray) -> np.ndarray:
        W = int(x_slice.shape[0])
        if W == 0:
            return x_slice
        # Envelope diag(1 + eta * g_k) with g_k in [0,1]
        g = np.linspace(0.0, 1.0, W, dtype=float)
        env = 1.0 + self.eta_env * g
        z = x_slice.astype(float) * env
        if W == 1:
            return z
        if self.use_dct_prefilter:
            # Orthonormal DCT-II matrix
            k = np.arange(W)[:, None]
            n = np.arange(W)[None, :]
            M = np.sqrt(2.0 / W) * np.cos(np.pi / W * (n + 0.5) * k)
            M[0, :] = 1.0 / np.sqrt(W)
            return M @ z
        else:
            # Hadamard_W (Sylvester style only for power of 2). For general W, use a real orthonormal random-like but deterministic map.
            # Here, fallback to normalized Walsh-Hadamard if W is power of 2, else use identity (still linear/invertible with env>0).
            if (W & (W - 1)) == 0:
                # Fast Hadamard transform (iterative); implement via matrix for simplicity and determinism
                H = np.array([[1.0]])
                m = 1
                while m < W:
                    H = np.block([[H, H], [H, -H]])
                    m *= 2
                H = H / math.sqrt(W)
                return H @ z
            else:
                return z

    def _embedding_scales(self, f: int, pass_char: str) -> Tuple[float, float, float, float]:
        # Return (alpha_main, beta_main, alpha_early, eps_sign)
        # alpha/beta per pass from design, with micro-dither via sign pattern
        if pass_char == 'X':
            alpha = (np.pi / 2.0) * (0.8 + 0.4 * self._frac(f * math.sqrt(2.0)))
            beta = (np.pi) * (0.8 + 0.4 * self._frac(f * math.sqrt(3.0)))
            alpha_early = 0.25 * np.pi / math.sqrt(6.0)
        else:  # 'Y'
            alpha = (np.pi / math.sqrt(2.0)) * (0.8 + 0.4 * self._frac(f * math.sqrt(5.0)))
            beta = (np.pi / math.sqrt(3.0)) * (0.8 + 0.4 * self._frac(f * math.sqrt(7.0)))
            alpha_early = 0.25 * np.pi / math.sqrt(5.0)
        return float(alpha), float(beta), float(alpha_early), float(self.eps_dither)

    def _delta_set_for_W(self, W: int) -> List[int]:
        # Ensure deltas are coprime with W
        ds = []
        for d in self._delta_base:
            if self._coprime(d, W):
                ds.append(d)
        if not ds:
            ds = [1]
        return ds

    def _arith_offsets(self, W: int, ell: int, k: int, base_step: int) -> List[int]:
        """Deterministic low-discrepancy arithmetic offsets with bidirectional drift and Δ-cycle."""
        if W <= 1 or k <= 0:
            return []
        # pick step coprime to W
        s = base_step
        if not self._coprime(s, W):
            # find the smallest coprime replacement
            for c in range(1, W):
                if self._coprime(c, W):
                    s = c
                    break
        deltas = self._delta_set_for_W(W)
        delta = deltas[ell % len(deltas)]
        # seeds (1..W-1)
        seeds = list(range(1, W))
        out = []
        seen = set()
        for a in seeds:
            # forward and backward drifts
            cand1 = (a + ell * s + ell * delta) % W
            cand2 = (a - ell * s - ell * delta) % W
            for o in (cand1, cand2):
                if o % W != 0 and o not in seen:
                    seen.add(o)
                    out.append(int(o))
                    if len(out) >= k:
                        return out
        # ensure distinct nonzero; pad if needed by scanning remaining offsets
        for o in range(1, W):
            if o not in seen:
                out.append(o)
                if len(out) >= k:
                    break
        return out

    def _b_class(self, s: int) -> float:
        # edge class via quadratic residue symbol mod fixed prime
        p = 97
        if s % p == 0:
            return 1.0
        val = pow(s % p, (p - 1) // 2, p)
        return 1.0 if val == 1 else (1.0 / math.sqrt(2.0))

    def _chirp(self, s: int, ell: int) -> float:
        return 2.0 * self._frac(s * math.sqrt(2.0) + ell * math.sqrt(3.0)) - 1.0

    def _apply_H(self, wires_map: List[int]) -> None:
        for w in wires_map:
            qml.H(wires=w)

    def _apply_A_mixer(self, wires_map: List[int], offsets: List[int]) -> None:
        W = len(wires_map)
        if W < 2:
            return
        for s in offsets:
            for j in range(W):
                a = wires_map[j]
                b = wires_map[(j + s) % W]
                if a == b:
                    continue
                qml.CZ(wires=(a, b))

    def _apply_B_mixer(self, wires_map: List[int], theta: float, ell: int) -> None:
        W = len(wires_map)
        if W < 2 or abs(theta) < 1e-12:
            return
        # XY brickwork, alternate pairing parity and step
        step = 1 if (ell % 2 == 0) else 2
        if not self._coprime(step, W) and W > 2:
            step = 1
        # even pairs
        for start in [0, 1]:
            for j in range(start, W, 2):
                a = wires_map[j]
                b = wires_map[(j + step) % W]
                if a == b:
                    continue
                qml.IsingXY(phi=theta, wires=(a, b))

    def _apply_C_layer(self, wires_map: List[int], offsets: List[int], gamma: float, ell: int) -> None:
        W = len(wires_map)
        if W < 2 or abs(gamma) < 1e-12:
            return
        # C-block RX wrappers
        for j_local, w in enumerate(wires_map):
            chi = self.chi0 * 2.0 * np.pi * self._frac(j_local / self._phi_g)
            if abs(chi) > 1e-12:
                qml.RX(phi=chi, wires=w)
        # axis alternation: even ell -> ZZ, odd ell -> XX
        is_even = (ell % 2 == 0)
        for s in offsets:
            bcls = self._b_class(s)
            h = self._chirp(s, ell)
            if is_even:
                base_phi = 2.0 * gamma * bcls * (1.0 + self.delta_c * h)
                phi = math.copysign(min(abs(base_phi), self._phi_max_Z), base_phi)
                for j in range(W):
                    a = wires_map[j]
                    b = wires_map[(j + s) % W]
                    if a == b:
                        continue
                    qml.IsingZZ(phi=phi, wires=(a, b))
            else:
                base_phi = (2.0 * gamma / self._phi_g) * bcls * (1.0 + self.delta_c * h)
                phi = math.copysign(min(abs(base_phi), self._phi_max_X), base_phi)
                for j in range(W):
                    a = wires_map[j]
                    b = wires_map[(j + s) % W]
                    if a == b:
                        continue
                    qml.IsingXX(phi=phi, wires=(a, b))

    def _pack_permutation(self, W: int, ell: int, pass_char: str) -> Tuple[List[int], int]:
        # sliding pack offset in physical register of size Q_pack = n_qubits
        Q_pack = self.n_qubits
        nu = self._nu_X if pass_char == 'X' else self._nu_Y
        o_pack = (nu * ell) % Q_pack
        # intra-window affine permutation σ(t) = a t + b mod W
        units = self._units_mod(W)
        if not units:
            perm = list(range(W))
        else:
            idx = (ell + (0 if pass_char == 'X' else 1)) % len(units)
            a = units[idx]
            b = (ell * (1 if pass_char == 'X' else 2)) % W
            perm = [int((a * t + b) % W) for t in range(W)]
        return perm, o_pack

    # ----------------------- Main feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure 1D numpy array
        x = np.asarray(x, dtype=float).ravel()
        F = int(x.shape[0])
        if F == 0:
            return

        # Base window width per layer
        W_base = max(1, min(self.Q, self.n_qubits))

        # Per-pass layer counts
        L_X = int(math.ceil(F / W_base))
        L_Y = int(math.ceil(F / W_base))

        def run_pass(pass_char: str, Lp: int) -> None:
            for ell in range(Lp):
                # Active slice indices [base .. base+W_active)
                base_idx = ell * W_base
                if base_idx >= F:
                    break
                W_active = min(W_base, F - base_idx)
                idxs = np.arange(base_idx, base_idx + W_active, dtype=int)
                x_slice = x[idxs]

                # Prefilter + envelope
                y = self._prefilter_env(x_slice)

                # Pack and permutation
                perm, o_pack = self._pack_permutation(W_active, ell, pass_char)
                # Build physical wire map for permuted logical positions
                wires_map = [int((o_pack + perm[t]) % self.n_qubits) for t in range(W_active)]

                # Single-qubit embeddings (skip-upload, linear angles)
                # Early extra channel condition
                early_cut = int(math.ceil(self.early_frac * Lp))
                is_early = (ell < early_cut)
                for t_local, f_global in enumerate(idxs.tolist()):
                    w = wires_map[t_local]
                    y_f = float(y[perm[t_local]])
                    alpha, beta, alpha_early, _ = self._embedding_scales(f_global, pass_char)
                    # micro-dither signs
                    s_main_z = self._legendre_sign(f_global + 1, self._sign_prime_main)
                    s_main_r = self._legendre_sign(f_global + 17, self._sign_prime_main)
                    s_early = self._legendre_sign(f_global + 7, self._sign_prime_early)
                    dz = 1.0 + self.eps_dither * s_main_z
                    dr = 1.0 + self.eps_dither * s_main_r
                    de = 1.0 + self.eps_dither_early * s_early

                    # P = X: RZ -> RX; early add RY
                    # P = Y: RZ -> RY; early add RX
                    qml.RZ(phi=beta * y_f * dz, wires=w)
                    if pass_char == 'X':
                        qml.RX(phi=alpha * y_f * dr, wires=w)
                        if is_early:
                            qml.RY(phi=alpha_early * y_f * de, wires=w)
                    else:  # 'Y'
                        qml.RY(phi=alpha * y_f * dr, wires=w)
                        if is_early:
                            qml.RX(phi=alpha_early * y_f * de, wires=w)

                # TriMix block: U_A -> H -> U_B -> H -> U_C -> H
                # A-mixer offsets
                offs_A = self._arith_offsets(W_active, ell=ell + 1, k=self.k_offsets_A, base_step=1 if pass_char == 'X' else 2)
                # B-mixer strength with attenuation and adaptivity s(k)=sqrt(k/W)
                k_ell = W_active
                s_adapt = math.sqrt(k_ell / float(W_active)) if W_active > 0 else 1.0
                theta_ell = self.theta0 * (self.lambda_att ** (ell)) * s_adapt
                gamma_ell = self.gamma0 * (self.lambda_att ** (ell)) * s_adapt
                # C-layer offsets
                offs_C = self._arith_offsets(W_active, ell=ell + 1, k=self.k_offsets_C, base_step=3 if pass_char == 'X' else 5)

                # U_A
                self._apply_A_mixer(wires_map=wires_map, offsets=offs_A)
                # H
                self._apply_H(wires_map)
                # U_B
                self._apply_B_mixer(wires_map=wires_map, theta=theta_ell, ell=ell)
                # H
                self._apply_H(wires_map)
                # U_C (with wrappers and clamps)
                self._apply_C_layer(wires_map=wires_map, offsets=offs_C, gamma=gamma_ell, ell=ell)
                # H
                self._apply_H(wires_map)

        # Execute passes in order X then Y
        run_pass('X', L_X)
        run_pass('Y', L_Y)
