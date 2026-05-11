import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from itertools import combinations
import pennylane as qml


class TriMix2Pass3ColorExpander(BaseFeatureMap):
    """TriMix-2Pass-3Color-Expander feature map.

    Structure:
        - Two passes (A, B) with re-uploading to cover all features.
        - Layer block: H^⊗Q -> mixer M_ell -> 3-color ZZ injection (Pass A only) -> axis-staggered single-qubit encodings.
        - Circulant expander edge sets chosen by a small FFT-based spectral heuristic (deterministic).

    Notes:
        - No measurements are performed in this circuit; it defines a feature embedding only.
        - Works for any number of qubits; defaults tuned for Q≈10.

    Args:
        n_qubits (int): number of qubits
        deg_A (int, optional): even degree for expander graph in Pass A (via generator steps). Defaults to 4.
        deg_B (int, optional): even degree for expander graph in Pass B (via generator steps). Defaults to 4.
        gamma_A (float, optional): two-qubit encoding strength in A's 3-color ZZ injections. Defaults to pi/4.
        alpha_A (float, optional): RX encoder coefficient in Pass A. Defaults to pi/2.
        beta_A (float, optional): RZ encoder coefficient in Pass A. Defaults to pi.
        alpha_B (float, optional): RY encoder coefficient in Pass B. Defaults to pi/sqrt(2).
        beta_B (float, optional): RZ encoder coefficient in Pass B. Defaults to pi/sqrt(3).
        epsilon (float, optional): small color-doping factor for RZ encoders. Defaults to 1/16.
        delta0 (float, optional): small ZZ-bias used in A's 3-color injection. Defaults to pi/64.
        use_fft_selection (bool, optional): if True, choose circulant step sets via FFT heuristic; else use defaults. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        deg_A: int = 4,
        deg_B: int = 4,
        gamma_A: float = np.pi / 4,
        alpha_A: float = np.pi / 2,
        beta_A: float = np.pi,
        alpha_B: float = np.pi / np.sqrt(2.0),
        beta_B: float = np.pi / np.sqrt(3.0),
        epsilon: float = 1.0 / 16.0,
        delta0: float = np.pi / 64.0,
        use_fft_selection: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        # degrees must be even (undirected circulant with ±s)
        self.deg_A: int = int(deg_A if deg_A % 2 == 0 and deg_A >= 0 else max(0, deg_A - (deg_A % 2) + 2))
        self.deg_B: int = int(deg_B if deg_B % 2 == 0 and deg_B >= 0 else max(0, deg_B - (deg_B % 2) + 2))
        self.gamma_A: float = float(gamma_A)
        self.alpha_A: float = float(alpha_A)
        self.beta_A: float = float(beta_A)
        self.alpha_B: float = float(alpha_B)
        self.beta_B: float = float(beta_B)
        self.epsilon: float = float(epsilon)
        self.delta0: float = float(delta0)
        self.use_fft_selection: bool = bool(use_fft_selection)

        # Preselect circulant expander step sets based on qubit count (deterministic)
        self.S_A = self._select_generators_fft(W=n_qubits, degree=self.deg_A) if self.use_fft_selection else self._default_steps(n_qubits, self.deg_A)
        self.S_B = self._select_generators_fft(W=n_qubits, degree=self.deg_B) if self.use_fft_selection else self._default_steps(n_qubits, self.deg_B)

    # ---------------------------- Helper routines ---------------------------- #
    def _default_steps(self, W: int, deg: int) -> list:
        # Simple, deterministic defaults with small steps for mixing
        if W <= 2 or deg == 0:
            return []
        s_needed = max(1, deg // 2)
        base_pool = [s for s in range(1, max(2, min(W // 2, 8)) + 1)]
        steps = []
        for s in base_pool:
            if len(steps) >= s_needed:
                break
            if s not in steps:
                steps.append(s)
        return steps

    def _select_generators_fft(self, W: int, degree: int, max_s: int | None = None) -> list:
        # Choose symmetric circulant generator set G of size degree/2 by maximizing
        # spectral gap or algebraic connectivity (fallback) via closed-form eigenvalues.
        if W <= 2 or degree <= 0:
            return []
        s_cnt = max(1, degree // 2)
        limit = min(W // 2, 12) if max_s is None else min(W // 2, int(max_s))
        cand_pool = list(range(1, max(2, limit) + 1))
        best_G = None
        best_score = -1.0
        best_mu2 = -1.0
        two_s_cnt = 2.0 * s_cnt
        # Enumerate small combinations deterministically
        for G in combinations(cand_pool, s_cnt):
            # adjacency eigenvalues: lambda_k = sum_{s in G} 2 cos(2pi k s / W)
            ks = np.arange(W, dtype=float)
            lambdas = np.zeros(W, dtype=float)
            for s in G:
                lambdas += 2.0 * np.cos(2.0 * np.pi * ks * float(s) / float(W))
            lam0 = lambdas[0]
            max_other = float(np.max(np.abs(lambdas[1:]))) if W > 1 else 0.0
            gap = float(lam0 - max_other)
            # Laplacian eigenvalues: mu_k = 2|G|*2 - lambda_k = degree - lambda_k? Careful.
            # Degree of circulant = 2*|G|, so D = 2*|G|. Laplacian L = D - A, mu_k = 2*|G| - lambda_k.
            mu = two_s_cnt - lambdas
            mu2 = float(np.partition(mu, 1)[1]) if W > 1 else 0.0  # second-smallest
            score = gap if gap > 1e-12 else mu2
            if (score > best_score) or (abs(score - best_score) < 1e-12 and mu2 > best_mu2):
                best_score = score
                best_mu2 = mu2
                best_G = list(G)
        if best_G is None:
            return self._default_steps(W, degree)
        return best_G

    def _coprime_multiplier(self, F: int, start_from: int = 2) -> int:
        # Smallest integer >= start_from coprime to F
        if F <= 1:
            return 1
        a = max(1, start_from)
        while math.gcd(a, F) != 1:
            a += 1
        return a

    def _edges_from_steps(self, Q: int, steps: list, shift: int) -> list:
        # Build undirected edge list from circulant steps with per-layer rotational shift
        if Q <= 1 or len(steps) == 0:
            return []
        edges = set()
        for s in steps:
            for j in range(Q):
                u = j
                v = (j + s + shift) % Q
                if u == v:
                    continue
                a, b = (u, v) if u < v else (v, u)
                edges.add((a, b))
        return sorted(edges)

    def _color_of_edge(self, u: int, v: int, ell: int, s: int) -> int:
        # Deterministic tri-color mapping in {0,1,2}
        return int((u + v + ell + s) % 3)

    def _color_sign(self, idx: int) -> float:
        # Map color class {0,1,2} -> {+1, 0, -1}
        return 1.0 if idx % 3 == 0 else (0.0 if idx % 3 == 1 else -1.0)

    # ------------------------------- Main circuit ------------------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,), F typically 80 with values in [0,1].
        """
        Q = int(self.n_qubits)
        F = int(x.shape[0])
        if Q <= 0:
            return

        # Layers per pass and total layers
        Lp = int(np.ceil(F / max(1, Q)))
        L_total = 2 * Lp

        # Affine permutations per pass (deterministic)
        # Pass A: identity permutation
        a_A = 1
        c_A = 0
        # Pass B: nontrivial coprime multiplier and shift
        a_B = self._coprime_multiplier(F, start_from=3)
        c_B = F // 2

        # Iterate layers (1-based indexing in formulas)
        for ell in range(1, L_total + 1):
            # Determine pass and within-pass layer index
            if ell <= Lp:
                # Pass A
                pass_id = 'A'
                ell_p = ell
                steps = self.S_A
            else:
                # Pass B
                pass_id = 'B'
                ell_p = ell - Lp
                steps = self.S_B

            # Global layer pre-mixing: H^{\otimes Q}
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Build per-layer circulant edges with rotational shift
            shift = ell % Q
            edges = self._edges_from_steps(Q=Q, steps=steps, shift=shift)

            # Pass-specific mixer M_ell
            if pass_id == 'A':
                # CZ over expander edges
                for (u, v) in edges:
                    qml.CZ(wires=(u, v))
            else:
                # Pass B: alternate iSWAP (odd ell_p) and ZZ (even ell_p)
                if ell_p % 2 == 1:
                    for (u, v) in edges:
                        qml.ISWAP(wires=(u, v))
                else:
                    for (u, v) in edges:
                        qml.IsingZZ(phi=(np.pi / 2.0), wires=(u, v))

            # Feature index mapping for this layer
            feat_idx = np.empty(Q, dtype=int)
            for j in range(Q):
                base_k = (ell_p - 1) * Q + j
                if pass_id == 'A':
                    k = (a_A * base_k + c_A) % F
                else:
                    k = (a_B * base_k + c_B) % F
                feat_idx[j] = int(k)

            # 3-color ZZ injection (Pass A only) with small bias sigma_{uv,ell}
            if pass_id == 'A' and len(edges) > 0 and self.gamma_A != 0.0:
                delta_l = self.delta0 * ((-1.0) ** float(ell))
                for (u, v) in edges:
                    # color assignment depends on (u,v,ell,s). We approximate s by |v-u| (mod Q) representative.
                    step_abs = (v - u) % Q
                    step_abs = step_abs if step_abs <= Q // 2 else Q - step_abs
                    color = self._color_of_edge(u=u, v=v, ell=ell, s=step_abs)

                    xu = float(x[feat_idx[u]])
                    xv = float(x[feat_idx[v]])
                    if color == 0:
                        comb = xu + xv
                    elif color == 1:
                        comb = xu - xv
                    else:
                        comb = xv - xu

                    # Small, deterministic sign pattern for sigma
                    parity = ((u + v + ell) % 2 == 0)
                    sigma = (-delta_l if parity else delta_l)
                    theta = float(self.gamma_A * comb + sigma)

                    if color == 0:
                        # red: plain ZZ
                        qml.IsingZZ(phi=theta, wires=(u, v))
                    elif color == 1:
                        # blue: H on v to realize ZX-style injection via conjugation
                        qml.Hadamard(wires=v)
                        qml.IsingZZ(phi=theta, wires=(u, v))
                        qml.Hadamard(wires=v)
                    else:
                        # green: H on u
                        qml.Hadamard(wires=u)
                        qml.IsingZZ(phi=theta, wires=(u, v))
                        qml.Hadamard(wires=u)

            # Axis-staggered single-qubit encoders E_ell(x)
            for j in range(Q):
                xj = float(x[feat_idx[j]])
                if pass_id == 'A':
                    # Color-doped RZ scale
                    cz = self._color_sign(idx=(j + ell))
                    rz_scale = (1.0 + self.epsilon * cz)
                    if ell % 2 == 1:
                        qml.RX(phi=(self.alpha_A * xj), wires=j)
                        qml.RZ(phi=(self.beta_A * rz_scale * xj), wires=j)
                    else:
                        qml.RZ(phi=(self.beta_A * rz_scale * xj), wires=j)
                        qml.RX(phi=(self.alpha_A * xj), wires=j)
                else:
                    # Pass B: RY + RZ with a shifted color doping
                    czp = self._color_sign(idx=(j + ell + 1))
                    rz_scale_b = (1.0 + self.epsilon * czp)
                    if ell_p % 2 == 1:
                        qml.RY(phi=(self.alpha_B * xj), wires=j)
                        qml.RZ(phi=(self.beta_B * rz_scale_b * xj), wires=j)
                    else:
                        qml.RZ(phi=(self.beta_B * rz_scale_b * xj), wires=j)
                        qml.RY(phi=(self.alpha_B * xj), wires=j)

        # No return; this method defines the circuit only.
