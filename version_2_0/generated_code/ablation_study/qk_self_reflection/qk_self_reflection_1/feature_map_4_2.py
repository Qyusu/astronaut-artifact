import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Tuple
import pennylane as qml


class PaleyConjugatedTriMixLiteFeatureMap(BaseFeatureMap):
    """Paley‑Conjugated TriMix‑Lite (Edge‑Colored ZZ, Chirped Uploads, Conservative XY) — Refined v2.

    Non-trainable, strictly linear-in-x upload map with TriMix schedule:
      U_emb → U_A (CZ) → H^{⊗Q} → U_B (XY brickwork) → H^{⊗Q} → U_C^{ZZ} (edge‑colored, RX‑conjugated) → H^{⊗Q}

    Conservative defaults target stable kernels on noiseless simulators (Q=10 typical).

    Args:
        n_qubits (int): number of qubits.
        mode (str, optional): 'conservative' (default) or 'balanced'. Controls θ0/γ0/λ presets.
    """

    def __init__(self, n_qubits: int, mode: str = "conservative") -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.mode: str = mode if mode in ("conservative", "balanced") else "conservative"

        # Fixed structural constants (non-trainable, do not expose in __init__)
        self._m: int = 4  # Paley projection alternation modulus
        self._a0: int = 0  # wire affine map w(j) = (a0 + a1*j) mod Q
        self._a1: int = 1
        self._p_color: int = 257  # edge-coloring prime for C-layer band split
        self._p_z: int = 97      # Legendre micro-dither for Z angles
        self._p_r: int = 89      # Legendre micro-dither for A in {X,Y}
        self._epsilon: float = 0.10  # micro-dither amplitude

        # irrational constants
        self._phi: float = (1.0 + math.sqrt(5.0)) / 2.0
        self._sqrt2: float = math.sqrt(2.0)
        self._sqrt3: float = math.sqrt(3.0)

        # per-feature base scales (fixed)
        self._alpha_bar_X: float = math.pi / 2.0
        self._beta_bar_X: float = math.pi
        self._alpha_bar_Y: float = math.pi / self._sqrt2
        self._beta_bar_Y: float = math.pi / self._sqrt3

        # conjugation phases χ_j = χ0 · 2π · frac(j/φ)
        self._chi0: float = 0.18
        self._chi_per_wire: List[float] = [
            self._chi0 * 2.0 * math.pi * self._frac(j / self._phi) for j in range(self.n_qubits)
        ]

        # mixer strengths and attenuations (presets)
        if self.mode == "balanced":
            self._theta0: float = math.pi / 10.0
            self._gamma0: float = math.pi / 9.0
            self._lambda_xy: float = 0.90
            self._lambda_zz: float = 0.90
        else:  # conservative (default)
            self._theta0 = math.pi / 11.0
            self._gamma0 = math.pi / 10.0
            self._lambda_xy = 0.92
            self._lambda_zz = 0.92

        # chirp amplitudes δ_P (fixed)
        self._delta_x: float = 0.10
        self._delta_y: float = 0.09

        # per-block CZ/ZZ step degrees (conservative)
        if self.n_qubits >= 8:
            self._kA_per_block: int = 3
            self._kC_per_block: int = 3
        else:
            self._kA_per_block = 2
            self._kC_per_block = 2

    # -------------------------------------------------
    # Utilities
    # -------------------------------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        a_mod = a % p
        if a_mod == 0:
            return 1
        ls = pow(a_mod, (p - 1) // 2, p)
        return 1 if ls == 1 else -1

    @staticmethod
    def _is_prime(k: int) -> bool:
        if k < 2:
            return False
        if k % 2 == 0:
            return k == 2
        r = int(math.sqrt(k))
        for d in range(3, r + 1, 2):
            if k % d == 0:
                return False
        return True

    def _next_prime_1mod4_atleast(self, n: int) -> int:
        p = max(5, n + 1)
        while True:
            if (p % 4 == 1) and self._is_prime(p):
                return p
            p += 1

    @staticmethod
    def _coprime_period(L: int) -> int:
        # smallest integer > L/3 coprime to L
        t = max(2, int(math.floor(L / 3)) + 1)
        while math.gcd(t, max(1, L)) != 1:
            t += 1
        return t

    @staticmethod
    def _unique_pairs_for_offset(Q: int, s: int) -> List[Tuple[int, int]]:
        pairs = set()
        for j in range(Q):
            k = (j + s) % Q
            if j == k:
                continue
            a, b = (j, k) if j < k else (k, j)
            pairs.add((a, b))
        return sorted(list(pairs))

    def _wire_map(self, j: int) -> int:
        # affine wire map
        return (self._a0 + self._a1 * j) % self.n_qubits

    def _alpha_beta(self, f: int, pass_id: str) -> Tuple[float, float]:
        # irrational, per-feature multipliers
        c_f = self._frac(f * self._sqrt2)
        d_f = self._frac(f * self._sqrt3)
        e_f = self._frac(f * math.sqrt(5.0))
        g_f = self._frac(f * math.sqrt(7.0))
        if pass_id == "X":
            alpha = self._alpha_bar_X * (0.8 + 0.4 * c_f)
            beta = self._beta_bar_X * (0.8 + 0.4 * d_f)
        else:
            alpha = self._alpha_bar_Y * (0.8 + 0.4 * e_f)
            beta = self._beta_bar_Y * (0.8 + 0.4 * g_f)
        return alpha, beta

    def _phase_S_or_T(self, wire: int, even: bool) -> None:
        phi = (math.pi / 2.0) if even else (math.pi / 4.0)
        qml.PhaseShift(phi=phi, wires=wire)

    def _build_paley_sets(
        self, Q: int, F: int
    ) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], Dict[int, List[int]]]:
        # Choose p0 > F, p0 ≡ 1 (mod 4)
        p0 = self._next_prime_1mod4_atleast(F)
        residues = [s for s in range(1, p0) if self._legendre_symbol(s, p0) == 1]
        nonres = [s for s in range(1, p0) if self._legendre_symbol(s, p0) == -1]

        def project_offsets(seq: List[int]) -> List[int]:
            # Map Paley step to wire-offset via affine map; drop 0, keep unique in order
            seen = set()
            out: List[int] = []
            for s in seq:
                s_q = (self._a0 + self._a1 * s) % Q
                if s_q == 0:
                    continue
                if s_q not in seen:
                    seen.add(s_q)
                    out.append(s_q)
            return out

        res_off = project_offsets(residues)
        nres_off = project_offsets(nonres)

        # Partition across blocks b by index mod m; pick first kA/kC per block
        S_A_by_b: Dict[int, List[int]] = {}
        S_C_plus_by_b: Dict[int, List[int]] = {}
        S_C_minus_by_b: Dict[int, List[int]] = {}
        for b in range(self._m):
            res_b = [s for idx, s in enumerate(res_off) if idx % self._m == b][: self._kA_per_block]
            nres_b = [s for idx, s in enumerate(nres_off) if idx % self._m == b][: self._kC_per_block]
            S_A_by_b[b] = res_b
            # edge coloring by Legendre(s | p_color) with balanced fallback
            plus = [s for s in nres_b if self._legendre_symbol(s, self._p_color) == 1]
            minus = [s for s in nres_b if self._legendre_symbol(s, self._p_color) == -1]
            if abs(len(plus) - len(minus)) > 1:
                alt_plus, alt_minus = [], []
                toggle = True
                for s in nres_b:
                    (alt_plus if toggle else alt_minus).append(s)
                    toggle = not toggle
                plus, minus = alt_plus, alt_minus
            S_C_plus_by_b[b] = plus
            S_C_minus_by_b[b] = minus
        return S_A_by_b, S_C_plus_by_b, S_C_minus_by_b

    def _apply_global_H(self) -> None:
        for w in range(self.n_qubits):
            qml.H(wires=w)

    def _apply_A_mixer(self, S_A: List[int], offset: int) -> None:
        Q = self.n_qubits
        for s in S_A:
            for (j, k) in self._unique_pairs_for_offset(Q, s):
                j_p = (self._wire_map(j) + offset) % Q
                k_p = (self._wire_map(k) + offset) % Q
                qml.CZ(wires=[j_p, k_p])

    def _apply_B_mixer(self, theta: float, offset: int) -> None:
        Q = self.n_qubits
        phi_xy = -2.0 * theta  # qml.IsingXY: exp(i * phi/4 * (XX+YY)) → set phi = -2θ for exp(-i θ/2 ...)
        # even brick
        for j in range(0, Q, 2):
            k = (j + 1) % Q
            j_p = (self._wire_map(j) + offset) % Q
            k_p = (self._wire_map(k) + offset) % Q
            qml.IsingXY(phi=phi_xy, wires=[j_p, k_p])
        # odd brick
        for j in range(1, Q, 2):
            k = (j + 1) % Q
            j_p = (self._wire_map(j) + offset) % Q
            k_p = (self._wire_map(k) + offset) % Q
            qml.IsingXY(phi=phi_xy, wires=[j_p, k_p])

    def _apply_U_chi(self, sign: float, offset: int) -> None:
        for j in range(self.n_qubits):
            w = (self._wire_map(j) + offset) % self.n_qubits
            qml.RX(phi=sign * self._chi_per_wire[j], wires=w)

    def _apply_C_layer(
        self,
        gamma_base: float,
        S_plus: List[int],
        S_minus: List[int],
        active_set: List[bool],
        offset: int,
    ) -> None:
        # Soft-conjugated, edge-colored ZZ entanglers, applied only on active-upload pairs
        Q = self.n_qubits
        gamma1 = gamma_base
        gamma2 = gamma_base / self._sqrt2
        self._apply_U_chi(sign=+1.0, offset=offset)
        for band, gamma in ((S_plus, gamma1), (S_minus, gamma2)):
            for s in band:
                for (j, k) in self._unique_pairs_for_offset(Q, s):
                    if not (active_set[j] and active_set[k]):
                        continue
                    j_p = (self._wire_map(j) + offset) % Q
                    k_p = (self._wire_map(k) + offset) % Q
                    qml.IsingZZ(phi=2.0 * gamma, wires=[j_p, k_p])
        self._apply_U_chi(sign=-1.0, offset=offset)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Paley‑Conjugated TriMix‑Lite feature map.
        The input data is a sample reduced to F features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,), values in [0, 1].
        """
        Q = self.n_qubits
        F = int(x.shape[0])

        # Pass depths
        L_X = (F + Q - 1) // Q
        L_Y = (F + Q - 1) // Q

        # Paley step sets and edge coloring (deterministic)
        S_A_by_b, S_C_plus_by_b, S_C_minus_by_b = self._build_paley_sets(Q=Q, F=F)

        # Chirp periods τ_P
        tau_x = self._coprime_period(L_X)
        tau_y = self._coprime_period(L_Y)

        # Global offset for permutation π_b
        offset = 0
        # Global attenuation step index across both passes
        t_index = 0

        # Helper for attenuated angles per layer
        def layer_params(t: int, k_active: int) -> Tuple[float, float]:
            s_k = math.sqrt(max(1, k_active) / Q)
            theta_l = self._theta0 * (self._lambda_xy ** t) * s_k
            gamma_l = self._gamma0 * (self._lambda_zz ** t) * s_k
            return theta_l, gamma_l

        # iterate passes P in {X, Y}
        for pass_id, L_P, delta_P, tau_P in (
            ("X", L_X, self._delta_x, tau_x),
            ("Y", L_Y, self._delta_y, tau_y),
        ):
            for l in range(1, L_P + 1):
                # block index and sets
                g = l if pass_id == "X" else L_X + l
                b = g % self._m

                # active uploads in this layer
                k_active = max(0, min(Q, F - (l - 1) * Q))
                active_mask = [(j < k_active) for j in range(Q)]

                # chirp r_P(l)
                r_pl = 1.0 + float(delta_P) * math.cos(2.0 * math.pi * l / max(1, tau_P))

                # mixer angles
                theta_l, gamma_l = layer_params(t_index, k_active)

                # U_emb^{(P,l)} strict skip-upload
                for j in range(Q):
                    f = (l - 1) * Q + j
                    if f >= F:
                        continue
                    w = (self._wire_map(j) + offset) % Q
                    sZ = self._legendre_symbol(f, self._p_z)
                    sR = self._legendre_symbol(f, self._p_r)
                    alpha, beta = self._alpha_beta(f, pass_id)
                    rz_angle = r_pl * beta * (1.0 + self._epsilon * sZ) * float(x[f])
                    ra_angle = r_pl * alpha * (1.0 + self._epsilon * sR) * float(x[f])
                    qml.RZ(phi=rz_angle, wires=w)
                    if pass_id == "X":
                        qml.RX(phi=ra_angle, wires=w)
                    else:
                        qml.RY(phi=ra_angle, wires=w)
                    self._phase_S_or_T(wire=w, even=(j % 2 == 0))

                # U_A^{(b)} CZ expander on selected residue offsets
                self._apply_A_mixer(S_A=S_A_by_b.get(b, []), offset=offset)

                # H
                self._apply_global_H()

                # U_B^{(l)} conservative XY brickwork
                self._apply_B_mixer(theta=theta_l, offset=offset)

                # H
                self._apply_global_H()

                # U_C^{ZZ} edge-colored, RX-conjugated; only active pairs entangle
                self._apply_C_layer(
                    gamma_base=gamma_l,
                    S_plus=S_C_plus_by_b.get(b, []),
                    S_minus=S_C_minus_by_b.get(b, []),
                    active_set=active_mask,
                    offset=offset,
                )

                # H
                self._apply_global_H()

                # update permutation offset π_b between blocks
                offset = (offset + b) % Q
                t_index += 1

        # End of feature map (no measurement)
        return None
