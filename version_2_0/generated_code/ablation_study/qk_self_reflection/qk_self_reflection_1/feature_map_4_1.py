import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Dict, List, Tuple


class DualAxisPaleyTriMixFeatureMap(BaseFeatureMap):
    """Dual-Axis Paley-Conjugated TriMix feature map (Final Refinement).

    Implements TriMix schedule A → H → B → H → C → H with:
      - Chirped linear uploads with strict skip-upload semantics
      - Paley residue/non-residue expanders (edge-colored C-layers)
      - Degree-capped entanglement and cumulative entangling cap
      - Alternating ZZ/XX C-layers with soft RX-conjugation

    Args:
        n_qubits (int): number of qubits
        mode (str, optional): 'standard' or 'conservative'. Defaults to 'standard'.
        d_max (int, optional): per-qubit max degree cap for S_C. Defaults to 3 if Q>=8 else 2.
        lambda_xy (float, optional): attenuation for XY brickwork angles. Defaults to 0.92.
        lambda_zz (float, optional): attenuation for ZZ/XX angles. Defaults to 0.92.
        chi0 (float, optional): base RX-conjugation scale. Defaults to 0.20 (standard) / 0.18 (conservative).
        theta0 (float, optional): base XY brickwork angle. Defaults to pi/12 (standard) / pi/14 (conservative).
        gamma_cap (float, optional): cumulative entangling cap Γ_max. Defaults to pi/2 (standard) / pi/3 (conservative).
        epsilon (float, optional): Legendre micro-dither amplitude. Defaults to 0.10.
        delta_x (float, optional): chirp amplitude for X-pass. Defaults to 0.10.
        delta_y (float, optional): chirp amplitude for Y-pass. Defaults to 0.08.
        k_a (int, optional): CZ mixer offsets per block from residues. Defaults to 2 (standard) / 1 (conservative).
        p_z (int, optional): prime for Z-dither Legendre signs. Defaults to 97.
        p_r (int, optional): prime for R-dither Legendre signs. Defaults to 89.
        p_color (int, optional): coloring prime for C-layer band split. Defaults to 257.
        m (int, optional): block modulus for Paley partition. Defaults to 3.
    """

    def __init__(
        self,
        n_qubits: int,
        mode: str = "standard",
        d_max: int | None = None,
        lambda_xy: float = 0.92,
        lambda_zz: float = 0.92,
        chi0: float | None = None,
        theta0: float | None = None,
        gamma_cap: float | None = None,
        epsilon: float = 0.10,
        delta_x: float = 0.10,
        delta_y: float = 0.08,
        k_a: int | None = None,
        p_z: int = 97,
        p_r: int = 89,
        p_color: int = 257,
        m: int = 3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.mode: str = mode if mode in ("standard", "conservative") else "standard"
        # degree cap
        if d_max is None:
            self.d_max: int = 3 if n_qubits >= 8 else 2
        else:
            self.d_max = int(max(1, d_max))
        # attenuations
        self.lambda_xy: float = float(lambda_xy)
        self.lambda_zz: float = float(lambda_zz)
        # mode-dependent defaults
        if self.mode == "conservative":
            self.chi0: float = 0.18 if chi0 is None else float(chi0)
            self.theta0: float = math.pi / 14.0 if theta0 is None else float(theta0)
            self.gamma_cap: float = math.pi / 3.0 if gamma_cap is None else float(gamma_cap)
            self.k_a: int = 1 if k_a is None else int(max(0, k_a))
        else:
            self.chi0 = 0.20 if chi0 is None else float(chi0)
            self.theta0 = math.pi / 12.0 if theta0 is None else float(theta0)
            self.gamma_cap = math.pi / 2.0 if gamma_cap is None else float(gamma_cap)
            self.k_a = 2 if k_a is None else int(max(0, k_a))
        # chirp & micro-dither
        self.epsilon: float = float(epsilon)
        self.delta_x: float = float(delta_x)
        self.delta_y: float = float(delta_y)
        # primes
        self.p_z: int = int(p_z)
        self.p_r: int = int(p_r)
        self.p_color: int = int(p_color)
        # Paley block modulus
        self.m: int = int(max(1, m))
        # constants
        self._phi: float = (1.0 + math.sqrt(5.0)) / 2.0  # golden ratio
        self._sqrt2: float = math.sqrt(2.0)
        self._sqrt3: float = math.sqrt(3.0)
        self._sqrt5: float = math.sqrt(5.0)
        self._sqrt7: float = math.sqrt(7.0)
        # fixed base scales (per idea)
        self._alpha_bar_X: float = math.pi / 2.0
        self._beta_bar_X: float = math.pi
        self._alpha_bar_Y: float = math.pi / self._sqrt2
        self._beta_bar_Y: float = math.pi / self._sqrt3
        # precompute RX-conjugation phases per wire (static in a device run)
        self._chi_per_wire: List[float] = [
            self.chi0 * 2.0 * math.pi * self._frac(j / self._phi) for j in range(self.n_qubits)
        ]

    # ==============================
    # Helpers
    # ==============================
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        # Return +1 for residues, -1 for non-residues; treat multiples of p as +1 to stay in {±1}
        a_mod = a % p
        if a_mod == 0:
            return 1
        ls = pow(a_mod, (p - 1) // 2, p)
        return 1 if ls == 1 else -1

    @staticmethod
    def _next_prime_1mod4(n: int) -> int:
        def is_prime(k: int) -> bool:
            if k < 2:
                return False
            if k % 2 == 0:
                return k == 2
            r = int(math.sqrt(k))
            for d in range(3, r + 1, 2):
                if k % d == 0:
                    return False
            return True

        p = max(5, n)
        while True:
            if p % 4 == 1 and is_prime(p):
                return p
            p += 1

    @staticmethod
    def _coprime_period(L: int) -> int:
        # choose a small period coprime with L
        candidates = [5, 7, 9, 11, 13, 17]
        for c in candidates:
            if math.gcd(c, max(1, L)) == 1:
                return c
        return 19

    @staticmethod
    def _unique_pairs_for_offset(Q: int, s: int) -> List[Tuple[int, int]]:
        # Build unique undirected pairs (j, (j+s) % Q)
        pairs = set()
        for j in range(Q):
            k = (j + s) % Q
            if j == k:
                continue
            a, b = (j, k) if j < k else (k, j)
            pairs.add((a, b))
        return sorted(list(pairs))

    def _paley_partitions(self, Q: int) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], float]:
        # Build residue and non-residue based offsets and per-block splits.
        p = self._next_prime_1mod4(Q + 1)
        residues = [s for s in range(1, p) if self._legendre_symbol(s, p) == 1]
        nonresidues = [s for s in range(1, p) if self._legendre_symbol(s, p) == -1]
        # Map to offsets mod Q, remove 0 and duplicates preserving order
        def map_offsets(seq: List[int]) -> List[int]:
            seen = set()
            out = []
            for s in seq:
                s_mod = s % Q
                if s_mod == 0:
                    continue
                if s_mod not in seen:
                    seen.add(s_mod)
                    out.append(s_mod)
            return out

        res_off = map_offsets(residues)
        nres_off = map_offsets(nonresidues)

        # per-block partition using index mod m
        S_A_by_b: Dict[int, List[int]] = {}
        S_C_by_b: Dict[int, List[int]] = {}
        for b in range(self.m):
            res_idx_b = [s for idx, s in enumerate(res_off) if idx % self.m == b]
            nres_idx_b = [s for idx, s in enumerate(nres_off) if idx % self.m == b]
            # A-mixer: take first k_a residues
            S_A_by_b[b] = res_idx_b[: self.k_a] if self.k_a > 0 else []
            # C-layer: truncate to degree cap
            S_C_by_b[b] = nres_idx_b[: self.d_max]

        # edge-color S_C into two bands with balanced fallback
        S_C_plus_by_b: Dict[int, List[int]] = {}
        S_C_minus_by_b: Dict[int, List[int]] = {}
        for b in range(self.m):
            S = S_C_by_b[b]
            plus = [s for s in S if self._legendre_symbol(s, self.p_color) == 1]
            minus = [s for s in S if self._legendre_symbol(s, self.p_color) == -1]
            # balanced fallback if imbalance beyond 1
            if abs(len(plus) - len(minus)) > 1:
                alt_plus, alt_minus = [], []
                toggle = True
                for s in S:
                    if toggle:
                        alt_plus.append(s)
                    else:
                        alt_minus.append(s)
                    toggle = not toggle
                plus, minus = alt_plus, alt_minus
            S_C_plus_by_b[b] = plus
            S_C_minus_by_b[b] = minus

        # average degree after truncation
        d_bar = sum(len(S_C_by_b[b]) for b in range(self.m)) / max(1, self.m)
        return S_A_by_b, {b: S_C_plus_by_b[b] + S_C_minus_by_b[b] for b in range(self.m)}, d_bar

    def _paley_colored(self, Q: int) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], Dict[int, List[int]], float]:
        # returns S_A_by_b, S_C_plus_by_b, S_C_minus_by_b, d_bar
        p = self._next_prime_1mod4(Q + 1)
        residues = [s for s in range(1, p) if self._legendre_symbol(s, p) == 1]
        nonresidues = [s for s in range(1, p) if self._legendre_symbol(s, p) == -1]

        def map_offsets(seq: List[int]) -> List[int]:
            seen = set()
            out = []
            for s in seq:
                s_mod = s % Q
                if s_mod == 0:
                    continue
                if s_mod not in seen:
                    seen.add(s_mod)
                    out.append(s_mod)
            return out

        res_off = map_offsets(residues)
        nres_off = map_offsets(nonresidues)

        S_A_by_b: Dict[int, List[int]] = {}
        S_C_plus_by_b: Dict[int, List[int]] = {}
        S_C_minus_by_b: Dict[int, List[int]] = {}
        S_C_raw_len = 0
        for b in range(self.m):
            res_idx_b = [s for idx, s in enumerate(res_off) if idx % self.m == b]
            nres_idx_b = [s for idx, s in enumerate(nres_off) if idx % self.m == b]
            S_A_by_b[b] = res_idx_b[: self.k_a] if self.k_a > 0 else []
            S_C_b = nres_idx_b[: self.d_max]
            S_C_raw_len += len(S_C_b)
            plus = [s for s in S_C_b if self._legendre_symbol(s, self.p_color) == 1]
            minus = [s for s in S_C_b if self._legendre_symbol(s, self.p_color) == -1]
            if abs(len(plus) - len(minus)) > 1:
                alt_plus, alt_minus = [], []
                toggle = True
                for s in S_C_b:
                    if toggle:
                        alt_plus.append(s)
                    else:
                        alt_minus.append(s)
                    toggle = not toggle
                plus, minus = alt_plus, alt_minus
            S_C_plus_by_b[b] = plus
            S_C_minus_by_b[b] = minus
        d_bar = S_C_raw_len / max(1, self.m)
        return S_A_by_b, S_C_plus_by_b, S_C_minus_by_b, d_bar

    def _apply_global_H(self) -> None:
        for w in range(self.n_qubits):
            qml.H(wires=w)

    def _apply_phase_S_or_T(self, wire: int, even: bool) -> None:
        phi = (math.pi / 2.0) if even else (math.pi / 4.0)
        qml.PhaseShift(phi=phi, wires=wire)

    def _apply_A_mixer(self, S_A: List[int], offset: int) -> None:
        Q = self.n_qubits
        for s in S_A:
            for (j, k) in self._unique_pairs_for_offset(Q, s):
                j_p = (j + offset) % Q
                k_p = (k + offset) % Q
                qml.CZ(wires=[j_p, k_p])

    def _apply_B_mixer(self, theta: float, offset: int) -> None:
        Q = self.n_qubits
        # even brick
        for j in range(0, Q, 2):
            k = (j + 1) % Q
            j_p = (j + offset) % Q
            k_p = (k + offset) % Q
            qml.IsingXX(phi=theta, wires=[j_p, k_p])
            qml.IsingYY(phi=theta, wires=[j_p, k_p])
        # odd brick
        for j in range(1, Q, 2):
            k = (j + 1) % Q
            j_p = (j + offset) % Q
            k_p = (k + offset) % Q
            qml.IsingXX(phi=theta, wires=[j_p, k_p])
            qml.IsingYY(phi=theta, wires=[j_p, k_p])

    def _apply_U_chi(self, sign: float, offset: int) -> None:
        # sign = +1 for U_χ, -1 for U_χ†
        for j in range(self.n_qubits):
            w = (j + offset) % self.n_qubits
            qml.RX(phi=sign * self._chi_per_wire[j], wires=w)

    def _apply_C_layer(
        self,
        layer_type: str,
        gamma_base: float,
        S_plus: List[int],
        S_minus: List[int],
        offset: int,
    ) -> None:
        Q = self.n_qubits
        if layer_type == "ZZ":
            gamma1 = gamma_base
            gamma2 = gamma_base / self._sqrt2
            self._apply_U_chi(sign=+1.0, offset=offset)
            for s in S_plus:
                for (j, k) in self._unique_pairs_for_offset(Q, s):
                    j_p = (j + offset) % Q
                    k_p = (k + offset) % Q
                    qml.IsingZZ(phi=2.0 * gamma1, wires=[j_p, k_p])
            for s in S_minus:
                for (j, k) in self._unique_pairs_for_offset(Q, s):
                    j_p = (j + offset) % Q
                    k_p = (k + offset) % Q
                    qml.IsingZZ(phi=2.0 * gamma2, wires=[j_p, k_p])
            self._apply_U_chi(sign=-1.0, offset=offset)
        else:  # XX via H⊗Q sandwich
            gamma1 = gamma_base / self._phi
            gamma2 = gamma1 / self._sqrt2
            self._apply_U_chi(sign=+1.0, offset=offset)
            self._apply_global_H()
            for s in S_plus:
                for (j, k) in self._unique_pairs_for_offset(Q, s):
                    j_p = (j + offset) % Q
                    k_p = (k + offset) % Q
                    qml.IsingZZ(phi=2.0 * gamma1, wires=[j_p, k_p])
            for s in S_minus:
                for (j, k) in self._unique_pairs_for_offset(Q, s):
                    j_p = (j + offset) % Q
                    k_p = (k + offset) % Q
                    qml.IsingZZ(phi=2.0 * gamma2, wires=[j_p, k_p])
            self._apply_global_H()
            self._apply_U_chi(sign=-1.0, offset=offset)

    def _alpha_beta(self, f: int, P: str) -> Tuple[float, float]:
        # per-feature multipliers with irrational degeneracy breakers
        c_f = self._frac(f * self._sqrt2)
        d_f = self._frac(f * self._sqrt3)
        e_f = self._frac(f * self._sqrt5)
        g_f = self._frac(f * self._sqrt7)
        if P == "X":
            alpha = self._alpha_bar_X * (0.8 + 0.4 * c_f)
            beta = self._beta_bar_X * (0.8 + 0.4 * d_f)
        else:
            alpha = self._alpha_bar_Y * (0.8 + 0.4 * e_f)
            beta = self._beta_bar_Y * (0.8 + 0.4 * g_f)
        return alpha, beta

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Dual-Axis Paley-Conjugated TriMix feature map.
        The input data is a sample of MNIST image data reduced to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,), values in [0,1].
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        # Pass depths
        L_X = (F + Q - 1) // Q
        L_Y = (F + Q - 1) // Q
        L_total = L_X + L_Y

        # Build Paley partitions with edge coloring and degree capping
        S_A_by_b, S_C_plus_by_b, S_C_minus_by_b, d_bar = self._paley_colored(Q)
        d_eff = max(1, min(int(round(d_bar)), self.d_max))

        # Active uploads per layer across the global schedule (X then Y)
        k_list: List[int] = []
        for l in range(1, L_X + 1):
            k = max(0, min(Q, F - (l - 1) * Q))
            k_list.append(k)
        for l in range(1, L_Y + 1):
            k = max(0, min(Q, F - (l - 1) * Q))
            k_list.append(k)
        s_list = [math.sqrt(max(1, k) / Q) for k in k_list]
        sum_att = 0.0
        for t in range(L_total):
            sum_att += (self.lambda_zz ** t) * s_list[t]
        gamma0_initial = self.gamma_cap / (d_eff * max(1e-12, sum_att))
        gamma0 = min(math.pi / 4.0, gamma0_initial)

        # chirp periods
        tau_x = self._coprime_period(L_X)
        tau_y = self._coprime_period(L_Y)

        # execution state
        offset = 0  # affine permutation offset π_b accumulated across blocks
        t_index = 0  # global layer index

        # schedule helper
        def layer_params(t: int, k_act: int) -> Tuple[float, float]:
            s_k = math.sqrt(max(1, k_act) / Q)
            theta_l = self.theta0 * (self.lambda_xy ** t) * s_k
            gamma_l = gamma0 * (self.lambda_zz ** t) * s_k
            return theta_l, gamma_l

        # Embedding + TriMix blocks
        for pass_id, L_P, delta_P, tau_P in (
            ("X", L_X, self.delta_x, tau_x),
            ("Y", L_Y, self.delta_y, tau_y),
        ):
            for l in range(1, L_P + 1):
                # global indices for block selectors
                g = l if pass_id == "X" else L_X + l
                b = g % self.m
                c_type = "ZZ" if (g % 2 == 0) else "XX"

                # embedding chirp for this layer
                r_pl = 1.0 + float(delta_P) * math.cos(2.0 * math.pi * l / max(1, tau_P))

                # angles for mixers (attenuated by t-index and active count)
                theta_l, gamma_l = layer_params(t_index, k_list[t_index])

                # U_emb^{(P,l)} strict skip-upload
                for j in range(Q):
                    f = (l - 1) * Q + j
                    if f >= F:
                        continue
                    w = (j + offset) % Q
                    sZ = self._legendre_symbol(f, self.p_z)
                    sR = self._legendre_symbol(f, self.p_r)
                    alpha, beta = self._alpha_beta(f, pass_id)
                    rz_angle = r_pl * beta * (1.0 + self.epsilon * sZ) * float(x[f])
                    ra_angle = r_pl * alpha * (1.0 + self.epsilon * sR) * float(x[f])
                    qml.RZ(phi=rz_angle, wires=w)
                    if pass_id == "X":
                        qml.RX(phi=ra_angle, wires=w)
                    else:
                        qml.RY(phi=ra_angle, wires=w)
                    # S/T on even/odd j among uploaded wires
                    self._apply_phase_S_or_T(wire=w, even=(j % 2 == 0))

                # U_A^{(b)} CZ mixers from residues
                self._apply_A_mixer(S_A=S_A_by_b.get(b, []), offset=offset)

                # H
                self._apply_global_H()

                # U_B^{(l)} XY brickwork
                self._apply_B_mixer(theta=theta_l, offset=offset)

                # H
                self._apply_global_H()

                # U_C^{(c)} ZZ/XX with edge coloring and RX conjugation
                self._apply_C_layer(
                    layer_type=c_type,
                    gamma_base=gamma_l,
                    S_plus=S_C_plus_by_b.get(b, []),
                    S_minus=S_C_minus_by_b.get(b, []),
                    offset=offset,
                )

                # H
                self._apply_global_H()

                # update permutation offset (π_b applied between blocks)
                offset = (offset + b) % Q
                t_index += 1

        # end feature map (no measurement)
        return None
