import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict
import math


class EchoTriMixWaleckiFeatureMap(BaseFeatureMap):
    """Echo-TriMix with Walecki matchings (deterministic, device-agnostic).

    Two upload passes (X then Y), subspace packing of active wires, Walecki
    perfect matchings, echoed XY mixer, CZ/ZZ mixers, Hadamard basis alternation,
    Legendre micro-dither and S/T scramblers. Angles are linear in x.

    Args:
        n_qubits (int): number of qubits
        alpha_x (float, optional): RX scale for X-pass. Defaults to np.pi/2.
        beta_x (float, optional): RZ scale for X-pass. Defaults to np.pi.
        alpha_y (float, optional): RY scale for Y-pass. Defaults to np.pi/np.sqrt(2).
        beta_y (float, optional): RZ scale for Y-pass. Defaults to np.pi/np.sqrt(3).
        epsilon (float, optional): Legendre micro-dither amplitude. Defaults to 0.125.
        eta (float, optional): input normalization scale x -> eta * x. Defaults to 1.0.
        xy_theta (float, optional): XY brick angle theta in exp(-i theta (XX+YY)). Defaults to np.pi/8.
        zz_theta (float, optional): ZZ generator angle in exp(-i zz_theta Z Z). Defaults to np.pi/4.
        delta_a (int, optional): linear coefficient a in Δ_t = (a t + b) mod T. Defaults to 3.
        delta_b (int, optional): offset b in Δ_t = (a t + b) mod T. Defaults to 1.
        echo_phase_scale (float, optional): scale for echoed RZ phases. Defaults to 1.0.
    """

    def __init__(
        self,
        n_qubits: int,
        alpha_x: float = float(np.pi / 2.0),
        beta_x: float = float(np.pi),
        alpha_y: float = float(np.pi / np.sqrt(2.0)),
        beta_y: float = float(np.pi / np.sqrt(3.0)),
        epsilon: float = 0.125,
        eta: float = 1.0,
        xy_theta: float = float(np.pi / 8.0),
        zz_theta: float = float(np.pi / 4.0),
        delta_a: int = 3,
        delta_b: int = 1,
        echo_phase_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Encoding scales
        self.alpha_x: float = float(alpha_x)
        self.beta_x: float = float(beta_x)
        self.alpha_y: float = float(alpha_y)
        self.beta_y: float = float(beta_y)
        self.epsilon: float = float(epsilon)
        self.eta: float = float(eta)

        # Mixer strengths
        self.xy_theta: float = float(xy_theta)  # XY brick theta
        # IsingZZ(phi) implements exp(-i phi/2 Z⊗Z), so phi = 2 * zz_theta
        self.zz_phi: float = float(2.0 * zz_theta)

        # Deterministic offset sequence parameters
        self.delta_a: int = int(delta_a)
        self.delta_b: int = int(delta_b)
        self.echo_phase_scale: float = float(echo_phase_scale)

        # Fixed primes for Legendre micro-dither
        self.PZ: int = 227
        self.PR: int = 229

        # Precompute echoed RZ base phases phi_j = 2π q_j / Q using a multiplicative residue permutation
        self.phi_base: List[float] = self._compute_phi_base(Q=self.n_qubits)

    # ---------------------- helpers (deterministic building blocks) ----------------------
    def _legendre(self, a: int, p: int) -> int:
        a_mod = a % p
        if a_mod == 0:
            return 1
        val = pow(a_mod, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _bit_reversal_order(self, n: int) -> List[int]:
        if n <= 1:
            return list(range(n))
        m = int(math.ceil(math.log2(n)))
        def revbits(x: int, bits: int) -> int:
            r = 0
            for _ in range(bits):
                r = (r << 1) | (x & 1)
                x >>= 1
            return r
        order: List[int] = []
        i = 0
        limit = 1 << m
        while len(order) < n and i < limit:
            r = revbits(i, m)
            if r < n:
                order.append(r)
            i += 1
        # Fallback to ascending if something odd happened
        if len(order) < n:
            order = list(range(n))
        return order

    def _walecki_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        # Round-robin (Walecki) 1-factorization
        if n < 2:
            return [[]]
        dummy = None
        if n % 2 == 1:
            n2 = n + 1
            dummy = n
        else:
            n2 = n
        arr = list(range(n2))  # 0..n2-1 (dummy == n if odd)
        T = n2 - 1
        matchings: List[List[Tuple[int, int]]] = []
        for _t in range(T):
            pairs: List[Tuple[int, int]] = []
            for i in range(n2 // 2):
                a = arr[i]
                b = arr[n2 - 1 - i]
                if dummy is not None and (a == dummy or b == dummy):
                    continue
                if a != b:
                    pairs.append((a, b) if a < b else (b, a))
            matchings.append(pairs)
            # rotate keeping first fixed: [x0, x1, x2, ..., x_{n-2}, x_{n-1}] -> [x0, x_{n-1}, x1, x2, ..., x_{n-2}]
            arr = [arr[0]] + [arr[-1]] + arr[1:-1]
        return matchings

    def _compute_phi_base(self, Q: int) -> List[float]:
        if Q <= 0:
            return []
        # choose multiplier r co-prime to Q, prefer small with good dispersion
        for r in [3, 5, 7, 11, 13, 17, 19, 23]:
            if math.gcd(r, Q) == 1:
                mult = r
                break
        else:
            mult = 1
        q_seq = [((mult * j) % Q) for j in range(Q)]
        return [2.0 * np.pi * q / float(Q) for q in q_seq]

    def _active_pack_maps(self, active_wires: List[int], Q: int) -> Tuple[Dict[int, int], Dict[int, int]]:
        # pack_map: packed_index -> physical wire; inv_pack_map: physical -> packed
        k = len(active_wires)
        asc_active = sorted(active_wires)
        order = self._bit_reversal_order(k)
        packed_active = [asc_active[o] for o in order]
        inactive = [w for w in range(Q) if w not in asc_active]
        pack_map: Dict[int, int] = {}
        inv_pack_map: Dict[int, int] = {}
        # active block first
        for p_idx, phys in enumerate(packed_active):
            pack_map[p_idx] = phys
            inv_pack_map[phys] = p_idx
        # remaining positions filled with inactive wires
        for offset, phys in enumerate(inactive):
            p_idx = k + offset
            pack_map[p_idx] = phys
            inv_pack_map[phys] = p_idx
        return pack_map, inv_pack_map

    def _delta_for_T(self, t_index: int, T: int) -> int:
        if T <= 0:
            return 0
        # choose a co-prime 'a' relative to T deterministically near self.delta_a
        candidates = [self.delta_a, 2, 3, 5, 7, 11]
        a = None
        for cand in candidates:
            if math.gcd(cand, T) == 1:
                a = cand
                break
        if a is None:
            a = 1
        b = self.delta_b % T
        return (a * (t_index % T) + b) % T

    def _apply_all_h(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    # ---------------------- mixers ----------------------
    def _apply_A_mixer(self, pairs: List[Tuple[int, int]], pack_map: Dict[int, int]) -> None:
        for (i, j) in pairs:
            a = pack_map.get(i, None)
            b = pack_map.get(j, None)
            if a is None or b is None:
                continue
            if a == b:
                continue
            qml.CZ(wires=[a, b])

    def _apply_B_echo(self, pairs: List[Tuple[int, int]], pack_map: Dict[int, int], inv_pack_map: Dict[int, int], t_index: int) -> None:
        # forward XY bricks on matching pairs
        phi_xy = 2.0 * self.xy_theta  # IsingXX/YY phi such that exp(-i theta XX) = IsingXX(phi=2theta)
        for (i, j) in pairs:
            a = pack_map.get(i, None)
            b = pack_map.get(j, None)
            if a is None or b is None:
                continue
            if a == b:
                continue
            qml.IsingXX(phi=phi_xy, wires=[a, b])
            qml.IsingYY(phi=phi_xy, wires=[a, b])
        # echoed single-qubit Z phases (remapped via packed index; include t-dependence)
        Q = self.n_qubits
        if Q > 0:
            for phys in range(Q):
                p_idx = inv_pack_map.get(phys, phys)
                base = self.phi_base[(p_idx + (t_index % Q)) % Q]
                qml.RZ(phi=self.echo_phase_scale * base, wires=phys)
        # inverse XY bricks
        for (i, j) in pairs:
            a = pack_map.get(i, None)
            b = pack_map.get(j, None)
            if a is None or b is None:
                continue
            if a == b:
                continue
            qml.IsingYY(phi=-phi_xy, wires=[a, b])
            qml.IsingXX(phi=-phi_xy, wires=[a, b])

    def _apply_C_mixer(self, pairs: List[Tuple[int, int]], pack_map: Dict[int, int]) -> None:
        for (i, j) in pairs:
            a = pack_map.get(i, None)
            b = pack_map.get(j, None)
            if a is None or b is None:
                continue
            if a == b:
                continue
            qml.IsingZZ(phi=self.zz_phi, wires=[a, b])

    # ---------------------- main API ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the Echo-TriMix Walecki feature map circuit.

        The input data is a sample decomposed into features; angles are linear in x.

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        x = np.asarray(x).ravel()
        F = int(len(x))
        Q = self.n_qubits
        if Q <= 0:
            return

        # number of upload layers per pass
        L = int(math.ceil(F / Q)) if F > 0 else 1

        t_global = 0  # global schedule index across blocks

        def upload_and_mix(pass_type: str, layer: int, t_idx: int) -> int:
            # Upload (linear, micro-dither, S/T scrambler)
            active: List[int] = []
            for j in range(Q):
                f = layer * Q + j
                if f < F:
                    x_scaled = self.eta * float(x[f])
                    sR = self._legendre(a=f, p=self.PR)
                    sZ = self._legendre(a=f, p=self.PZ)
                    if pass_type == 'X':
                        qml.RX(phi=self.alpha_x * (1.0 + self.epsilon * sR) * x_scaled, wires=j)
                        qml.RZ(phi=self.beta_x * (1.0 + self.epsilon * sZ) * x_scaled, wires=j)
                    else:
                        qml.RY(phi=self.alpha_y * (1.0 + self.epsilon * sR) * x_scaled, wires=j)
                        qml.RZ(phi=self.beta_y * (1.0 + self.epsilon * sZ) * x_scaled, wires=j)
                    # S/T scrambler only on uploaded wires
                    if (j % 2) == 0:
                        qml.S(wires=j)
                    else:
                        qml.T(wires=j)
                    active.append(j)
            # If no active wires, skip mixers but still maintain schedule index
            k = len(active)
            if k < 2:
                return t_idx + 1

            # Subspace packing (conceptual relabeling via index maps)
            pack_map, inv_pack_map = self._active_pack_maps(active_wires=active, Q=Q)

            # Build Walecki matchings on active block size k
            matchings = self._walecki_matchings(n=k)
            T = max(1, len(matchings))
            t_mod = t_idx % T
            pairs_A = matchings[t_mod]
            # Δ_t offset for C-mixer
            delta_t = self._delta_for_T(t_index=t_mod, T=T)
            pairs_C = matchings[(t_mod + delta_t) % T]

            # Mixers with H basis alternation: A -> H -> B_echo -> H -> C -> H
            self._apply_A_mixer(pairs=pairs_A, pack_map=pack_map)
            self._apply_all_h()
            self._apply_B_echo(pairs=pairs_A, pack_map=pack_map, inv_pack_map=inv_pack_map, t_index=t_mod)
            self._apply_all_h()
            self._apply_C_mixer(pairs=pairs_C, pack_map=pack_map)
            self._apply_all_h()

            return t_idx + 1

        # Pass X
        for l in range(L):
            t_global = upload_and_mix(pass_type='X', layer=l, t_idx=t_global)
        # Pass Y
        for l in range(L):
            t_global = upload_and_mix(pass_type='Y', layer=l, t_idx=t_global)
