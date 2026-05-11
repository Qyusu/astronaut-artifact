import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Dict, List, Sequence, Tuple


class Oracle4O_XY3_CmaskFeatureMap(BaseFeatureMap):
    """ORACLE‑4O‑XY3‑Cmask: Pair‑Phased 4‑Orientation, Sector‑Conditioned XY Triple‑Tone, and Sparse Clifford Masks.

    Scales to any number of qubits dynamically. Defaults tuned for n_qubits=10 on a noiseless simulator.
    """

    def __init__(self, n_qubits: int, depth: int = 5, j_scale: float = 1.0, primitive_root: int | None = None,
                 step_r: int | None = None, rho0: int = 0, enable_logical_permutation: bool = True) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            depth (int, optional): number of layers. Defaults to 5.
            j_scale (float, optional): overall scaling for J-coupling strength. Defaults to 1.0.
            primitive_root (int | None, optional): base g for matching Δ_ℓ = g^ℓ (mod n). If None, auto-set. Defaults to None.
            step_r (int | None, optional): stride r for ρ_ℓ update co-prime with n_qubits. If None, auto-set. Defaults to None.
            rho0 (int, optional): initial offset ρ_0. Defaults to 0.
            enable_logical_permutation (bool, optional): apply per-layer logical wire permutation. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.j_scale: float = float(j_scale)
        self.rho0: int = int(rho0) % max(1, n_qubits)
        self.enable_logical_permutation: bool = bool(enable_logical_permutation)

        # choose primitive root / generator (fallback to 3 if not valid)
        if primitive_root is None:
            pr = 3 if math.gcd(3, max(2, n_qubits)) == 1 else 5
        else:
            pr = int(primitive_root)
            if math.gcd(pr, max(2, n_qubits)) != 1:
                pr = 3
        self.primitive_root: int = pr

        # choose co-prime step r for rho progression
        if step_r is None:
            self.step_r: int = self._small_coprime(max(2, n_qubits))
        else:
            rr = int(step_r)
            self.step_r = rr if math.gcd(rr, max(2, n_qubits)) == 1 else self._small_coprime(max(2, n_qubits))

        # fixed constants
        self._x_dim: int = 80
        self._PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
        self._R_CYCLE: Tuple[float, ...] = (
            1.0,
            1.0 / math.sqrt(2.0),
            1.0 / self._PHI,
            1.0 / math.sqrt(3.0),
        )

        # encoder constants
        self._alpha_A: float = math.pi / 2.0
        self._beta_A: float = math.pi
        self._alpha_B: float = math.pi / math.sqrt(2.0)
        self._beta_B: float = math.pi / math.sqrt(3.0)
        self._gamma: float = (math.pi / 6.0) * self.j_scale
        self._epsilon: float = 1.0 / 8.0
        self._eta: float = 1.0 / 12.0
        self._kappa_L: float = 1.0 / 16.0
        self._kappa_F: float = 1.0 / 16.0
        self._kappa_J: float = 1.0 / 20.0
        self._P_L: int = 97
        self._P_F: int = 89
        self._c_chirp: int = 5
        self._a_chirp: int = 7
        self._P_J: int = 149
        self._aJ: int = 3
        self._bJ: int = 7
        self._cJ: int = 11

        # strides and offsets (co-prime with 80)
        self._sA_cycle: Tuple[int, ...] = (7, 11, 13, 17)
        self._sB_cycle: Tuple[int, ...] = (9, 19, 21, 29)
        self._oA_base: int = 31
        self._oB_base: int = 43

        # mixer angles (triple-tone)
        self._xy_tones: Tuple[float, float, float] = (math.pi / 4.0, math.pi / 6.0, math.pi / 5.0)

        # de Bruijn sequence B(2,2)
        self._debruijn_2: Tuple[int, int, int, int] = (0, 0, 1, 1)

        # primes for Legendre dithers
        self._pZ_A: int = 97
        self._pZ_B: int = 101

    # ------------------------- helper utilities -------------------------
    def _small_coprime(self, n: int) -> int:
        for k in (3, 5, 7, 9, 11, 13, 17):
            if math.gcd(k, n) == 1:
                return k
        return 1

    def _hash32(self, *vals: int) -> int:
        h = 2166136261
        for v in vals:
            v = int(v) & 0xFFFFFFFF
            h ^= v + 0x9E3779B9 + ((h << 6) & 0xFFFFFFFF) + (h >> 2)
            h &= 0xFFFFFFFF
        # final avalanche
        h ^= (h >> 16)
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h ^= (h >> 13)
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        h ^= (h >> 16)
        return h

    def _legendre_sign(self, n: int, p: int) -> int:
        n = n % p
        if n == 0:
            return 1
        ls = pow(n, (p - 1) // 2, p)
        return 1 if ls == 1 else -1

    def _lfsr_sign(self, seed: int, step: int) -> int:
        # 32-bit Galois LFSR taps: 32, 22, 2, 1
        reg = (self._hash32(seed, 0xA5A5F00D) | 1) & 0xFFFFFFFF
        for _ in range(max(1, step % 257)):
            lsb = reg & 1
            reg >>= 1
            if lsb:
                reg ^= 0x80200003  # taps poly
        return 1 if (reg & 1) else -1

    def _xy_angle(self, u: int, v: int, ell: int, sector_idx: int | None, in_matching: bool) -> float:
        # Choose among 3 tones via low-correlation hash; if in matching, include sector influence
        base = self._hash32(0xA11C, u, v, ell, sector_idx if sector_idx is not None else 0, 0xC0DE if in_matching else 0)
        tone = base % 3
        return self._xy_tones[tone]

    def _sector_raw(self, ell: int, phi_uv: int) -> str:
        idx = (ell + (phi_uv % 4)) % 4
        # S4 = (ZZ, ZX, XX, ZY)
        return ("ZZ", "ZX", "XX", "ZY")[idx]

    def _sector_correct(self, raw: str, b_uv: int) -> str:
        # minimal corrections approximated per spec
        if raw == "ZZ":
            return "ZZ"
        if raw == "ZX":
            return "ZY"  # flip commuting X -> Y
        if raw == "XX":
            return "XY" if (b_uv & 1) == 0 else "YX"  # flip one X
        if raw == "ZY":
            return "ZY"
        return raw

    def _apply_pauli_exp(self, theta: float, pauli: str, wires: Sequence[int]) -> None:
        # two-qubit only in this map
        if len(pauli) == 2:
            qml.PauliRot(theta=theta, pauli_word=pauli, wires=wires)
        else:
            # fallback (should not occur here)
            qml.MultiRZ(theta=theta, wires=wires)

    def _apply_xy_pair(self, theta: float, wires: Sequence[int]) -> None:
        # XY(theta) ≈ exp(-i theta/2 (XX+YY)) = PauliRot(XX,theta) then PauliRot(YY,theta) (they commute)
        qml.PauliRot(theta=theta, pauli_word="XX", wires=wires)
        qml.PauliRot(theta=theta, pauli_word="YY", wires=wires)

    def _clifford_mask_choice(self, j: int, ell: int) -> Tuple[bool, int]:
        h = self._hash32(0xC1FF0, j, ell)
        in_mask = (h % 3) == 0  # 1/3 subset
        which = (h >> 3) & 3  # 0..3 -> I, H, S, HS
        return in_mask, which

    def _apply_clifford_pre(self, j: int, which: int) -> None:
        if which == 1:
            qml.Hadamard(wires=j)
        elif which == 2:
            qml.S(wires=j)
        elif which == 3:
            qml.Hadamard(wires=j)
            qml.S(wires=j)
        # which==0 -> I

    def _apply_clifford_post(self, j: int, which: int) -> None:
        if which == 1:
            qml.Hadamard(wires=j)
        elif which == 2:
            qml.adjoint(qml.S)(wires=j)
        elif which == 3:
            qml.adjoint(qml.S)(wires=j)
            qml.Hadamard(wires=j)
        # which==0 -> I

    def _logical_permutation(self, logical_wires: List[int], ell: int) -> List[int]:
        n = len(logical_wires)
        if n <= 1:
            return logical_wires
        a = 3 if math.gcd(3, n) == 1 else self._small_coprime(n)
        b = 1
        c = 2
        new_map = [(a * j + b * ell + c) % n for j in range(n)]
        return [logical_wires[idx] for idx in new_map]

    def _matching_pairs(self, n: int, ell: int) -> List[Tuple[int, int]]:
        g = self.primitive_root
        delta = pow(g, ell, n)
        if math.gcd(delta, n) != 1:
            delta = (ell * g + 1) % n or 1
        rho = (self.rho0 + ell * self.step_r) % n
        pairs: List[Tuple[int, int]] = []
        max_k = n // 2
        for k in range(max_k):
            a = (rho + (2 * k) * delta) % n
            b = (rho + (2 * k + 1) * delta) % n
            if a != b:
                pairs.append((a, b))
        return pairs

    def _brickwork_edges(self, n: int, offset: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n < 2:
            return edges
        if offset % 2 == 0:
            # (0,1), (2,3), ...
            for j in range(0, n - 1, 2):
                edges.append((j, j + 1))
        else:
            # (1,2), (3,4), ..., and wrap (n-1,0) if odd n
            for j in range(1, n - 1, 2):
                edges.append((j, j + 1))
            if n % 2 == 0:
                edges.append((n - 1, 0))
        return edges

    def _cz_expander_edges(self, n: int, ell: int, matching: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        # ring neighbors and second-neighbors plus matching -> degree ≈ 3
        E = set()
        for j in range(n):
            a = j
            b = (j + 1) % n
            c = (j + 2) % n
            if a != b:
                E.add(tuple(sorted((a, b))))
            if a != c:
                E.add(tuple(sorted((a, c))))
        for (u, v) in matching:
            E.add(tuple(sorted((u, v))))
        return [(u, v) for (u, v) in E]

    # ------------------------- main circuit -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n <= 0:
            return
        # ensure valid input
        if x is None:
            x = np.zeros(self._x_dim, dtype=float)
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < self._x_dim:
            pad = np.zeros(self._x_dim - x.size, dtype=float)
            x = np.concatenate([x, pad], axis=0)
        elif x.size > self._x_dim:
            x = x[: self._x_dim]

        logical_wires: List[int] = list(range(n))

        # layer loop
        for ell in range(self.depth):
            r_ell = self._R_CYCLE[ell % len(self._R_CYCLE)]

            # feature scheduling
            sA = self._sA_cycle[ell % len(self._sA_cycle)]
            sB = self._sB_cycle[ell % len(self._sB_cycle)]
            oA = (self._oA_base * ell) % self._x_dim
            oB = (self._oB_base * ell) % self._x_dim

            # precompute matching and sector corrections (need before mixers)
            M_ell = self._matching_pairs(n, ell)
            # map to a dict for quick membership
            in_matching: Dict[Tuple[int, int], int] = {}
            for (a, b) in M_ell:
                key = (min(a, b), max(a, b))
                in_matching[key] = 1

            # Sparse Clifford mask choices for this layer
            clifford_choice: Dict[int, Tuple[bool, int]] = {}
            for j in range(n):
                clifford_choice[j] = self._clifford_mask_choice(j, ell)

            # Precompute corrected sectors for matching pairs (in the C_pre frame)
            corrected_sector: Dict[Tuple[int, int], Tuple[str, int]] = {}
            for (u, v) in M_ell:
                phi_uv = self._hash32(0xF4, u, v) % 4
                raw = self._sector_raw(ell, phi_uv)
                b_uv = self._hash32(0xB1, u, v) & 1
                corr = self._sector_correct(raw, b_uv)
                sec_idx = (0 if corr == "ZZ" else 1 if corr == "ZX" else 2 if corr in ("XX", "XY", "YX") else 3)
                corrected_sector[(u, v)] = (corr, sec_idx)

            # Pass A: RZ -> RX uploads
            for j in range(n):
                wire = logical_wires[j]
                fA = (oA + j * sA) % self._x_dim
                xf = float(x[fA])
                # chirps
                chiL = 1.0 + self._kappa_L * math.cos(2.0 * math.pi * self._c_chirp * ell / self._P_L)
                chiF = 1.0 + self._kappa_F * math.cos(2.0 * math.pi * self._a_chirp * fA / self._P_F)
                chi = chiL * chiF
                # dithers
                LZ = self._legendre_sign((ell + 1) * (fA + 1), self._pZ_A)
                MX = self._lfsr_sign(0xACED, ell * 257 + fA)
                # gates
                rz = (self._beta_A + self._epsilon * LZ) * xf
                rx = (self._alpha_A * r_ell * chi + self._epsilon * MX) * xf
                qml.RZ(phi=rz, wires=wire)
                qml.RX(phi=rx, wires=wire)

            # Mixer A
            if ell % 2 == 1:
                # CZ-expander
                edges = self._cz_expander_edges(n, ell, M_ell)
                for (a, b) in edges:
                    qa, qb = logical_wires[a], logical_wires[b]
                    qml.CZ(wires=[qa, qb])
            else:
                # XY brickwork with sector-conditioned triple-tone on matching edges
                edges = self._brickwork_edges(n, offset=ell)
                for (a, b) in edges:
                    qa, qb = logical_wires[a], logical_wires[b]
                    key = (min(a, b), max(a, b))
                    if key in in_matching:
                        # use corrected sector
                        corr, sec_idx = corrected_sector.get((a, b), ("ZZ", 0))
                        theta = self._xy_angle(a, b, ell, sec_idx, True)
                    else:
                        theta = self._xy_angle(a, b, ell, None, False)
                    self._apply_xy_pair(theta=theta, wires=[qa, qb])

            # Sparse Clifford mask: pre
            for j in range(n):
                in_mask, which = clifford_choice[j]
                if in_mask:
                    self._apply_clifford_pre(logical_wires[j], which)

            # J coupling on perfect matching
            # per-layer sigma_ell (M-sequence sign)
            sigma_ell = self._lfsr_sign(0x5EED, ell * 911 + n)

            for (u, v) in M_ell:
                qu, qv = logical_wires[u], logical_wires[v]
                # sector selection and correction already done
                corr, _sec_idx = corrected_sector.get((u, v), ("ZZ", 0))

                # pair orientation O_{uv}(ell)
                psi_uv = self._hash32(0x0B, u, v) % 4
                bit = self._debruijn_2[(ell + psi_uv) % 4]
                # source/dest wires per orientation
                if bit == 0:  # A -> B
                    src_idx, dst_idx = u, v
                else:  # B -> A
                    src_idx, dst_idx = v, u

                f_src = (oA + src_idx * sA) % self._x_dim
                f_dst = (oB + dst_idx * sB) % self._x_dim

                # signs and micro-chirps
                s_uv = 1 if (self._legendre_sign((u + 1) * (v + 3), 103) > 0) else -1
                t_uv = self._lfsr_sign(0x77, (u + 1) * 131 + (v + 1) * 17)
                g_sel = self._hash32(0x9, u, v, ell) % 3
                g_uv = (1.0 if g_sel == 0 else (1.0 - self._eta) if g_sel == 1 else (1.0 + self._eta))

                # pair-feature chirp
                hJ_arg = (self._aJ * f_src + self._bJ * f_dst + self._cJ * ell)
                h_J = 1.0 + self._kappa_J * math.cos(2.0 * math.pi * (hJ_arg % self._P_J) / self._P_J)

                theta_J = self._gamma * g_uv * h_J * r_ell * (
                    s_uv * float(x[f_src]) + sigma_ell * t_uv * float(x[f_dst])
                )
                self._apply_pauli_exp(theta=theta_J, pauli=corr, wires=[qu, qv])

            # Sparse Clifford mask: post (inverse)
            for j in range(n - 1, -1, -1):
                in_mask, which = clifford_choice[j]
                if in_mask:
                    self._apply_clifford_post(logical_wires[j], which)

            # Pass B: RZ -> RY uploads
            for j in range(n):
                wire = logical_wires[j]
                fB = (oB + j * sB) % self._x_dim
                xf = float(x[fB])
                # chirps
                chiL = 1.0 + self._kappa_L * math.cos(2.0 * math.pi * self._c_chirp * ell / self._P_L)
                chiF = 1.0 + self._kappa_F * math.cos(2.0 * math.pi * self._a_chirp * fB / self._P_F)
                chi = chiL * chiF
                # dithers
                LZ = self._legendre_sign((ell + 2) * (fB + 3), self._pZ_B)
                MY = self._lfsr_sign(0xBEE, ell * 263 + fB)
                # gates
                rz = (self._beta_B + self._epsilon * LZ) * xf
                ry = (self._alpha_B * r_ell * chi + self._epsilon * MY) * xf
                qml.RZ(phi=rz, wires=wire)
                qml.RY(phi=ry, wires=wire)

            # Mixer B
            if ell % 2 == 1:
                # XY brickwork
                edges = self._brickwork_edges(n, offset=ell + 1)
                for (a, b) in edges:
                    qa, qb = logical_wires[a], logical_wires[b]
                    key = (min(a, b), max(a, b))
                    if key in in_matching:
                        corr, sec_idx = corrected_sector.get((a, b), ("ZZ", 0))
                        theta = self._xy_angle(a, b, ell, sec_idx, True)
                    else:
                        theta = self._xy_angle(a, b, ell, None, False)
                    self._apply_xy_pair(theta=theta, wires=[qa, qb])
            else:
                # CZ on ring
                for j in range(n):
                    a, b = j, (j + 1) % n
                    qa, qb = logical_wires[a], logical_wires[b]
                    qml.CZ(wires=[qa, qb])

            # Finish with global H and logical permutation
            for j in range(n):
                qml.Hadamard(wires=logical_wires[j])

            if self.enable_logical_permutation:
                logical_wires = self._logical_permutation(logical_wires, ell)
