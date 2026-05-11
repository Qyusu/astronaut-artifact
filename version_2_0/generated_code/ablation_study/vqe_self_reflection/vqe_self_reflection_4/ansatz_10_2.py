from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class DistanceBinnedDualMatchingDegeneracyTriggeredGeminalEscalatorAnsatz(BaseVQEAnsatz):
    """Distance-Binned Dual-Matching with Degeneracy-Triggered Geminal Escalator (r=2)

    Hardware-aware, mapping-agnostic implementation using XY/ZZ primitives.
    Works for any number of qubits.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_layers: int = 1,  # number of dual-sandwich layers beyond the entrance (L1)
        d_max: int = 4,  # maximum brickwork distance bin
        include_premix: bool = True,  # U_G^{min}
        include_L1_full: bool = True,  # nearest-neighbor XY + ZZ untied entrance
        include_dyad: bool | None = None,  # long-range dyadic (i, i+m/2)
        include_rank3: bool = True,  # compressed rank-3 Jastrow
        tau_zz: float = 5e-3,  # truncation for rank-3 pairwise expansion
        include_pair_density_altstir: bool = True,  # alternating RZ stirs per spatial site (2 shared params)
        include_intra_pair_zz: bool = True,  # ZZ within each spatial pair (shared)
        include_pairmix: bool = True,  # pair-mode mixing gadget (shared param)
        include_ring: bool | None = None,  # ring-XY with wrap-around (shared)
        include_bridges: bool | None = None,  # mirror bridges (shared)
        schedule_mode: str = "interference_aware",  # placeholder for scheduling policy
        enable_r2: bool | None = None,  # enable r=2 geminal escalator by diagnostics heuristic
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System description
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.m_spatial: int = max(1, self.n_qubits // 2)
        self.two_spin_blocks: bool = self.n_qubits >= 2 * self.m_spatial

        # Hyperparameters
        self.L_layers: int = max(0, int(L_layers))
        self.d_max: int = max(1, int(d_max))
        self.include_premix: bool = bool(include_premix)
        self.include_L1_full: bool = bool(include_L1_full)
        if include_dyad is None:
            self.include_dyad: bool = self.m_spatial >= 8 and (self.m_spatial % 2 == 0)
        else:
            self.include_dyad = bool(include_dyad)
        self.include_rank3: bool = bool(include_rank3)
        self.tau_zz: float = float(tau_zz)
        self.include_pair_density_altstir: bool = bool(include_pair_density_altstir)
        self.include_intra_pair_zz: bool = bool(include_intra_pair_zz)
        self.include_pairmix: bool = bool(include_pairmix)
        if include_ring is None:
            self.include_ring: bool = self.m_spatial >= 3
        else:
            self.include_ring = bool(include_ring)
        if include_bridges is None:
            self.include_bridges: bool = self.m_spatial >= 4
        else:
            self.include_bridges = bool(include_bridges)
        self.schedule_mode: str = str(schedule_mode)

        # Degeneracy-triggered r=2 heuristic (conservative): enable when space moderately large
        if enable_r2 is None:
            # Use active electrons if available, fallback to total electrons
            n_active_e = self.hamiltonian.get_active_electrons()
            n_elec = n_active_e if 0 < n_active_e <= self.n_qubits else min(self.hamiltonian.get_electrons(), self.n_qubits)
            occ_frac = (n_elec / max(1, 2 * self.m_spatial))  # occupancy per spin-orbital
            near_half = abs(occ_frac - 0.5) <= 0.15
            self.enable_r2: bool = (self.m_spatial >= 6) or (near_half and self.m_spatial >= 4)
        else:
            self.enable_r2 = bool(enable_r2)
        self.r_channels: int = 2 if self.enable_r2 else 1

        # Distances actually used (cap by system size)
        self.d_count: int = min(self.d_max, max(0, self.m_spatial - 1))

        # Precompute rank-3 vectors over all qubits (spin-tied by spatial index)
        self.rank3_vectors: List[List[float]] = self._build_rank3_vectors()

        # Parameter count (kept independent of number of qubits except for small-size caps)
        n_params = 0
        if self.include_premix and self.m_spatial >= 2:
            n_params += 2  # chi1, chi2
        if self.include_L1_full and self.m_spatial >= 2:
            n_params += 2  # theta_L1 (XY), lambda_L1 (ZZ)
        if self.include_dyad and (self.m_spatial % 2 == 0) and self.m_spatial >= 2:
            n_params += 1  # theta_long
        # dual-sandwich layers: per distance (theta_A_d, lambda_d, theta_B_d)
        if self.d_count > 0 and self.L_layers > 0:
            n_params += 3 * self.d_count * self.L_layers
        if self.include_rank3 and self.n_qubits >= 2:
            n_params += 3  # lambda0..2
        if self.include_intra_pair_zz and self.two_spin_blocks:
            n_params += 1  # mu intra-pair ZZ shared
        if self.include_pair_density_altstir:
            n_params += 2  # eps_even, eps_odd
        if self.include_pairmix and self.m_spatial >= 2:
            n_params += 1  # nu
        if self.m_spatial >= 2:
            n_params += self.r_channels  # kappa_s for geminal channels
        if self.include_ring and self.m_spatial >= 2:
            n_params += 1  # zeta
        if self.include_bridges and self.m_spatial >= 2:
            n_params += 1  # bridge
        self.n_params: int = max(1, n_params)  # safety: at least one param

    # --- wire helpers ---
    def _alpha(self, p: int) -> int:
        return p

    def _beta(self, p: int) -> int:
        return self.m_spatial + p

    def _have_beta(self) -> bool:
        return self.two_spin_blocks

    # --- graph helpers over spatial indices [0..m-1] ---
    def _edges_at_distance(self, d: int) -> List[Tuple[int, int]]:
        if d <= 0:
            return []
        m = self.m_spatial
        return [(i, i + d) for i in range(0, max(0, m - d))]

    def _matching_edges(self, d: int, parity: int) -> List[Tuple[int, int]]:
        return [(i, j) for (i, j) in self._edges_at_distance(d) if (i % 2) == (parity % 2)]

    def _ring_edges(self) -> List[Tuple[int, int]]:
        m = self.m_spatial
        if m < 2:
            return []
        return [(i, (i + 1) % m) for i in range(m)]

    def _mirror_bridges(self) -> List[Tuple[int, int]]:
        m = self.m_spatial
        return [(i, m - 1 - i) for i in range(0, m // 2)]

    def _pairmix_edges(self) -> List[Tuple[int, int]]:
        m = self.m_spatial
        if m < 4:
            return self._edges_at_distance(2)[:1]
        # up to two disjoint pairs
        candidates = self._edges_at_distance(2)
        out: List[Tuple[int, int]] = []
        used = set()
        for (u, v) in candidates:
            if (u not in used) and (v not in used):
                out.append((u, v))
                used.add(u); used.add(v)
            if len(out) >= 2:
                break
        return out

    def _geminal_channel_edges(self, s: int) -> List[Tuple[int, int]]:
        # choose disjoint nearest-neighbor sets (even/odd) per channel
        if self.m_spatial < 2:
            return []
        parity = (s - 1) % 2
        return self._matching_edges(1, parity)

    # --- primitive application helpers ---
    def _apply_spatial_xy(self, p: int, q: int, phi: float) -> None:
        a_p, a_q = self._alpha(p), self._alpha(q)
        if a_p < self.n_qubits and a_q < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[a_p, a_q])
        if self._have_beta():
            b_p, b_q = self._beta(p), self._beta(q)
            if b_p < self.n_qubits and b_q < self.n_qubits:
                qml.IsingXY(phi=phi, wires=[b_p, b_q])

    def _apply_spatial_zz(self, p: int, q: int, phi: float) -> None:
        a_p, a_q = self._alpha(p), self._alpha(q)
        if a_p < self.n_qubits and a_q < self.n_qubits:
            qml.IsingZZ(phi=phi, wires=[a_p, a_q])
        if self._have_beta():
            b_p, b_q = self._beta(p), self._beta(q)
            if b_p < self.n_qubits and b_q < self.n_qubits:
                qml.IsingZZ(phi=phi, wires=[b_p, b_q])

    def _apply_intra_pair(self, p: int, *, zz_phi: float | None = None, rz_phi: float | None = None) -> None:
        a = self._alpha(p)
        b = self._beta(p) if self._have_beta() else None
        if zz_phi is not None and self._have_beta() and (b is not None) and a < self.n_qubits and b < self.n_qubits:
            qml.IsingZZ(phi=zz_phi, wires=[a, b])
        if rz_phi is not None:
            if a < self.n_qubits:
                qml.RZ(phi=rz_phi, wires=a)
            if self._have_beta() and (b is not None) and b < self.n_qubits:
                qml.RZ(phi=rz_phi, wires=b)

    # --- rank-3 vectors (length = n_qubits), spin-tied by spatial index ---
    def _build_rank3_vectors(self) -> List[List[float]]:
        n = self.n_qubits
        m = self.m_spatial
        if n == 0:
            return [[], [], []]
        v0 = [1.0 for _ in range(n)]
        v1 = [1.0 if ((i % max(1, m)) % 2 == 0) else -1.0 for i in range(n)]
        v2 = []
        for i in range(n):
            si = i % max(1, m)
            val = math.sin(2.0 * math.pi * (si / max(1, m))) if m > 0 else 0.0
            v2.append(val)
        return [v0, v1, v2]

    # --- HF reference preparation ---
    def _prepare_hf(self) -> None:
        n_so = self.n_qubits
        m = self.m_spatial
        n_active_e = self.hamiltonian.get_active_electrons()
        if n_active_e <= 0 or n_active_e > n_so:
            n_elec = min(self.hamiltonian.get_electrons(), n_so)
        else:
            n_elec = n_active_e
        # fill alpha then beta
        n_alpha = min(m, n_elec // 2)
        n_beta = min(m, n_elec - n_alpha)
        for i in range(n_alpha):
            if i < n_so:
                qml.PauliX(wires=i)
        for j in range(n_beta):
            w = m + j
            if w < n_so:
                qml.PauliX(wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # Reference state
        self._prepare_hf()

        pidx = 0
        m = self.m_spatial

        # U_G^{min}: two shared XY passes on nearest neighbors
        if self.include_premix and m >= 2:
            chi1 = params[pidx]; pidx += 1
            chi2 = params[pidx]; pidx += 1
            for (u, v) in self._edges_at_distance(1):
                self._apply_spatial_xy(u, v, chi1)
            for (u, v) in self._edges_at_distance(1):
                self._apply_spatial_xy(u, v, chi2)

        # U_{L1_full}: nearest-neighbor untied XY and ZZ
        if self.include_L1_full and m >= 2:
            theta_L1 = params[pidx]; pidx += 1
            lam_L1 = params[pidx]; pidx += 1
            for (u, v) in self._edges_at_distance(1):
                self._apply_spatial_xy(u, v, theta_L1)
            for (u, v) in self._edges_at_distance(1):
                self._apply_spatial_zz(u, v, lam_L1)

        # Dyadic long-range delocalizer (i, i+m/2)
        if self.include_dyad and (m % 2 == 0) and m >= 2:
            theta_long = params[pidx]; pidx += 1
            half = m // 2
            for i in range(half):
                self._apply_spatial_xy(i, i + half, theta_long)

        # Distance-binned dual-sandwich layers
        for _ in range(self.L_layers):
            for d in range(1, self.d_count + 1):
                theta_A = params[pidx]; pidx += 1
                lam = params[pidx]; pidx += 1
                theta_B = params[pidx]; pidx += 1
                # first matching (even starts)
                for (u, v) in self._matching_edges(d, parity=0):
                    self._apply_spatial_xy(u, v, theta_A)
                # middle Jastrow ZZ across all edges in bin d
                for (u, v) in self._edges_at_distance(d):
                    self._apply_spatial_zz(u, v, lam)
                # second matching (odd starts)
                for (u, v) in self._matching_edges(d, parity=1):
                    self._apply_spatial_xy(u, v, theta_B)

        # Rank-3 global ZZ (compressed truncated pairwise)
        if self.include_rank3 and self.n_qubits >= 2:
            lam0 = params[pidx]; pidx += 1
            lam1 = params[pidx]; pidx += 1
            lam2 = params[pidx]; pidx += 1
            lambdas = [lam0, lam1, lam2]
            for t in range(3):
                v = self.rank3_vectors[t]
                # apply ZZ for pairs with |v_p v_q| >= tau_zz
                for p in range(self.n_qubits):
                    vp = v[p]
                    if vp == 0.0:
                        continue
                    for q in range(p + 1, self.n_qubits):
                        vq = v[q]
                        prod = vp * vq
                        if prod != 0.0 and abs(prod) >= self.tau_zz:
                            phi = 4.0 * lambdas[t] * prod  # since IsingZZ(phi) = exp(-i phi/2 ZZ)
                            qml.IsingZZ(phi=phi, wires=[p, q])

        # Intra-pair ZZ (shared)
        if self.include_intra_pair_zz and self._have_beta():
            mu = params[pidx]; pidx += 1
            for p in range(m):
                self._apply_intra_pair(p, zz_phi=mu)

        # Pair-density alternating stirs (even/odd shared)
        if self.include_pair_density_altstir:
            eps_even = params[pidx]; pidx += 1
            eps_odd = params[pidx]; pidx += 1
            for p in range(m):
                self._apply_intra_pair(p, rz_phi=(eps_even if (p % 2 == 0) else eps_odd))

        # Pair-mode mixer (shared across selected pairs)
        if self.include_pairmix and m >= 2:
            nu = params[pidx]; pidx += 1
            for (u, v) in self._pairmix_edges():
                # 4-qubit gadget simplified: XY + small ZZ with same angle
                self._apply_spatial_xy(u, v, nu)
                self._apply_spatial_zz(u, v, nu)

        # Geminal escalator (r channels)
        if m >= 2:
            for s in range(1, self.r_channels + 1):
                kappa_s = params[pidx]; pidx += 1
                for (u, v) in self._geminal_channel_edges(s):
                    self._apply_spatial_xy(u, v, kappa_s)

        # Ring-XY (wrap-around) shared
        if self.include_ring and m >= 2:
            zeta = params[pidx]; pidx += 1
            for (u, v) in self._ring_edges():
                self._apply_spatial_xy(u, v, zeta)

        # Mirror bridges shared
        if self.include_bridges and m >= 2:
            bridge = params[pidx]; pidx += 1
            for (u, v) in self._mirror_bridges():
                self._apply_spatial_xy(u, v, bridge)

        return
