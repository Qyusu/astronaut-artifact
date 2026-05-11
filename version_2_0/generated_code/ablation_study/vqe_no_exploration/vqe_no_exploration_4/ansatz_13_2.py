from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as pnp


class HExOVBLRERv2Ansatz(BaseVQEAnsatz):
    """HEx-OVB-LR-ER v2.0: resource-aware episodic Heisenberg ansatz with OV-butterfly,
    SU(2)-Jastrows (k-space + localized), routing via fSWAP/Beneš, and low-rank sharing.

    Design adapts to the number of qubits and uses size-aware defaults intended to give
    high accuracy with stable training (small shared angles, HF warm-start, O(N log N) depth).

    Args:
        device: backend device
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        ig_layers: IG macro-layers; default ceil(log2 N_s)
        ov_stages: OV-butterfly stages; default ceil(log2 n_vir)
        ffswap_rounds: FermionicSWAP routing rounds per IG layer; default ceil(log2 N_s)
        episodes: number of Beneš-style permutations placed episodically (0,1,2)
        use_benes: whether to apply Beneš-style mixing around IG stack
        k_modes_factor: factor in (0,1] scaling number of k-space Jastrow modes K_k = floor(factor*ceil(log2 N_s))
        mid_jastrow_stages: number of localized Jastrow stages; default ceil(log2 N_s)
        mid_jastrow_density: fraction of AB pairs used per localized Jastrow stage in [0,1]; 1.0 = dense
        jastrow_su2_proxy: if True, use ZZ-only proxy for J_s; else use full SU(2) (XX+YY+ZZ)
        include_rvb: include an RVB same-spin long-range Heisenberg layer
        include_ring: include a lightweight ring-plaquette proxy (diagonal ZZ pairs)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        ig_layers: int | None = None,
        ov_stages: int | None = None,
        ffswap_rounds: int | None = None,
        episodes: int = 2,
        use_benes: bool = True,
        k_modes_factor: float = 1.0,
        mid_jastrow_stages: int | None = None,
        mid_jastrow_density: float = 1.0,
        jastrow_su2_proxy: bool = False,
        include_rvb: bool = True,
        include_ring: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (spin-orbital register assumed even, but code guards odd as well)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if isinstance(n_spin_orb, int) and n_spin_orb > 0:
            self.n_qubits = min(self.n_qubits, n_spin_orb)
        self.n_spatial = max(0, self.n_qubits // 2)
        self.electrons = int(self.hamiltonian.get_electrons())
        self.n_occ_spatial = max(0, min(self.n_spatial, self.electrons // 2))
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Defaults (size-aware)
        L_default = int(pnp.ceil(pnp.log2(self.n_spatial))) if self.n_spatial > 1 else 1
        self.ig_layers = int(ig_layers if ig_layers is not None else L_default)
        self.ffswap_rounds = int(
            ffswap_rounds if ffswap_rounds is not None else (int(pnp.ceil(pnp.log2(self.n_spatial))) if self.n_spatial > 1 else 0)
        )
        self.ov_stages = int(ov_stages if ov_stages is not None else (int(pnp.ceil(pnp.log2(self.n_vir_spatial))) if self.n_vir_spatial > 0 else 0))
        self.episodes = int(max(0, episodes))
        self.use_benes = bool(use_benes)
        self.k_modes_factor = float(max(0.0, min(1.0, k_modes_factor)))
        self.K_k = 0
        if self.n_spatial > 0:
            self.K_k = int(max(1, pnp.floor(self.k_modes_factor * max(1, int(pnp.ceil(pnp.log2(self.n_spatial)))))))
        self.mid_jastrow_stages = int(
            mid_jastrow_stages if mid_jastrow_stages is not None else (int(pnp.ceil(pnp.log2(self.n_spatial))) if self.n_spatial > 1 else 0)
        )
        self.mid_jastrow_density = float(max(0.0, min(1.0, mid_jastrow_density)))
        self.jastrow_su2_proxy = bool(jastrow_su2_proxy)
        self.include_rvb = bool(include_rvb)
        self.include_ring = bool(include_ring)

        # Wires groupings
        self.all_wires = list(range(self.n_qubits))
        self.alpha_wires = [2 * i for i in range(self.n_spatial) if 2 * i < self.n_qubits]
        self.beta_wires = [2 * i + 1 for i in range(self.n_spatial) if 2 * i + 1 < self.n_qubits]
        self.ab_pairs = [(2 * i, 2 * i + 1) for i in range(self.n_spatial) if 2 * i + 1 < self.n_qubits]

        # Parameter count (shared angles per component)
        pre_rz = self.n_qubits
        kspace_j_params = self.K_k
        mid_j_params = self.mid_jastrow_stages
        ov_seed_params = self.n_occ_spatial
        ov_bfly_params = self.n_occ_spatial * self.ov_stages
        ig_params = self.ig_layers * (3 + self.ffswap_rounds)  # even/odd/cross + routing rounds
        rvb_params = 1 if (self.include_rvb and self.n_spatial >= 3) else 0
        ring_params = 1 if self.include_ring else 0
        post_rz = self.n_qubits

        self.n_params = (
            pre_rz
            + kspace_j_params
            + mid_j_params
            + ov_seed_params
            + ov_bfly_params
            + ig_params
            + rvb_params
            + ring_params
            + post_rz
        )

    # ---------------- helpers ----------------
    @staticmethod
    def _pairs_linear(chain: list[int], offset: int = 0) -> list[tuple[int, int]]:
        return [(chain[i], chain[i + 1]) for i in range(offset, len(chain) - 1, 2)]

    @staticmethod
    def _heisenberg(theta, i: int, j: int) -> None:
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])
        qml.IsingZZ(phi=theta, wires=[i, j])

    @staticmethod
    def _xy(theta, i: int, j: int) -> None:
        qml.IsingXY(phi=theta, wires=[i, j])

    def _benes(self) -> None:
        for i, j in self._pairs_linear(self.all_wires, offset=0):
            qml.SWAP(wires=[i, j])
        for i, j in self._pairs_linear(self.all_wires, offset=1):
            qml.SWAP(wires=[i, j])

    def _ffft(self, phi: float, repeats: int) -> None:
        # lightweight mixing network (even+odd FermionicSWAPs)
        for _ in range(repeats):
            for i, j in self._pairs_linear(self.all_wires, offset=0):
                qml.FermionicSWAP(phi=phi, wires=[i, j])
            for i, j in self._pairs_linear(self.all_wires, offset=1):
                qml.FermionicSWAP(phi=phi, wires=[i, j])

    def _apply_su2_jastrow(self, theta, i: int, j: int) -> None:
        if self.jastrow_su2_proxy:
            qml.IsingZZ(phi=theta, wires=[i, j])
        else:
            qml.IsingXX(phi=theta, wires=[i, j])
            qml.IsingYY(phi=theta, wires=[i, j])
            qml.IsingZZ(phi=theta, wires=[i, j])

    def _ov_seed(self, angles_row: list[float]) -> None:
        # Couple each occupied spatial orbital to its aligned virtual (o -> v=o)
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0:
            return
        for o in range(self.n_occ_spatial):
            v = self.n_occ_spatial + o
            if v >= self.n_spatial:
                continue
            th = angles_row[o]
            a_o, b_o = 2 * o, 2 * o + 1
            a_v, b_v = 2 * v, 2 * v + 1
            if a_v < self.n_qubits:
                self._heisenberg(th, a_o, a_v)
            if b_v < self.n_qubits:
                self._heisenberg(th, b_o, b_v)

    def _ov_butterfly_stage(self, stage: int, angles_row: list[float]) -> None:
        # o couples to v = occ + ((o + 2^stage) % n_vir)
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0:
            return
        shift = 1 << stage
        for o in range(self.n_occ_spatial):
            v = self.n_occ_spatial + ((o + shift) % self.n_vir_spatial)
            if v >= self.n_spatial:
                continue
            th = angles_row[o]
            a_o, b_o = 2 * o, 2 * o + 1
            a_v, b_v = 2 * v, 2 * v + 1
            if a_v < self.n_qubits:
                self._heisenberg(th, a_o, a_v)
            if b_v < self.n_qubits:
                self._heisenberg(th, b_o, b_v)

    def _ig_macro(self, angles_layer: tuple) -> None:
        th_even, th_odd, th_cross, *th_route = angles_layer
        # same-spin, even bonds
        for i, j in self._pairs_linear(self.alpha_wires, offset=0):
            self._heisenberg(th_even, i, j)
        for i, j in self._pairs_linear(self.beta_wires, offset=0):
            self._heisenberg(th_even, i, j)
        # same-spin, odd bonds
        for i, j in self._pairs_linear(self.alpha_wires, offset=1):
            self._heisenberg(th_odd, i, j)
        for i, j in self._pairs_linear(self.beta_wires, offset=1):
            self._heisenberg(th_odd, i, j)
        # cross-spin XY (staggered)
        for s in range(self.n_spatial - 1):
            a, b = 2 * s, 2 * s + 1
            a_next, b_next = 2 * (s + 1), 2 * (s + 1) + 1
            if b_next < self.n_qubits:
                self._xy(th_cross, a, b_next)
            if a_next < self.n_qubits:
                self._xy(th_cross, b, a_next)
        # routing rounds
        parity = 0
        for ang in th_route:
            for i, j in self._pairs_linear(self.all_wires, offset=parity):
                qml.FermionicSWAP(phi=ang, wires=[i, j])
            parity = 1 - parity

    def _rvb_layer(self, theta) -> None:
        if self.n_spatial < 3:
            return
        # disjoint next-nearest neighbors per spin chain
        for i in range(0, len(self.alpha_wires) - 2, 2):
            self._heisenberg(theta, self.alpha_wires[i], self.alpha_wires[i + 2])
        for i in range(0, len(self.beta_wires) - 2, 2):
            self._heisenberg(theta, self.beta_wires[i], self.beta_wires[i + 2])

    def _ring_proxy(self, theta) -> None:
        # lightweight ring-plaquette proxy via ZZ on squares (a_i-b_i)-(a_{i+1}-b_{i+1})
        for s in range(self.n_spatial - 1):
            a0, b0 = 2 * s, 2 * s + 1
            a1, b1 = 2 * (s + 1), 2 * (s + 1) + 1
            if b0 < self.n_qubits and a1 < self.n_qubits:
                qml.IsingZZ(phi=theta, wires=[b0, a1])
            if a0 < self.n_qubits and b1 < self.n_qubits:
                qml.IsingZZ(phi=theta, wires=[a0, b1])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEx-OVB-LR-ER v2.0 ansatz (no measurements).

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        p = 0

        # HF reference state (Jordan–Wigner ordering)
        ne = int(min(self.electrons, self.n_qubits))
        occ = pnp.zeros(self.n_qubits, dtype=int)
        if ne > 0:
            occ[:ne] = 1
        qml.BasisState(state=occ, wires=self.all_wires)

        # Boundary RZ (start)
        for w in self.all_wires:
            qml.RZ(phi=params[p], wires=w)
            p += 1

        # k-space Jastrow via fFFT conjugation (single transform, multiple J_s stages)
        if self.n_spatial > 0 and self.K_k > 0:
            ffft_repeats = max(1, int(pnp.ceil(pnp.log2(self.n_spatial))))
            phi_mix = pnp.pi / 2
            self._ffft(phi=phi_mix, repeats=ffft_repeats)
            # apply K_k SU(2) (or proxy) projectors on AB pairs with shared angle per k-mode
            for _ in range(self.K_k):
                theta_k = params[p]
                p += 1
                for (a, b) in self.ab_pairs:
                    self._apply_su2_jastrow(theta_k, a, b)
            # uncompute mixing
            self._ffft(phi=-phi_mix, repeats=ffft_repeats)

        # Localized mid-circuit SU(2)-Jastrow stages (disjoint matchings per stage)
        for t in range(self.mid_jastrow_stages):
            theta_loc = params[p]
            p += 1
            # choose density fraction of AB pairs, alternate offset for variety
            pairs = list(self.ab_pairs)
            if len(pairs) == 0:
                continue
            offset = t % 2
            if offset == 1 and len(pairs) > 1:
                pairs = pairs[1:]
            M = int(pnp.floor(self.mid_jastrow_density * len(pairs)))
            M = max(0, min(len(pairs), M))
            if M == 0 and len(pairs) > 0:
                M = 1  # ensure at least one if density>0 but very small spaces
            for (a, b) in pairs[:M]:
                self._apply_su2_jastrow(theta_loc, a, b)

        # OV seed: couple occupied to aligned virtuals
        if self.n_occ_spatial > 0 and self.n_vir_spatial > 0:
            angles_row = [params[p + o] for o in range(self.n_occ_spatial)]
            p += self.n_occ_spatial
            self._ov_seed(angles_row)

        # OV-butterfly stages
        for t in range(self.ov_stages):
            if self.n_occ_spatial > 0:
                angles_row = [params[p + o] for o in range(self.n_occ_spatial)]
                p += self.n_occ_spatial
                self._ov_butterfly_stage(stage=t, angles_row=angles_row)

        # Beneš permutation before IG stack (episode A)
        if self.use_benes and self.episodes >= 1:
            self._benes()

        # IG macro-layers with routing rounds
        for _ in range(self.ig_layers):
            th_even = params[p]
            th_odd = params[p + 1]
            th_cross = params[p + 2]
            th_route = [params[p + 3 + r] for r in range(self.ffswap_rounds)]
            p += 3 + self.ffswap_rounds
            self._ig_macro((th_even, th_odd, th_cross, *th_route))

        # Optional RVB layer
        if self.include_rvb and self.n_spatial >= 3:
            th_rvb = params[p]
            p += 1
            self._rvb_layer(th_rvb)

        # Optional ring plaquette proxy
        if self.include_ring:
            th_ring = params[p]
            p += 1
            self._ring_proxy(th_ring)

        # Beneš permutation after IG stack (episode B)
        if self.use_benes and self.episodes >= 2:
            self._benes()

        # Boundary RZ (end)
        for w in self.all_wires:
            qml.RZ(phi=params[p], wires=w)
            p += 1

        _ = p  # parameter pointer consumed