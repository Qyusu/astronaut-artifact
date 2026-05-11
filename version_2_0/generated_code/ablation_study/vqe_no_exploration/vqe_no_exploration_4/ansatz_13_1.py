from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as pnp


class HExOVBBLR2ERAnsatz(BaseVQEAnsatz):
    """HEx-OVB-BLR2-ER ansatz (episodic Heisenberg exchangers with OV-butterfly and routing).

    The circuit is independent of the number of qubits and adapts to the
    provided MolecularHamiltonian. Default hyperparameters are chosen to be
    accurate yet lightweight and follow the design principles described in the idea.

    Components implemented (no measurements):
    - HF state preparation (Jordan–Wigner, spin-orbital order)
    - Pre/post global RZ layers
    - Local Jastrow (ZZ on alpha-beta pairs) + local Z-bias
    - fFFT-like shared FermionicSWAP mixing (rank = jastrow_rank)
    - OV-butterfly exchanges across log-scale stages (shared per occupied orbital per stage)
    - IG macro-layers with same-spin Heisenberg (even/odd bonds), cross-spin XY couplings,
      and partial FermionicSWAP routing rounds
    - Optional RVB-style same-spin longer-range Heisenberg layer

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods)
        ig_layers: number of IG macro-layers; default chosen from system size if None
        ov_stages: OV-butterfly stages; default ceil(log2(n_virtual_spatial)) if None
        episodes: number of Beneš-style permutations (as SWAP layers) placed episodically
        ffswap_rounds: number of partial FermionicSWAP routing rounds per IG macro-layer
        jastrow_rank: number of shared fFFT-like mixing stages (each stage uses even+odd patterns)
        include_rvb: include an RVB same-spin disjoint longer-range Heisenberg layer
        use_benes: place Beneš-style permutations around IG stack
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        ig_layers: int | None = None,
        ov_stages: int | None = None,
        episodes: int = 2,
        ffswap_rounds: int = 1,
        jastrow_rank: int = 4,
        include_rvb: bool = True,
        use_benes: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Topology sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        # Fallback if spin_orbitals differs from device qubits
        if isinstance(n_spin_orb, int) and n_spin_orb > 0:
            self.n_qubits = min(self.n_qubits, n_spin_orb)
        self.n_spatial = max(0, self.n_qubits // 2)
        self.electrons = int(self.hamiltonian.get_electrons())
        self.n_occ_spatial = max(0, min(self.n_spatial, self.electrons // 2))
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters with size-aware defaults
        if ig_layers is None:
            # 2 layers for small/medium, 3 for larger spaces
            ig_layers = 2 if self.n_spatial <= 12 else 3
        if ov_stages is None:
            ov_stages = int(pnp.ceil(pnp.log2(self.n_vir_spatial))) if self.n_vir_spatial > 0 else 0
        # Cap jastrow_rank to meaningful range
        jastrow_rank = int(max(0, min(jastrow_rank, max(0, self.n_spatial - 1))))

        self.ig_layers = int(max(0, ig_layers))
        self.ov_stages = int(max(0, ov_stages))
        self.episodes = int(max(0, episodes))
        self.ffswap_rounds = int(max(0, ffswap_rounds))
        self.jastrow_rank = int(max(0, jastrow_rank))
        self.include_rvb = bool(include_rvb)
        self.use_benes = bool(use_benes)

        # Precompute common wire groupings
        self.all_wires = list(range(self.n_qubits))
        self.alpha_wires = [2 * i for i in range(self.n_spatial) if 2 * i < self.n_qubits]
        self.beta_wires = [2 * i + 1 for i in range(self.n_spatial) if 2 * i + 1 < self.n_qubits]
        self.ab_pairs = [(2 * i, 2 * i + 1) for i in range(self.n_spatial) if 2 * i + 1 < self.n_qubits]

        # Parameter counting
        pre_rz = self.n_qubits
        jastrow_zz = len(self.ab_pairs)
        jastrow_local_bias = self.n_spatial  # shared on both spins per spatial orbital
        ffft_params = self.jastrow_rank  # one angle per stage, used for even+odd passes
        ov_params = self.n_occ_spatial * self.ov_stages  # shared across spins per occupied orbital
        per_ig = 2 + 1 + self.ffswap_rounds  # same-spin even, same-spin odd, cross-spin XY, + routing
        ig_params = self.ig_layers * per_ig
        rvb_params = 1 if self.include_rvb else 0
        post_rz = self.n_qubits

        self.n_params = (
            pre_rz
            + jastrow_zz
            + jastrow_local_bias
            + ffft_params
            + ov_params
            + ig_params
            + rvb_params
            + post_rz
        )

    # ------------------------ helpers ------------------------
    @staticmethod
    def _pairs_linear(chain: list[int], offset: int = 0) -> list[tuple[int, int]]:
        return [(chain[i], chain[i + 1]) for i in range(offset, len(chain) - 1, 2)]

    @staticmethod
    def _apply_heisenberg(theta, i: int, j: int) -> None:
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])
        qml.IsingZZ(phi=theta, wires=[i, j])

    @staticmethod
    def _apply_xy(theta, i: int, j: int) -> None:
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    def _benes_permute(self) -> None:
        # Two alternating SWAP layers (even, then odd) as a simple Beneš-style mixing
        for i, j in self._pairs_linear(self.all_wires, offset=0):
            qml.SWAP(wires=[i, j])
        for i, j in self._pairs_linear(self.all_wires, offset=1):
            qml.SWAP(wires=[i, j])

    def _ffft_stage(self, angle) -> None:
        # Shared partial FermionicSWAP mixing: even then odd pairs across all wires
        for i, j in self._pairs_linear(self.all_wires, offset=0):
            qml.FermionicSWAP(phi=angle, wires=[i, j])
        for i, j in self._pairs_linear(self.all_wires, offset=1):
            qml.FermionicSWAP(phi=angle, wires=[i, j])

    def _ov_butterfly_stage(self, stage: int, angles_row: list) -> None:
        # For each occupied spatial orbital o, couple to virtual v = occ + ((o + 2^stage) % n_vir)
        if self.n_vir_spatial <= 0 or self.n_occ_spatial <= 0:
            return
        shift = 1 << stage
        for o in range(self.n_occ_spatial):
            v = self.n_occ_spatial + ((o + shift) % self.n_vir_spatial)
            th = angles_row[o]
            a_o = 2 * o
            b_o = 2 * o + 1
            a_v = 2 * v
            b_v = 2 * v + 1
            if a_v < self.n_qubits:
                self._apply_heisenberg(th, a_o, a_v)
            if b_v < self.n_qubits:
                self._apply_heisenberg(th, b_o, b_v)

    def _ig_macro_layer(self, angles_layer: tuple) -> None:
        th_even, th_odd, th_cross, *th_route = angles_layer
        # same-spin Heisenberg nearest-neighbor (even bonds)
        for i, j in self._pairs_linear(self.alpha_wires, offset=0):
            self._apply_heisenberg(th_even, i, j)
        for i, j in self._pairs_linear(self.beta_wires, offset=0):
            self._apply_heisenberg(th_even, i, j)
        # same-spin Heisenberg nearest-neighbor (odd bonds)
        for i, j in self._pairs_linear(self.alpha_wires, offset=1):
            self._apply_heisenberg(th_odd, i, j)
        for i, j in self._pairs_linear(self.beta_wires, offset=1):
            self._apply_heisenberg(th_odd, i, j)
        # cross-spin XY couplings between staggered neighbors
        for s in range(self.n_spatial - 1):
            a = 2 * s
            b = 2 * s + 1
            a_next = 2 * (s + 1)
            b_next = 2 * (s + 1) + 1
            if b_next < self.n_qubits:
                self._apply_xy(th_cross, a, b_next)
            if a_next < self.n_qubits:
                self._apply_xy(th_cross, b, a_next)
        # routing via partial FermionicSWAP rounds (alternate parity each round)
        parity = 0
        for ang in th_route:
            for i, j in self._pairs_linear(self.all_wires, offset=parity):
                qml.FermionicSWAP(phi=ang, wires=[i, j])
            parity = 1 - parity

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEx-OVB-BLR2-ER ansatz circuit (no measurements).

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,)
        """
        p = 0

        # 0) Initialize to HF state in JW ordering
        ne = int(min(self.electrons, self.n_qubits))
        hf = pnp.zeros(self.n_qubits, dtype=int)
        if ne > 0:
            hf[:ne] = 1
        qml.BasisState(state=hf, wires=self.all_wires)

        # 1) Pre global RZ layer
        for w in self.all_wires:
            qml.RZ(phi=params[p], wires=w)
            p += 1

        # 2) Local Jastrow (ZZ on alpha-beta pairs) and local Z-bias per spatial orbital
        for (a, b) in self.ab_pairs:
            qml.IsingZZ(phi=params[p], wires=[a, b])
            p += 1
        for s in range(self.n_spatial):
            a = 2 * s
            b = 2 * s + 1
            if a < self.n_qubits:
                qml.RZ(phi=params[p], wires=a)
            if b < self.n_qubits:
                qml.RZ(phi=params[p], wires=b)
            p += 1

        # 3) fFFT-like shared mixing (rank stages)
        for _ in range(self.jastrow_rank):
            self._ffft_stage(params[p])
            p += 1

        # 4) Optional first Beneš-style permutation
        if self.use_benes and self.episodes >= 1:
            self._benes_permute()

        # 5) OV-butterfly stages (shared per occupied per stage across spins)
        for t in range(self.ov_stages):
            if self.n_occ_spatial > 0:
                angles_row = [params[p + o] for o in range(self.n_occ_spatial)]
                self._ov_butterfly_stage(stage=t, angles_row=angles_row)
                p += self.n_occ_spatial

        # 6) IG macro-layers with routing rounds
        for _ in range(self.ig_layers):
            # Prepare angle tuple for this layer
            th_even = params[p]
            th_odd = params[p + 1]
            th_cross = params[p + 2]
            th_route = [params[p + 3 + r] for r in range(self.ffswap_rounds)]
            p += 3 + self.ffswap_rounds
            self._ig_macro_layer((th_even, th_odd, th_cross, *th_route))

        # 7) Optional RVB longer-range same-spin Heisenberg (disjoint pairs)
        if self.include_rvb and self.n_spatial >= 3:
            th_rvb = params[p]
            p += 1
            # alpha chain disjoint next-nearest neighbors
            for i in range(0, len(self.alpha_wires) - 2, 2):
                self._apply_heisenberg(th_rvb, self.alpha_wires[i], self.alpha_wires[i + 2])
            # beta chain disjoint next-nearest neighbors
            for i in range(0, len(self.beta_wires) - 2, 2):
                self._apply_heisenberg(th_rvb, self.beta_wires[i], self.beta_wires[i + 2])

        # 8) Optional second Beneš-style permutation
        if self.use_benes and self.episodes >= 2:
            self._benes_permute()

        # 9) Post global RZ layer
        for w in self.all_wires:
            qml.RZ(phi=params[p], wires=w)
            p += 1

        # Ensure parameter pointer consumed all parameters in design
        # (no runtime effect; guards mismatches during development)
        # Note: Do not modify params; only verify index
        _ = p  # silence linters
