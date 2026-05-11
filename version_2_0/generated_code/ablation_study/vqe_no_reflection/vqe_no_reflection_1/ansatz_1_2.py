from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SBJS2GeminalEchoAnsatz(BaseVQEAnsatz):
    """SBJ-S2-GeminalEcho: Spin-adapted distance Jastrow with pair-geminal mixer and echoed backflow.

    Circuit per block (echoed second order):
      U_gem(Θ/2) · U_OV(Φ/2) · U_JZ^S2(Γ/2) · U_gem(-Θ) · U_OV(-Φ) · U_JZ^S2(Γ/2) · U_gem(Θ/2) · U_OV(Φ/2) · U_Z^S2(Ξ)

    Defaults target robust accuracy with O(N) parameters using sparse connectivity.

    Args:
        device: target device
        hamiltonian: molecular Hamiltonian
        blocks: number of echoed blocks (default 2)
        k_gem: degree cap per spatial orbital for geminal mixer edges (default 2)
        k_edge: max OV edges per occupied spatial orbital (default 2)
        distances: optional distance set D for Jastrow (defaults to [1,2,4] trimmed by size)
        layout: spin-orbital layout; 'interleaved' assumed (pα=2p, pβ=2p+1)
        phase_sharing: if True, share one ξ per atom/group (not available without metadata); kept for API (default False)
        edge_threshold: kept for API completeness (unused without integral data)
        distance_threshold: kept for API completeness (unused without integral data)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        k_gem: int = 2,
        k_edge: int = 2,
        distances: Optional[List[int]] = None,
        layout: str = "interleaved",
        phase_sharing: bool = False,
        edge_threshold: float = 0.03,
        distance_threshold: float = 1e-3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes using allowed getters
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        if self.n_spin_orb != self.n_qubits:
            self.n_spin_orb = min(self.n_spin_orb, self.n_qubits)
        self.n_spatial: int = self.n_spin_orb // 2

        nelec_total: int = self.hamiltonian.get_electrons()
        n_alpha: int = min((nelec_total + 1) // 2, self.n_spatial)
        n_beta: int = min(nelec_total // 2, self.n_spatial)
        # assume closed-shell core for constructing mixers
        self.n_occ_spatial: int = min(n_alpha, n_beta)

        # Hyperparameters
        self.blocks: int = max(1, int(blocks))
        self.k_gem: int = max(0, int(k_gem))
        self.k_edge: int = max(0, int(k_edge))
        self.layout: str = layout
        self.phase_sharing: bool = bool(phase_sharing)
        self.edge_threshold: float = float(edge_threshold)
        self.distance_threshold: float = float(distance_threshold)

        # Wire mapping (interleaved layout)
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # HF reference state |HF>
        self.hf_state = self._build_hf_state(n_alpha=n_alpha, n_beta=n_beta)

        # Distance set D for Jastrow
        if distances is None:
            default_D = [1, 2, 4]
        else:
            default_D = sorted({int(d) for d in distances if isinstance(d, int) and d > 0})
        self.D: List[int] = [d for d in default_D if d < self.n_spatial]

        # Build connectivity
        self.gem_pairs: List[Tuple[int, int]] = self._build_geminal_pairs()
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges()

        # Edge-coloring (matchings) per mixer for parallel, conflict-free layers
        self.gem_layers: List[List[Tuple[int, int]]] = self._greedy_matchings(self.gem_pairs)
        self.ov_layers: List[List[Tuple[int, int]]] = self._greedy_matchings(self.ov_edges)

        # Index maps for fast parameter addressing
        self._gem_idx: Dict[Tuple[int, int], int] = {e: k for k, e in enumerate(self.gem_pairs)}
        self._ov_idx: Dict[Tuple[int, int], int] = {e: k for k, e in enumerate(self.ov_edges)}

        # Parameter counts per block
        self.G: int = len(self.gem_pairs)
        self.E: int = len(self.ov_edges)
        self.D_count: int = len(self.D)
        self.P_spatial: int = self.n_spatial if not self.phase_sharing else max(1, self.n_spatial)
        self.block_n_params: int = self.G + 2 * self.E + self.D_count + self.P_spatial

        # Total trainable parameters
        self.n_params = self.blocks * self.block_n_params

    # ---- Construction helpers ----
    def _build_hf_state(self, n_alpha: int, n_beta: int):
        bits = [0] * self.n_spin_orb
        for p in range(n_alpha):
            if self._alpha(p) < self.n_spin_orb:
                bits[self._alpha(p)] = 1
        for p in range(n_beta):
            if self._beta(p) < self.n_spin_orb:
                bits[self._beta(p)] = 1
        return qml.numpy.array(bits, dtype=int)

    def _build_geminal_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial <= 1 or self.k_gem == 0:
            return pairs
        degree = [0] * self.n_spatial
        used = set()
        # Stage 1: nearest neighbors prioritized
        for p in range(self.n_spatial - 1):
            q = p + 1
            if degree[p] < self.k_gem and degree[q] < self.k_gem:
                e = (p, q)
                if e not in used:
                    pairs.append(e)
                    used.add(e)
                    degree[p] += 1
                    degree[q] += 1
        # Stage 2: add longer distances until degree caps are met or distances exhausted
        for d in range(2, self.n_spatial):
            progress = False
            for p in range(self.n_spatial - d):
                q = p + d
                if degree[p] >= self.k_gem or degree[q] >= self.k_gem:
                    continue
                e = (p, q)
                if e in used:
                    continue
                pairs.append(e)
                used.add(e)
                degree[p] += 1
                degree[q] += 1
                progress = True
            if not progress and all(degree[v] >= self.k_gem or degree[v] == 0 for v in range(self.n_spatial)):
                break
        return pairs

    def _build_ov_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        n_occ = self.n_occ_spatial
        if self.k_edge == 0 or n_occ == 0 or self.n_spatial - n_occ <= 0:
            return edges
        for i in range(n_occ):
            candidates = list(range(n_occ, self.n_spatial))
            candidates.sort(key=lambda a: (abs(a - i), a))
            keep = candidates[: self.k_edge]
            for a in keep:
                e = (i, a)
                edges.append(e)
        # Deduplicate, keep order
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for e in edges:
            if e not in seen:
                uniq.append(e)
                seen.add(e)
        return uniq

    @staticmethod
    def _greedy_matchings(edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        remaining = list(edges)
        layers: List[List[Tuple[int, int]]] = []
        while remaining:
            used = set()
            layer: List[Tuple[int, int]] = []
            rest: List[Tuple[int, int]] = []
            for (u, v) in remaining:
                if (u not in used) and (v not in used):
                    layer.append((u, v))
                    used.add(u)
                    used.add(v)
                else:
                    rest.append((u, v))
            layers.append(layer)
            remaining = rest
        return layers

    # ---- Gate application helpers ----
    @staticmethod
    def _chain_wires(src: int, tgt: int) -> List[int]:
        if src <= tgt:
            return list(range(src, tgt + 1))
        return list(range(src, tgt - 1, -1))

    def _apply_fermi_exchange(self, w_src: int, w_tgt: int, theta: float, phi: float) -> None:
        # Optional relative phase (RZ on source and target) then fermionic single excitation
        if phi != 0.0:
            qml.RZ(phi=phi, wires=w_src)
            qml.RZ(phi=-phi, wires=w_tgt)
        wires = self._chain_wires(w_src, w_tgt)
        qml.FermionicSingleExcitation(weight=theta, wires=wires)

    def _apply_gem_mixer(self, params_block: qml.numpy.ndarray, scale: float, sign: float) -> None:
        # One angle per spatial pair (p,q), tied across spins
        for layer in self.gem_layers:
            for (p, q) in layer:
                idx = self._gem_idx[(p, q)]
                theta = sign * scale * params_block[idx]
                # alpha channel
                self._apply_fermi_exchange(self._alpha(p), self._alpha(q), theta, 0.0)
                # beta channel
                self._apply_fermi_exchange(self._beta(p), self._beta(q), theta, 0.0)

    def _apply_ov_mixer(self, params_block: qml.numpy.ndarray, scale: float, sign: float) -> None:
        # Two angles (theta, phi) per OV edge, tied across spins
        base = self.G
        for layer in self.ov_layers:
            for (i, a) in layer:
                eidx = self._ov_idx[(i, a)]
                theta = sign * scale * params_block[base + 2 * eidx]
                phi = sign * scale * params_block[base + 2 * eidx + 1]
                # alpha: occupied i -> virtual a
                self._apply_fermi_exchange(self._alpha(i), self._alpha(a), theta, phi)
                # beta: occupied i -> virtual a
                self._apply_fermi_exchange(self._beta(i), self._beta(a), theta, phi)

    def _apply_spatial_jastrow(self, params_block: qml.numpy.ndarray, scale: float) -> None:
        base = self.G + 2 * self.E
        for t, d in enumerate(self.D):
            gamma = scale * params_block[base + t]
            if gamma == 0.0:
                continue
            for p in range(self.n_spatial - d):
                q = p + d
                qml.IsingZZ(phi=2.0 * gamma, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=2.0 * gamma, wires=[self._alpha(p), self._beta(q)])
                qml.IsingZZ(phi=2.0 * gamma, wires=[self._beta(p), self._alpha(q)])
                qml.IsingZZ(phi=2.0 * gamma, wires=[self._beta(p), self._beta(q)])

    def _apply_spatial_phases(self, params_block: qml.numpy.ndarray) -> None:
        base = self.G + 2 * self.E + self.D_count
        # If phase_sharing were supported with metadata, we could map groups to shared xi.
        # Here we default to per-spatial-orbital parameterization.
        for p in range(self.n_spatial):
            xi = params_block[base + p]
            if xi == 0.0:
                continue
            qml.RZ(phi=2.0 * xi, wires=self._alpha(p))
            qml.RZ(phi=2.0 * xi, wires=self._beta(p))

    # ---- Circuit definition ----
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SBJ-S2-GeminalEcho ansatz.

        Parameter layout per block:
          [ Geminal θ_{pq} for all (p,q) in S_gem | OV (θ_e, φ_e) for e in OV | Jastrow γ_d for d in D | Phases ξ_p for p=1..N_sp ]
        """
        # Initialize HF reference state
        qml.BasisState(state=self.hf_state, wires=list(range(self.n_spin_orb)))

        if self.block_n_params == 0:
            return

        for b in range(self.blocks):
            base = b * self.block_n_params
            block_params = params[base : base + self.block_n_params]

            # Echoed second-order block
            self._apply_gem_mixer(params_block=block_params, scale=0.5, sign=+1.0)
            self._apply_ov_mixer(params_block=block_params, scale=0.5, sign=+1.0)
            self._apply_spatial_jastrow(params_block=block_params, scale=0.5)

            self._apply_gem_mixer(params_block=block_params, scale=1.0, sign=-1.0)
            self._apply_ov_mixer(params_block=block_params, scale=1.0, sign=-1.0)
            self._apply_spatial_jastrow(params_block=block_params, scale=0.5)

            self._apply_gem_mixer(params_block=block_params, scale=0.5, sign=+1.0)
            self._apply_ov_mixer(params_block=block_params, scale=0.5, sign=+1.0)
            self._apply_spatial_phases(params_block=block_params)
