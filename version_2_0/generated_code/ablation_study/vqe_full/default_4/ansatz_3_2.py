from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings arising from external libs
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*__array_wrap__.*")


class S2PairedAllValenceGaussianDualJastrowABrhoEchoAnsatz(BaseVQEAnsatz):
    """S2-Paired All-Valence Gaussian + Dual-Scale Jastrow with Layer‑Annealed Bridges (A/Bρ Echo).

    Spin-adapted ansatz with SU(2)-paired exchanges, optional UG block, dual-scale Jastrow (CAS-magnitude and
    distance-binned), A/B layer echo with per-layer ρ, and annealed CAS–environment bridges.

    Defaults emphasize accuracy and spin symmetry, while keeping routing/resource awareness. The ansatz adapts
    automatically to the Hamiltonian qubit count via get_n_qubits().

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int, optional): number of layers L (>=1). Default 3.
        k_ref (Optional[int], optional): number of frontier seed occ→virt pairs. If None, chosen automatically. Default None.
        cas_window (Optional[int], optional): half-window (in spatial orbitals) around HOMO/LUMO composing CAS. If None, auto. Default None.
        interleaved (bool, optional): spin ordering interleaved (α_p, β_p, α_{p+1}, β_{p+1}). Default True.
        quantum_ug (bool, optional): include quantum UG (adjacent OrbitalRotation) in layer 1. Default False (prefer classical rotation).
        distance_bins (Tuple[int,int,int], optional): distance thresholds for Jastrow binning; bins are {≤b0, ≤b1, ≥b2}. Default (1,2,4).
        trainable_rho (bool, optional): train a per-layer echo factor ρ_ℓ (for ℓ>=2). Default True.
        bridge_hops (Tuple[int,int], optional): hops used to define bridge edge bins. Default (1,2).
        bridge_eta_start (float, optional): starting bridge scale η_1 (anneals to 1.0). Default 0.5.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        k_ref: Optional[int] = None,
        cas_window: Optional[int] = None,
        interleaved: bool = True,
        quantum_ug: bool = False,
        distance_bins: Tuple[int, int, int] = (1, 2, 4),
        trainable_rho: bool = True,
        bridge_hops: Tuple[int, int] = (1, 2),
        bridge_eta_start: float = 0.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orb // 2)
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.interleaved: bool = bool(interleaved)
        self.quantum_ug: bool = bool(quantum_ug)
        self.distance_bins: Tuple[int, int, int] = distance_bins
        self.trainable_rho: bool = bool(trainable_rho)
        self.bridge_hops: Tuple[int, int] = bridge_hops
        self.bridge_eta_start: float = float(bridge_eta_start)

        # HF reference occupation
        self.hf_state = self._build_hf_state()

        # Frontier indices and CAS selection
        self.n_occ_spatial: int = max(0, self.n_electrons // 2)
        self.homo: int = max(0, min(self.n_spatial - 1, self.n_occ_spatial - 1))
        self.lumo: int = max(0, min(self.n_spatial - 1, self.n_occ_spatial))

        if cas_window is None:
            # robust default around frontier; widened for multireference tendencies
            virt = max(0, self.n_spatial - self.n_occ_spatial)
            cas_window = max(2, min(6, max(1, min(self.n_occ_spatial, virt))))
        self.cas_window: int = int(max(1, cas_window))

        self.cas_spatial: List[int] = self._build_cas_set()

        # Seeds: occ→virt pairs near frontier
        if k_ref is None:
            k_default = max(1, min(3, self.cas_window))
        else:
            k_default = max(0, int(k_ref))
        self.seed_pairs: List[Tuple[int, int]] = self._build_seed_pairs(k_default)
        self.k_ref: int = len(self.seed_pairs)

        # UG mesh (adjacent spatial pairs), applied only if quantum_ug
        self.mesh_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.n_spatial - 1)]

        # Matchings for alternating layers (offset 0,1)
        self.matchings: List[List[Tuple[int, int]]] = [
            self._build_matching(offset=0),
            self._build_matching(offset=1),
        ]

        # Bridge edges (CAS to environment) for configured hops
        self.bridge_edges_bins: List[List[Tuple[int, int]]] = [
            self._build_bridge_edges(hop=self.bridge_hops[0]),
            self._build_bridge_edges(hop=self.bridge_hops[1]),
        ]

        # Precompute all spatial pairs for Jastrow
        self.all_spatial_pairs: List[Tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]

        # Bridge anneal schedule η_ℓ for ℓ=1..L
        if self.layers == 1:
            self.eta_schedule: List[float] = [1.0]
        else:
            start = max(0.0, min(1.0, self.bridge_eta_start))
            self.eta_schedule = [start + (1.0 - start) * (ell / (self.layers - 1)) for ell in range(self.layers)]

        # Parameter accounting
        m = self.n_spatial
        D = len(self.distance_bins)
        n_seed = 2 * self.k_ref
        n_ug = (m - 1) if self.quantum_ug else 0
        n_jastrow_l1 = 1 + D  # Jmag (CAS) + Jdist bins
        n_bridges = 4  # Theta_hop1, Theta_hop2, Lambda_hop1, Lambda_hop2 (shared across layers, annealed)
        n_match = m // 2
        n_per_deep = n_match + (1 if self.trainable_rho else 0) + 1 + D  # matches + rho + Jmag + Jdist

        self.n_params = n_seed + n_ug + n_jastrow_l1 + n_bridges + max(0, self.layers - 1) * n_per_deep

        self._counts = {
            "n_seed": n_seed,
            "n_ug": n_ug,
            "n_jastrow_l1": n_jastrow_l1,
            "n_bridges": n_bridges,
            "n_match": n_match,
            "n_per_deep": n_per_deep,
        }

    # -------------------- helpers --------------------
    def _build_hf_state(self) -> qml.numpy.ndarray:
        occ = min(self.n_electrons, self.n_spin_orb)
        state = qml.numpy.zeros(self.n_spin_orb, dtype=int)
        if occ > 0:
            state[:occ] = 1
        return state

    def _spatial_to_wires(self, p: int) -> Tuple[int, int]:
        if self.interleaved:
            return 2 * p, 2 * p + 1
        else:
            return p, p + self.n_spatial

    def _build_cas_set(self) -> List[int]:
        low = max(0, self.homo - self.cas_window + 1)
        high = min(self.n_spatial - 1, self.lumo + self.cas_window)
        return list(range(low, high + 1))

    def _build_seed_pairs(self, k_ref: int) -> List[Tuple[int, int]]:
        occs = list(reversed([p for p in range(self.n_occ_spatial)]))
        virts = [p for p in range(self.n_occ_spatial, self.n_spatial)]
        pairs: List[Tuple[int, int]] = []
        for i_idx, a_idx in zip(occs, virts):
            pairs.append((i_idx, a_idx))
            if len(pairs) >= k_ref:
                break
        return pairs

    def _build_matching(self, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = offset if offset in (0, 1) else 0
        i = start
        while i + 1 < self.n_spatial:
            pairs.append((i, i + 1))
            i += 2
        return pairs

    def _build_bridge_edges(self, hop: int) -> List[Tuple[int, int]]:
        cas = set(self.cas_spatial)
        edges: List[Tuple[int, int]] = []
        for p in self.cas_spatial:
            for s in (-1, 1):
                q = p + s * hop
                if 0 <= q < self.n_spatial and q not in cas:
                    pair = (min(p, q), max(p, q))
                    if pair not in edges:
                        edges.append(pair)
        return edges

    def _distance_bin_index(self, d: int) -> int:
        if d <= self.distance_bins[0]:
            return 0
        if d <= self.distance_bins[1]:
            return 1
        return 2

    def _apply_xy_exchange(self, theta: float, p: int, q: int) -> None:
        # exp(-i * theta/2 * (XX+YY)) mapped via IsingXY with phi = -2*theta on each spin pair
        pu, pd = self._spatial_to_wires(p)
        qu, qd = self._spatial_to_wires(q)
        phi = -2.0 * theta
        qml.IsingXY(phi=phi, wires=(pu, qu))
        qml.IsingXY(phi=phi, wires=(pd, qd))

    def _apply_orbital_rotation(self, angle: float, p: int, q: int) -> None:
        pu, pd = self._spatial_to_wires(p)
        qu, qd = self._spatial_to_wires(q)
        qml.OrbitalRotation(phi=angle, wires=(pu, pd, qu, qd))

    def _apply_jastrow_pair(self, lam: float, p: int, q: int, scale: float = 1.0) -> None:
        # Implement exp(-i * lam * nbar_p nbar_q) approximately as spin-summed ZZ terms
        pu, pd = self._spatial_to_wires(p)
        qu, qd = self._spatial_to_wires(q)
        phi = (lam * scale) / 4.0
        qml.IsingZZ(phi=phi, wires=(pu, qu))
        qml.IsingZZ(phi=phi, wires=(pu, qd))
        qml.IsingZZ(phi=phi, wires=(pd, qu))
        qml.IsingZZ(phi=phi, wires=(pd, qd))

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the variational circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # Prepare HF reference
        qml.BasisState(state=self.hf_state, wires=tuple(range(self.n_qubits)))

        idx = 0
        m = self.n_spatial
        D = len(self.distance_bins)

        # Seed SU(2)-paired frontier geminals
        # Layout: theta_seed[k_ref], phi_seed[k_ref]
        theta_seed: List = [params[idx + k] for k in range(self.k_ref)]
        idx += self.k_ref
        phi_seed: List = [params[idx + k] for k in range(self.k_ref)]
        idx += self.k_ref

        for k, (i_sp, a_sp) in enumerate(self.seed_pairs):
            # Exchange between (i,a) on both spins
            self._apply_xy_exchange(theta=theta_seed[k], p=i_sp, q=a_sp)
            # Intra-orbital ZZ phases per spatial orbital (spin-summed proxy)
            iu, idw = self._spatial_to_wires(i_sp)
            au, adw = self._spatial_to_wires(a_sp)
            qml.IsingZZ(phi=phi_seed[k], wires=(iu, idw))
            qml.IsingZZ(phi=phi_seed[k], wires=(au, adw))

        # Optional quantum UG (adjacent OrbitalRotation) in layer 1
        if self.quantum_ug and m >= 2:
            ug_angles: List = []
            for _ in range(m - 1):
                ug_angles.append(params[idx])
                idx += 1
            for ang, (p, q) in zip(ug_angles, self.mesh_pairs):
                self._apply_orbital_rotation(angle=ang, p=p, q=q)

        # Layer 1 dual-scale Jastrow: Jmag (CAS pairs) + Jdist (distance-binned)
        jmag_l1 = params[idx]
        idx += 1
        jdist_bins_l1: List = [params[idx + b] for b in range(D)]
        idx += D

        # Apply Jmag on CAS pairs
        cas_set = set(self.cas_spatial)
        for p in self.cas_spatial:
            for q in self.cas_spatial:
                if p < q:
                    self._apply_jastrow_pair(lam=jmag_l1, p=p, q=q)
        # Apply distance-binned Jastrow globally
        for (p, q) in self.all_spatial_pairs:
            d = abs(p - q)
            b = self._distance_bin_index(d)
            self._apply_jastrow_pair(lam=jdist_bins_l1[b], p=p, q=q)

        # Bridges parameters (shared, annealed by η_ℓ)
        theta_b1 = params[idx]; idx += 1
        theta_b2 = params[idx]; idx += 1
        lambda_b1 = params[idx]; idx += 1
        lambda_b2 = params[idx]; idx += 1

        # Apply bridges for layer 1 with η_1
        eta1 = float(self.eta_schedule[0])
        for (p, q) in self.bridge_edges_bins[0]:
            self._apply_xy_exchange(theta=eta1 * theta_b1, p=p, q=q)
            self._apply_jastrow_pair(lam=eta1 * lambda_b1, p=p, q=q)
        for (p, q) in self.bridge_edges_bins[1]:
            self._apply_xy_exchange(theta=eta1 * theta_b2, p=p, q=q)
            self._apply_jastrow_pair(lam=eta1 * lambda_b2, p=p, q=q)

        # Deeper layers (ℓ = 2..L): alternating A/B with ρ echo
        for ell in range(2, self.layers + 1):
            # Matching exchanges for this layer
            matching = self.matchings[(ell + 0) % 2]  # alternate matchings
            match_angles: List = []
            for _ in range(len(matching)):
                match_angles.append(params[idx])
                idx += 1

            # Jmag + Jdist params
            jmag = params[idx]; idx += 1
            jdist_bins: List = [params[idx + b] for b in range(D)]
            idx += D

            # ρ_ℓ parameter (or default schedule)
            if self.trainable_rho:
                rho = params[idx]; idx += 1
            else:
                # rising schedule toward 1.0 if not trainable
                rho = 0.6 + 0.4 * (ell - 1) / max(1, self.layers - 1)

            # Layer type: even ell => A-layer; odd ell => B-layer
            is_A = (ell % 2 == 0)

            if is_A:
                # Forward exchanges
                for th, (p, q) in zip(match_angles, matching):
                    self._apply_xy_exchange(theta=th, p=p, q=q)
                # Jastrow (Jmag on CAS + Jdist bins)
                for p in self.cas_spatial:
                    for q in self.cas_spatial:
                        if p < q:
                            self._apply_jastrow_pair(lam=jmag, p=p, q=q)
                for (p, q) in self.all_spatial_pairs:
                    d = abs(p - q)
                    b = self._distance_bin_index(d)
                    self._apply_jastrow_pair(lam=jdist_bins[b], p=p, q=q)
                # Echo unwind of exchanges with factor ρ
                for th, (p, q) in zip(match_angles, matching):
                    self._apply_xy_exchange(theta=-rho * th, p=p, q=q)
            else:
                # B-layer: pre Jdist half, then exchanges, then Jdist echo with -rho scale
                for (p, q) in self.all_spatial_pairs:
                    d = abs(p - q)
                    b = self._distance_bin_index(d)
                    self._apply_jastrow_pair(lam=0.5 * jdist_bins[b], p=p, q=q)
                for th, (p, q) in zip(match_angles, matching):
                    self._apply_xy_exchange(theta=th, p=p, q=q)
                for (p, q) in self.all_spatial_pairs:
                    d = abs(p - q)
                    b = self._distance_bin_index(d)
                    self._apply_jastrow_pair(lam=-rho * 0.5 * jdist_bins[b], p=p, q=q)
                # Jmag always applied (non-echo) to stabilize CAS correlations
                for p in self.cas_spatial:
                    for q in self.cas_spatial:
                        if p < q:
                            self._apply_jastrow_pair(lam=jmag, p=p, q=q)

            # Bridges with annealing η_ℓ
            eta = float(self.eta_schedule[ell - 1])
            for (p, q) in self.bridge_edges_bins[0]:
                self._apply_xy_exchange(theta=eta * theta_b1, p=p, q=q)
                self._apply_jastrow_pair(lam=eta * lambda_b1, p=p, q=q)
            for (p, q) in self.bridge_edges_bins[1]:
                self._apply_xy_exchange(theta=eta * theta_b2, p=p, q=q)
                self._apply_jastrow_pair(lam=eta * lambda_b2, p=p, q=q)

        # idx should equal self.n_params if all slices are consumed
        _ = idx  # no-op to satisfy linters without touching params
