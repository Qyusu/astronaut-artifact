from typing import cast, Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CEUFFTv2(BaseVQEAnsatz):
    """CEU-FFT v2 ansatz with fermionic-swap FFT stages, screened XY layers,
    on-site Jastrow, sparse Laplacian Jastrow, and optional pair exchange.

    Notes
    - The ansatz is independent of the number of qubits; all structures are
      derived from the MolecularHamiltonian via get_* methods and scale with
      the active spatial orbital count.
    - Optional TFHD downfolding and F3 measurement are preprocessing/measurement
      concepts; this circuit implements the variational form compatible with them.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular hamiltonian
        layers (int, optional): number of main stack layers L. Defaults to 2.
        max_xy_degree (Optional[int], optional): degree cap for XY edges per orbital.
            If None, selected automatically from M_active. Defaults to None.
        include_pair (bool, optional): include a pair-exchange block in the first
            main layer (implemented as an additional OrbitalRotation on selected pairs).
            Defaults to True.
        pair_degree (int, optional): maximum neighbor distance used for pair exchange.
            Defaults to 1.
        include_jastrow (bool, optional): include sparse Laplacian Jastrow layers.
            Defaults to True.
        fft_stages (Optional[int], optional): number of FFT butterfly stages S. If None,
            set to 3 if M_active >= 16 else 2. Defaults to None.
        mapping (str, optional): fermion-to-qubit mapping label (informational).
            Defaults to "JW".
        ancilla_parity (bool, optional): placeholder for parity caching (not used here).
            Defaults to False.
        device_connectivity (str, optional): connectivity hint ("line" or "all").
            Used to schedule fswap routing; here informative only. Defaults to "line".
        enable_downfolding (bool, optional): placeholder flag for TFHD-lite preprocessing;
            not applied inside circuit. Defaults to False.
        spectator (bool, optional): include spectator ZZ echo around XY gates. Defaults to False.

    Example:
        Instantiate and call within a qnode by passing a parameter vector of length n_params.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        max_xy_degree: Optional[int] = None,
        include_pair: bool = True,
        pair_degree: int = 1,
        include_jastrow: bool = True,
        fft_stages: Optional[int] = None,
        mapping: str = "JW",
        ancilla_parity: bool = False,
        device_connectivity: str = "line",
        enable_downfolding: bool = False,
        spectator: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Available qubits from the Hamiltonian representation
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Infer spin-orbital and spatial-orbital counts conservatively using allowed getters
        n_spin_orb = 0
        try:
            n_spin_orb = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_spin_orb = 0
        if not n_spin_orb:
            try:
                n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
            except Exception:
                n_spin_orb = 0
        if not n_spin_orb:
            n_spin_orb = int(self.n_qubits)
        self.M_active: int = max(1, n_spin_orb // 2)  # number of spatial orbitals

        # Electrons (used for HF preparation)
        n_elec = 0
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = 0
        if not n_elec:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = 0
        self.n_electrons: int = max(0, min(n_elec, 2 * self.M_active))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        # Auto degree cap following practical heuristic
        if max_xy_degree is None:
            if self.M_active <= 6:
                self.max_xy_degree = 2
            elif self.M_active <= 12:
                self.max_xy_degree = 3
            else:
                self.max_xy_degree = 4
        else:
            self.max_xy_degree = max(1, int(max_xy_degree))
        self.include_pair: bool = bool(include_pair)
        self.pair_degree: int = max(0, int(pair_degree))
        self.include_jastrow: bool = bool(include_jastrow)
        if fft_stages is None:
            self.fft_stages: int = 3 if self.M_active >= 16 else 2
        else:
            self.fft_stages = max(1, int(fft_stages))
        self.mapping: str = str(mapping)
        self.ancilla_parity: bool = bool(ancilla_parity)
        self.device_connectivity: str = str(device_connectivity)
        self.enable_downfolding: bool = bool(enable_downfolding)
        self.spectator: bool = bool(spectator)

        # Precompute topology and parameter layout
        self._configure_topology_and_params()

    # ------------------------
    # Circuit definition
    # ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the CEU-FFT v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of length n_params.
                Do not reassign params; index into it to access angles.
        """
        # 0) Hartree-Fock state preparation (closed-shell interleaved ordering)
        self._prepare_hf_state()

        # 1) U_fiber: nearest-neighbor spin-locked Givens
        self._apply_fiber(params=params)

        # 2) U_core: guaranteed XY ring on NN (chain)
        self._apply_core(params=params)

        # 3) U_on: on-site Jastrow per spatial orbital
        self._apply_on_site(params=params)

        # 4) Main stack l = 1..L
        for l in range(self.layers):
            self._apply_xy_echo_layer(layer=l, params=params)
            if self.include_pair and l == 0:
                self._apply_pair_exchange(params=params)
            if self.include_jastrow:
                self._apply_jastrow_layer(layer=l, params=params)

        # 5) U_FFT^{fswap}: butterfly stages with fermionic-swap routing
        self._apply_fft(params=params)

        # 6) Optional symmetry projector is realized as tying; no explicit gate here

    # ------------------------
    # Internal helpers
    # ------------------------
    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _orbital_rotation(self, p: int, q: int, angle: float) -> None:
        # Spin-locked Givens between spatial orbitals p and q
        wires = [self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)]
        qml.OrbitalRotation(phi=angle, wires=wires)

    def _ising_zz_spatial(self, p: int, q: int, phi: float) -> None:
        # Apply commuting ZZ on both spins for a spatial pair
        qml.IsingZZ(phi=phi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
        qml.IsingZZ(phi=phi, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _prepare_hf_state(self) -> None:
        # Occupy first n_electrons spin-orbitals in interleaved (alpha,beta,...) order
        for w in range(min(self.n_electrons, 2 * self.M_active)):
            qml.PauliX(wires=w)

    # ------------------------
    # Topology and parameter bookkeeping
    # ------------------------
    def _configure_topology_and_params(self) -> None:
        M = self.M_active

        # Neighbor pairs for chain (no wrap)
        self.nn_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(M - 1)]

        # Screened XY edges by distance up to max_xy_degree
        edges = set()
        for p in range(M):
            for d in range(1, self.max_xy_degree + 1):
                q = p + d
                if q < M:
                    edges.add((p, q))
        self.xy_edges: List[Tuple[int, int]] = sorted(list(edges))
        self.distance_bins: List[int] = sorted({q - p for (p, q) in self.xy_edges})
        self.D_bins: int = len(self.distance_bins)
        self.dist_index: Dict[int, int] = {d: idx for idx, d in enumerate(self.distance_bins)}

        # Pair exchange edges limited by pair_degree
        pair_edges = set()
        if self.include_pair and self.pair_degree > 0:
            for p in range(M):
                for d in range(1, self.pair_degree + 1):
                    q = p + d
                    if q < M:
                        pair_edges.add((p, q))
        self.pair_edges: List[Tuple[int, int]] = sorted(list(pair_edges))

        # Parameter layout (flattened)
        # Order: fiber | core | on | [ per-layer: XY, alpha, (jastrow) ] | pair | fft
        offset = 0
        self._fiber_start = offset
        self._fiber_count = len(self.nn_pairs)  # one angle per NN pair
        offset += self._fiber_count

        self._core_start = offset
        self._core_count = len(self.nn_pairs)
        offset += self._core_count

        self._on_start = offset
        self._on_count = M  # on-site per spatial orbital
        offset += self._on_count

        self._xy_starts: List[int] = []
        self._xy_counts: List[int] = []
        self._alpha_starts: List[int] = []
        self._alpha_counts: List[int] = []
        self._jastrow_starts: List[int] = []
        self._jastrow_counts: List[int] = []
        for _ in range(self.layers):
            self._xy_starts.append(offset)
            self._xy_counts.append(len(self.xy_edges))
            offset += self._xy_counts[-1]

            self._alpha_starts.append(offset)
            self._alpha_counts.append(self.D_bins)
            offset += self._alpha_counts[-1]

            if self.include_jastrow:
                self._jastrow_starts.append(offset)
                self._jastrow_counts.append(self.D_bins)
                offset += self._jastrow_counts[-1]
            else:
                self._jastrow_starts.append(-1)
                self._jastrow_counts.append(0)

        self._pair_start = offset
        self._pair_count = len(self.pair_edges) if self.include_pair else 0
        offset += self._pair_count

        self._fft_start = offset
        self._fft_count = self.fft_stages
        offset += self._fft_count

        self.n_params = offset

    # ------------------------
    # Blocks
    # ------------------------
    def _apply_fiber(self, params: qml.numpy.ndarray) -> None:
        # Spin-locked Givens on nearest neighbors (two-color schedule implicit)
        for idx, (p, q) in enumerate(self.nn_pairs):
            angle = params[self._fiber_start + idx]
            self._orbital_rotation(p, q, angle)

    def _apply_core(self, params: qml.numpy.ndarray) -> None:
        # Core XY on nearest neighbors
        for idx, (p, q) in enumerate(self.nn_pairs):
            angle = params[self._core_start + idx]
            self._orbital_rotation(p, q, angle)

    def _apply_on_site(self, params: qml.numpy.ndarray) -> None:
        # On-site Jastrow: commuting ZZ across spins of the same spatial orbital
        for p in range(self.M_active):
            phi = params[self._on_start + p]
            qml.IsingZZ(phi=phi, wires=[self._alpha_wire(p), self._beta_wire(p)])

    def _apply_xy_echo_layer(self, layer: int, params: qml.numpy.ndarray) -> None:
        # Echoed XY: ZZ(alpha_d) -> OrbitalRotation(theta_pq) -> ZZ(-alpha_d)
        xy_base = self._xy_starts[layer]
        alpha_base = self._alpha_starts[layer]
        for e_idx, (p, q) in enumerate(self.xy_edges):
            theta = params[xy_base + e_idx]
            d = q - p
            a_idx = self.dist_index[d]
            alpha = params[alpha_base + a_idx]

            # optional spectator ZZ could be added here (disabled by default)
            self._ising_zz_spatial(p, q, alpha)
            self._orbital_rotation(p, q, theta)
            self._ising_zz_spatial(p, q, -alpha)

    def _apply_pair_exchange(self, params: qml.numpy.ndarray) -> None:
        # Implemented as an additional spin-locked Givens on selected pairs
        # (surrogate for a seniority-zero pair exchange block)
        if self._pair_count == 0:
            return
        for idx, (p, q) in enumerate(self.pair_edges):
            angle = params[self._pair_start + idx]
            self._orbital_rotation(p, q, angle)

    def _apply_jastrow_layer(self, layer: int, params: qml.numpy.ndarray) -> None:
        j_base = self._jastrow_starts[layer]
        if j_base < 0:
            return
        for (p, q) in self.xy_edges:
            d = q - p
            d_idx = self.dist_index[d]
            phi = params[j_base + d_idx]
            self._ising_zz_spatial(p, q, phi)

    def _apply_fft(self, params: qml.numpy.ndarray) -> None:
        # Fermionic-swap compiled butterfly stages
        kappa_base = self._fft_start
        for s in range(self.fft_stages):
            angle = params[kappa_base + s]
            stride = 1 << s
            block = 2 * stride
            for start in range(0, self.M_active, block):
                p = start
                q = start + stride
                if q >= self.M_active:
                    continue
                # Route q next to p via nearest-neighbor fermionic swaps
                # Move orbital at position q to position p+1
                for j in range(q - 1, p, -1):
                    # swap orbitals j and j+1 for both spins
                    qml.FermionicSWAP(phi=np.pi, wires=[self._alpha_wire(j), self._alpha_wire(j + 1)])
                    qml.FermionicSWAP(phi=np.pi, wires=[self._beta_wire(j), self._beta_wire(j + 1)])
                # Now apply local spin-locked Givens between (p) and (p+1, originally q)
                self._orbital_rotation(p, p + 1, angle)
                # Swap back to restore ordering
                for j in range(p + 1, q):
                    qml.FermionicSWAP(phi=np.pi, wires=[self._alpha_wire(j), self._alpha_wire(j + 1)])
                    qml.FermionicSWAP(phi=np.pi, wires=[self._beta_wire(j), self._beta_wire(j + 1)])
