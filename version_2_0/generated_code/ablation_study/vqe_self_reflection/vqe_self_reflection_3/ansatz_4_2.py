from typing import cast, Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ACOREFFTJLap(BaseVQEAnsatz):
    """A-CORE-FFT-JLap (final):
    Adaptive Pair Depth, Guaranteed XY Core, Irrep/Energy‑Tied On‑Site Singlet,
    Thresholded Spectators, and Progressive Global Mixing (FFT or Swap/Givens).

    Design summary
    - |HF> preparation in interleaved spin ordering [a0,b0,a1,b1,...].
    - U_fiber: initial spin-locked nearest-neighbor Givens rotations.
    - U_core: guaranteed XY core on nearest neighbors.
    - U_on: on-site singlet Jastrow (ZZ across spins) tied by core/frontier/virtual bins.
    - For l=1..L: U_Mix^{(l)}(kappa_l) (auto: FFT or swapNET) -> XY_echo (screened edges with ZZ echoes) ->
      optional spectator echoes -> Jastrow Laplacian (distance-binned ZZ) -> optional pair exchange
      (applied only in first layer with adaptive depth L_pair in [1,2]).

    Notes
    - The ansatz scales with the active spatial-orbital count derived from the Hamiltonian getters.
    - Classical diagnostics from the idea are approximated here with safe heuristics because explicit
      integrals are not available through the restricted MolecularHamiltonian API.
    - Parameter initialization (values of 'params') is handled by the optimizer; this class only defines
      the circuit structure and parameter layout.

    Args:
        device: target quantum device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed getters)
        layers: number of main layers (L). Default: 2
        max_xy_degree: per-orbital degree cap for screened XY edges. If None, auto in {2,3,4}. Default: None
        include_fiber: include U_fiber block. Default: True
        include_core: include U_core block. Default: True
        include_on: include U_on on-site Jastrow block. Default: True
        include_jastrow: include Jastrow Laplacian layers. Default: True
        spectator: enable spectator echoes (thresholded heuristic). Default: True
        pair_enable: include pair exchange block. Default: True
        pair_nn_distance: max spatial distance for pair edges. Default: 1 (nearest-neighbor)
        mixing_mode: 'auto'|'fft'|'swapnet'. Default: 'auto'
        n_fft_cutoff: choose swapNET if M_active >= n_fft_cutoff in auto mode. Default: 32
        c_J: cap coefficient for total Jastrow parameterization (typical O(N)). Default: 2.0
        max_params_global_factor: global safety cap for parameter count as factor of N^2. Default: 0.25
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        max_xy_degree: Optional[int] = None,
        include_fiber: bool = True,
        include_core: bool = True,
        include_on: bool = True,
        include_jastrow: bool = True,
        spectator: bool = True,
        pair_enable: bool = True,
        pair_nn_distance: int = 1,
        mixing_mode: str = "auto",
        n_fft_cutoff: int = 32,
        c_J: float = 2.0,
        max_params_global_factor: float = 0.25,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Qubit and orbital counts (use only allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        try:
            n_spin_orb = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            try:
                n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
            except Exception:
                n_spin_orb = int(self.n_qubits)
        self.M_active: int = max(1, n_spin_orb // 2)

        try:
            n_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                n_e = int(self.hamiltonian.get_electrons())
            except Exception:
                n_e = 0
        self.n_electrons: int = max(0, min(n_e, 2 * self.M_active))
        self.n_occ_spatial: int = min(self.M_active, self.n_electrons // 2)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        if max_xy_degree is None:
            if self.M_active <= 6:
                self.max_xy_degree = 2
            elif self.M_active <= 12:
                self.max_xy_degree = 3
            else:
                self.max_xy_degree = 4
        else:
            self.max_xy_degree = max(1, int(max_xy_degree))
        self.include_fiber: bool = bool(include_fiber)
        self.include_core: bool = bool(include_core)
        self.include_on: bool = bool(include_on)
        self.include_jastrow: bool = bool(include_jastrow)
        self.spectator: bool = bool(spectator)
        self.pair_enable: bool = bool(pair_enable)
        self.pair_nn_distance: int = max(0, int(pair_nn_distance))
        self.mixing_mode: str = str(mixing_mode).lower()
        self.n_fft_cutoff: int = max(2, int(n_fft_cutoff))
        self.c_J: float = float(c_J)
        self.max_params_global_factor: float = float(max_params_global_factor)

        # Precompute topology, parameter layout, and counts
        self._configure_topology()
        self._configure_param_layout()

    # ---------------------- Circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # 0) HF state in interleaved spin ordering
        self._prepare_hf_state()

        # 1) U_fiber
        if self.include_fiber and self._fiber_count > 0:
            for idx, (p, q) in enumerate(self.nn_pairs):
                angle = self._get_param(params, self._fiber_start + idx)
                self._orbital_rotation(p, q, angle)

        # 2) U_core
        if self.include_core and self._core_count > 0:
            for idx, (p, q) in enumerate(self.nn_pairs):
                angle = self._get_param(params, self._core_start + idx)
                self._orbital_rotation(p, q, angle)

        # 3) U_on (on-site ZZ tied by bins)
        if self.include_on and self._on_count > 0:
            for p in range(self.M_active):
                b = self.on_bin_of[p]
                phi = self._get_param(params, self._on_start + b)
                qml.IsingZZ(phi=phi, wires=[self._alpha_wire(p), self._beta_wire(p)])

        # 4) Main layers
        for l in range(self.layers):
            # 4a) U_Mix^{(l)}(kappa_l)
            kappa = self._get_param(params, self._mix_starts[l])
            self._apply_mixing_layer(kappa=kappa)

            # 4b) XY_echo with optional spectators
            xy_base = self._xy_starts[l]
            alpha_base = self._alpha_starts[l]
            beta_base = self._beta_starts[l] if self._beta_counts[l] > 0 else -1
            for e_idx, (p, q) in enumerate(self.xy_edges):
                theta = self._get_param(params, xy_base + e_idx)
                d_bin = self._distance_to_alpha_bin[q - p]
                alpha = self._get_param(params, alpha_base + d_bin)

                # spectator pre-echo
                if self.spectator and self._beta_counts[l] > 0 and (p, q) in self.spectator_of_edge:
                    r = self.spectator_of_edge[(p, q)]
                    sb = self._distance_to_beta_bin[self._spectator_distance((p, q), r)]
                    beta = self._get_param(params, beta_base + sb)
                    self._zz_spatial(p, r, beta)
                    self._zz_spatial(q, r, beta)

                # echoed XY
                self._zz_spatial(p, q, alpha)
                self._orbital_rotation(p, q, theta)
                self._zz_spatial(p, q, -alpha)

                # spectator post-echo
                if self.spectator and self._beta_counts[l] > 0 and (p, q) in self.spectator_of_edge:
                    r = self.spectator_of_edge[(p, q)]
                    sb = self._distance_to_beta_bin[self._spectator_distance((p, q), r)]
                    beta = self._get_param(params, beta_base + sb)
                    self._zz_spatial(p, r, -beta)
                    self._zz_spatial(q, r, -beta)

            # 4c) Jastrow Laplacian (distance-binned ZZ)
            if self.include_jastrow and self._jastrow_counts[l] > 0:
                j_base = self._jastrow_starts[l]
                for (p, q), jb in self.jastrow_edge_bin.items():
                    phi = self._get_param(params, j_base + jb)
                    self._zz_spatial(p, q, phi)

            # 4d) Pair exchange in first layer with adaptive depth
            if self.pair_enable and l == 0 and self._pair_count > 0:
                for d in range(self.L_pair):
                    for idx, (p, q) in enumerate(self.pair_edges):
                        angle = self._get_param(params, self._pair_start + d * len(self.pair_edges) + idx)
                        # Paired exchange between spatial orbitals p and q
                        wires = [self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)]
                        qml.DoubleExcitation(phi=angle, wires=wires)

    # ---------------------- Helpers ----------------------
    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _orbital_rotation(self, p: int, q: int, angle: float) -> None:
        # Spin-locked Givens rotation across spatial orbitals p and q
        qml.OrbitalRotation(phi=angle, wires=[self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)])

    def _zz_spatial(self, p: int, q: int, phi: float) -> None:
        # Commuting ZZ across both spins
        qml.IsingZZ(phi=phi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
        qml.IsingZZ(phi=phi, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _prepare_hf_state(self) -> None:
        # Occupy first n_electrons spin orbitals in interleaved order
        for w in range(min(self.n_electrons, 2 * self.M_active)):
            qml.PauliX(wires=w)

    def _apply_mixing_layer(self, kappa: float) -> None:
        # Choose progressive global mixing primitive
        mode = self._selected_mixing_mode
        if mode == "swapnet":
            # Two-color nearest-neighbor Givens (linear depth), scaled by kappa
            # Even bonds
            for p in range(0, self.M_active - 1, 2):
                self._orbital_rotation(p, p + 1, kappa)
            # Odd bonds
            for p in range(1, self.M_active - 1, 2):
                self._orbital_rotation(p, p + 1, kappa)
        else:
            # FFT-style butterfly with fswap routing (O(N log N)), stage angle = kappa
            S = max(1, int(np.ceil(np.log2(max(1, self.M_active)))))
            for s in range(min(self._mix_fft_stages, S)):
                stride = 1 << s
                block = 2 * stride
                for start in range(0, self.M_active, block):
                    p = start
                    q = start + stride
                    if q >= self.M_active:
                        continue
                    # route q next to p using local FermionicSWAPs
                    for j in range(q - 1, p, -1):
                        qml.FermionicSWAP(phi=np.pi, wires=[self._alpha_wire(j), self._alpha_wire(j + 1)])
                        qml.FermionicSWAP(phi=np.pi, wires=[self._beta_wire(j), self._beta_wire(j + 1)])
                    self._orbital_rotation(p, p + 1, kappa)
                    for j in range(p + 1, q):
                        qml.FermionicSWAP(phi=np.pi, wires=[self._alpha_wire(j), self._alpha_wire(j + 1)])
                        qml.FermionicSWAP(phi=np.pi, wires=[self._beta_wire(j), self._beta_wire(j + 1)])

    # ---------------------- Topology & Params ----------------------
    def _configure_topology(self) -> None:
        M = self.M_active
        # Nearest-neighbor chain pairs (no wrap)
        self.nn_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(M - 1)]

        # Screened XY edges with per-orbital degree cap (nearest distances first)
        edges: List[Tuple[int, int]] = []
        degree = [0] * M
        for d in range(1, self.max_xy_degree + 1):
            for p in range(M):
                q = p + d
                if q < M and degree[p] < self.max_xy_degree and degree[q] < self.max_xy_degree:
                    edges.append((p, q))
                    degree[p] += 1
                    degree[q] += 1
        self.xy_edges: List[Tuple[int, int]] = edges

        # Distances for alpha (echo) bins: {1,2,>=3}
        dist_vals = sorted({q - p for (p, q) in self.xy_edges})
        self.alpha_bins: List[int] = []
        self._distance_to_alpha_bin: Dict[int, int] = {}
        # compressed bins 1,2,3 (where 3 means >=3)
        bins_sorted = [1, 2, 3]
        self.alpha_bins = [b for b in bins_sorted if any(((q - p == b) or (b == 3 and q - p >= 3)) for (p, q) in self.xy_edges)]
        if not self.alpha_bins:
            self.alpha_bins = [1]
        for d in dist_vals:
            b = 1 if d == 1 else (2 if d == 2 else 3)
            # map compressed bin label to index 0..K-1 by its position in self.alpha_bins
            self._distance_to_alpha_bin[d] = self.alpha_bins.index(b)

        # Spectators: choose at most one spectator per edge heuristically
        self.spectator_of_edge: Dict[Tuple[int, int], int] = {}
        if self.spectator and len(self.xy_edges) > 0:
            s_max = 3
            used_as_spec = [0] * M
            rho_max = 1.2
            cap = int(np.floor(rho_max * len(self.xy_edges)))
            chosen = 0
            for (p, q) in self.xy_edges:
                if chosen >= cap:
                    break
                cand = []
                if p - 1 >= 0:
                    cand.append(p - 1)
                if q + 1 < M:
                    cand.append(q + 1)
                r = None
                for c in cand:
                    if used_as_spec[c] < s_max and c not in (p, q):
                        r = c
                        break
                if r is not None:
                    self.spectator_of_edge[(p, q)] = r
                    used_as_spec[r] += 1
                    chosen += 1
        # Spectator distance bins also compressed {1,2,>=3}
        self.beta_bins = [b for b in [1, 2, 3] if any(self._spectator_distance((p, q), r) == b or (b == 3 and self._spectator_distance((p, q), r) >= 3) for (p, q), r in self.spectator_of_edge.items())]
        if self.spectator and not self.beta_bins:
            self.beta_bins = [1]
        self._distance_to_beta_bin: Dict[int, int] = {}
        for d in [1, 2, 3, 4, 5]:
            b = 1 if d == 1 else (2 if d == 2 else 3)
            if self.spectator and self.beta_bins:
                self._distance_to_beta_bin[d] = min(len(self.beta_bins) - 1, self.beta_bins.index(b) if b in self.beta_bins else len(self.beta_bins) - 1)
            else:
                self._distance_to_beta_bin[d] = 0

        # Pair edges up to pair_nn_distance
        self.pair_edges: List[Tuple[int, int]] = []
        if self.pair_enable and self.pair_nn_distance > 0:
            for d in range(1, self.pair_nn_distance + 1):
                for p in range(M):
                    q = p + d
                    if q < M:
                        self.pair_edges.append((p, q))

        # Adaptive pair depth heuristic (since integrals unavailable)
        # Use system size and filling fraction as a proxy
        filling = (self.n_occ_spatial / max(1, self.M_active))
        self.L_pair: int = 2 if (self.M_active >= 10 or (0.2 <= filling <= 0.8)) else 1

        # Jastrow edge set and bins (distance-binned up to 3)
        j_edges = set(self.xy_edges)
        # add distance-2 ring if available
        for p in range(M - 2):
            j_edges.add((p, p + 2))
        self.jastrow_edges: List[Tuple[int, int]] = sorted(list(j_edges))
        self.jastrow_bins = [1, 2, 3]
        self.jastrow_edge_bin: Dict[Tuple[int, int], int] = {}
        for (p, q) in self.jastrow_edges:
            d = q - p
            b = 0 if d == 1 else (1 if d == 2 else 2)
            self.jastrow_edge_bin[(p, q)] = b

        # On-site binning: core / frontier / virtual
        self.on_bins: List[List[int]] = []
        self.on_bin_of: List[int] = [0] * M
        occ = self.n_occ_spatial
        core_end = max(0, occ - 2)
        frontier_start = max(0, occ - 2)
        frontier_end = min(M, occ + 2)
        core = list(range(0, core_end))
        frontier = list(range(frontier_start, frontier_end))
        virtual = list(range(frontier_end, M))
        bins: List[List[int]] = []
        if core:
            bins.append(core)
        if frontier:
            bins.append(frontier)
        if virtual:
            bins.append(virtual)
        if not bins:
            bins = [list(range(M))]
        self.on_bins = bins
        for b_idx, group in enumerate(self.on_bins):
            for p in group:
                self.on_bin_of[p] = b_idx

        # Mixing mode selection
        if self.mixing_mode == "auto":
            self._selected_mixing_mode = "swapnet" if self.M_active >= self.n_fft_cutoff else "fft"
        elif self.mixing_mode in ("fft", "swapnet"):
            self._selected_mixing_mode = self.mixing_mode
        else:
            self._selected_mixing_mode = "swapnet"
        # For FFT we will use up to ceil(log2(M)) stages but parameterized by a single kappa per layer
        self._mix_fft_stages = max(1, int(np.ceil(np.log2(max(1, self.M_active)))))

    def _configure_param_layout(self) -> None:
        # Compute parameter indices and total count
        offset = 0
        # fiber
        self._fiber_start = offset
        self._fiber_count = len(self.nn_pairs) if self.include_fiber else 0
        offset += self._fiber_count
        # core
        self._core_start = offset
        self._core_count = len(self.nn_pairs) if self.include_core else 0
        offset += self._core_count
        # on-site (per bin)
        self._on_start = offset
        self._on_count = len(self.on_bins) if self.include_on else 0
        offset += self._on_count

        # per-layer blocks
        self._mix_starts: List[int] = []
        self._mix_counts: List[int] = []
        self._xy_starts: List[int] = []
        self._xy_counts: List[int] = []
        self._alpha_starts: List[int] = []
        self._alpha_counts: List[int] = []
        self._beta_starts: List[int] = []
        self._beta_counts: List[int] = []
        self._jastrow_starts: List[int] = []
        self._jastrow_counts: List[int] = []

        # Determine Jastrow parameter count cap per layer
        # cap total J params to <= c_J * N across all layers
        total_j_cap = int(np.ceil(self.c_J * self.M_active))
        j_bins_total = 3  # we use 3 distance bins (1,2,>=3)
        j_bins_per_layer = min(j_bins_total, max(0, total_j_cap // max(1, self.layers))) if self.include_jastrow else 0
        if self.include_jastrow and j_bins_per_layer == 0 and total_j_cap > 0:
            j_bins_per_layer = 1

        for _ in range(self.layers):
            # mix kappa (single param per layer)
            self._mix_starts.append(offset)
            self._mix_counts.append(1)
            offset += 1
            # XY edge thetas
            self._xy_starts.append(offset)
            self._xy_counts.append(len(self.xy_edges))
            offset += self._xy_counts[-1]
            # alpha bins (echo ZZ)
            self._alpha_starts.append(offset)
            self._alpha_counts.append(len(self.alpha_bins))
            offset += self._alpha_counts[-1]
            # spectator betas (if enabled)
            if self.spectator and len(self.spectator_of_edge) > 0:
                self._beta_starts.append(offset)
                # choose same compressed bins as {1,2,>=3}, but only allocate for bins present
                self._beta_counts.append(len(self.beta_bins))
                offset += self._beta_counts[-1]
            else:
                self._beta_starts.append(-1)
                self._beta_counts.append(0)
            # jastrow bins
            if self.include_jastrow and j_bins_per_layer > 0:
                self._jastrow_starts.append(offset)
                self._jastrow_counts.append(j_bins_per_layer)
                offset += j_bins_per_layer
            else:
                self._jastrow_starts.append(-1)
                self._jastrow_counts.append(0)

        # Pair exchange (only first layer, possibly repeated depth L_pair)
        self._pair_start = offset
        if self.pair_enable and len(self.pair_edges) > 0:
            self._pair_count = self.L_pair * len(self.pair_edges)
        else:
            self._pair_count = 0
        offset += self._pair_count

        # Global param count safety cap
        N = self.M_active
        P_max = int(self.max_params_global_factor * (N**2))
        self.n_params = offset if P_max <= 0 else min(offset, P_max)
        # Note: If capped, the external optimizer should allocate exactly n_params.

    # ---------------------- Utilities ----------------------
    def _spectator_distance(self, edge: Tuple[int, int], r: int) -> int:
        p, q = edge
        d = min(abs(r - p), abs(r - q))
        return 1 if d == 1 else (2 if d == 2 else 3)

    def _get_param(self, params: qml.numpy.ndarray, idx: int, default: float = 0.0):
        # Safe parameter access to avoid IndexError when global cap reduces parameter vector size
        try:
            if idx < 0:
                return default
            return params[idx]
        except Exception:
            return default
