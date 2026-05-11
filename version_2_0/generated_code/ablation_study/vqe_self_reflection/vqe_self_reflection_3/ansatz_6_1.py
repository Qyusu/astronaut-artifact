from typing import cast, List, Tuple, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as qnp


class EdgeEchoOVPRingFrozenFirstV2(BaseVQEAnsatz):
    """EDGE-ECHO OV+PRing (Frozen-First) — refined v2 with Density Mixtures.

    This ansatz follows the frozen-first architecture with:
      U_fiber -> U_core (two-color NN XY, untied) -> U_OV (occupied-virtual, binned)
      -> U_XY-echo^(1) (per-edge) -> U_pair^(1) (seniority-zero pairs)
      -> U_JLap^(1) (Jastrow ZZ) -> [Density screened layer l=2: U_AXY^(2) · U_pair^(2) · U_JLap^(2)]

    The design is independent of the number of qubits. All hyperparameters have
    defaults chosen to be broadly accurate and trainable, with density mixture
    enabled for the screened layer by default (K=2 sub-unitaries).

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        fiber_layers (int, optional): number of Givens-style (SingleExcitation) layers up front. Default: 1
        use_density_mixture (bool, optional): enable density mixture on the screened (l=2) block. Default: True
        K (int, optional): number of sub-unitary variants for the density mixture. Default: 2
        selected_subunitary (int, optional): which sub-unitary index to execute (0..K-1). Default: 0
        delta_xy (int, optional): degree cap per node for screened XY edges. Default: 2
        delta_j (int, optional): degree cap per node for screened ZZ (Jastrow) edges in layer 2. Default: 2
        ov_degree (int, optional): per-occupied OV connections to closest virtuals. Default: 1
        max_range (int or None, optional): maximum ring distance considered for screened edges. If None, set to min(3, n_qubits//2). Default: None
        echo_bins (int, optional): number of distance bins for echo ZZ angles in layer 1. Default: 2
        anisotropic_xy_l2 (bool, optional): use anisotropic split (XX, YY) parameters per bin in layer 2. If False, share one angle. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        fiber_layers: int = 1,
        use_density_mixture: bool = True,
        K: int = 2,
        selected_subunitary: int = 0,
        delta_xy: int = 2,
        delta_j: int = 2,
        ov_degree: int = 1,
        max_range: int | None = None,
        echo_bins: int = 2,
        anisotropic_xy_l2: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        if self.n_electrons > self.n_qubits:
            # Clamp if electrons exceed available qubits (safety)
            self.n_electrons = self.n_qubits

        # Hyperparameters
        self.fiber_layers: int = max(0, int(fiber_layers))
        self.use_density_mixture: bool = bool(use_density_mixture)
        self.K: int = max(1, int(K))
        self.selected_subunitary: int = int(selected_subunitary) % self.K
        self.delta_xy: int = max(0, int(delta_xy))
        self.delta_j: int = max(0, int(delta_j))
        self.ov_degree: int = max(0, int(ov_degree))
        self.anisotropic_xy_l2: bool = bool(anisotropic_xy_l2)

        # Derived structural parameters
        if self.n_qubits <= 1:
            self._max_range: int = 0
        else:
            default_range = max(1, min(3, self.n_qubits // 2))
            self._max_range: int = int(default_range if max_range is None else max(0, min(int(max_range), self.n_qubits // 2)))

        # Binning counts (distance-based)
        self.echo_bins: int = max(1, int(min(echo_bins, max(1, self._max_range)) if self._max_range > 0 else 1))
        # For screened layer, use one bin per distance up to max_range (fine-grained by default)
        self.screen_bins: int = self._max_range if self._max_range > 0 else 1
        # OV uses same number of bins as screened by default
        self.ov_bins: int = self.screen_bins
        # Jastrow(1) bins: 2 bins if possible, else 1
        self.j1_bins: int = 1 if self._max_range == 0 else min(2, self.screen_bins)

        # Precompute graph structures
        self.edges_even, self.edges_odd = self._build_two_color_ring_edges()
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges_unique()
        self.pair_edges_spin: List[Tuple[int, int]] = self._build_spin_locked_pairs()
        self.ov_edges: List[Tuple[int, int, int]] = self._build_ov_edges()
        # Screened edges by bin (distance) and color for commuting blocks in layer 2
        self.screened_edges_by_bin_color: Dict[int, Dict[int, List[Tuple[int, int]]]] = self._build_screened_edges_by_bin_color()

        # Parameter counting
        self._fiber_param_count = 2 * self.fiber_layers  # even/odd per layer
        self._core_param_count = len(self.edges_even) + len(self.edges_odd)  # untied per-edge
        self._ov_param_count = self.ov_bins  # tied by OV distance bins
        self._echo_alpha_param_count = self.echo_bins  # tied by distance bins
        self._xy_echo_theta1_param_count = len(self.ring_edges)  # per-edge untied
        self._pair1_param_count = 1  # single shared pair angle in layer 1
        self._j1_param_count = self.j1_bins  # binned ZZ angles in layer 1

        # Layer 2 (screened) block per sub-unitary k
        self._l2_bins = max(1, self.screen_bins)
        self._l2_xy_params_per_bin = 2 if self.anisotropic_xy_l2 else 1
        self._l2_xy_param_count = self._l2_bins * self._l2_xy_params_per_bin
        self._l2_pair_param_count = 1
        self._l2_j_param_count = self._l2_bins
        self._l2_block_param_count = self._l2_xy_param_count + self._l2_pair_param_count + self._l2_j_param_count
        self._K_eff = self.K if self.use_density_mixture else 1

        self.n_params = (
            self._fiber_param_count
            + self._core_param_count
            + self._ov_param_count
            + self._echo_alpha_param_count
            + self._xy_echo_theta1_param_count
            + self._pair1_param_count
            + self._j1_param_count
            + self._K_eff * self._l2_block_param_count
        )

    # ------------------------ Helpers: graph and bins ------------------------
    def _canonical_pair(self, i: int, j: int) -> Tuple[int, int]:
        return (i, j) if i < j else (j, i)

    def _ring_distance(self, i: int, j: int) -> int:
        if self.n_qubits == 0:
            return 0
        d = abs(i - j)
        return min(d, self.n_qubits - d)

    def _distance_bin(self, d: int, n_bins: int) -> int:
        if self._max_range <= 1 or n_bins <= 1:
            return 0
        # Map distances 1..max_range to bins 0..n_bins-1 uniformly
        d = max(1, min(d, self._max_range))
        # Avoid floating issues with small integers
        edges = qnp.linspace(1, self._max_range + 1e-9, n_bins + 1)
        for b in range(n_bins):
            if edges[b] <= d < edges[b + 1]:
                return b
        return n_bins - 1

    def _build_two_color_ring_edges(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even_edges: List[Tuple[int, int]] = []
        odd_edges: List[Tuple[int, int]] = []
        n = self.n_qubits
        if n <= 1:
            return even_edges, odd_edges
        seen = set()
        # Even color: (0,1), (2,3), ... wrapping
        for i in range(0, n, 2):
            j = (i + 1) % n
            if i == j:
                continue
            e = self._canonical_pair(i, j)
            if e not in seen:
                even_edges.append(e)
                seen.add(e)
        # Odd color: (1,2), (3,4), ... wrapping
        for i in range(1, n, 2):
            j = (i + 1) % n
            if i == j:
                continue
            e = self._canonical_pair(i, j)
            if e not in seen:
                odd_edges.append(e)
                seen.add(e)
        return even_edges, odd_edges

    def _build_ring_edges_unique(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        n = self.n_qubits
        if n <= 1:
            return edges
        seen = set()
        for i in range(n):
            j = (i + 1) % n
            if i == j:
                continue
            e = self._canonical_pair(i, j)
            if e not in seen:
                edges.append(e)
                seen.add(e)
        return edges

    def _build_spin_locked_pairs(self) -> List[Tuple[int, int]]:
        # Pairs (2k, 2k+1) emulate alpha/beta pairs under interleaved spin ordering
        pairs: List[Tuple[int, int]] = []
        for k in range(0, self.n_qubits, 2):
            i = k
            j = k + 1
            if j < self.n_qubits:
                pairs.append((i, j))
        return pairs

    def _build_ov_edges(self) -> List[Tuple[int, int, int]]:
        # Occupied orbitals: first n_electrons; virtuals: rest.
        edges: List[Tuple[int, int, int]] = []
        n = self.n_qubits
        if n <= 1 or self.n_electrons <= 0 or self.n_electrons >= n:
            return edges
        occ = list(range(self.n_electrons))
        virt = list(range(self.n_electrons, n))
        for i in occ:
            # rank virtuals by ring distance and pick up to ov_degree
            v_sorted = sorted(virt, key=lambda a: self._ring_distance(i, a))
            for a in v_sorted[: self.ov_degree]:
                d = self._ring_distance(i, a)
                b = self._distance_bin(d, max(1, self.ov_bins))
                p, q = self._canonical_pair(i, a)
                edges.append((p, q, b))
        return edges

    def _build_screened_edges_by_bin_color(self) -> Dict[int, Dict[int, List[Tuple[int, int]]]]:
        # Build disjoint-commuting colored edge sets per distance bin up to max_range
        res: Dict[int, Dict[int, List[Tuple[int, int]]]] = {}
        n = self.n_qubits
        if n <= 1 or self._max_range == 0:
            res[0] = {0: [], 1: []}
            return res
        # Degree cap tracking per node
        deg_xy = [0] * n
        for d in range(1, self._max_range + 1):
            bin_idx = self._distance_bin(d, max(1, self.screen_bins)) if self.screen_bins > 1 else 0
            res.setdefault(bin_idx, {0: [], 1: []})
            # Generate unique pairs at distance d
            candidates: List[Tuple[int, int]] = []
            for i in range(n):
                j = (i + d) % n
                if i == j:
                    continue
                e = self._canonical_pair(i, j)
                candidates.append(e)
            # Deduplicate
            cand_unique = sorted(list(set(candidates)))
            # Add respecting degree caps and color (parity of min index)
            for (u, v) in cand_unique:
                if self.delta_xy > 0 and (deg_xy[u] >= self.delta_xy or deg_xy[v] >= self.delta_xy):
                    continue
                color = (min(u, v) % 2)
                res[bin_idx][color].append((u, v))
                deg_xy[u] += 1
                deg_xy[v] += 1
        # Ensure bins exist
        for b in range(max(1, self.screen_bins)):
            res.setdefault(b, {0: [], 1: []})
        return res

    # ------------------------------- Circuit -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EDGE-ECHO OV+PRing (Frozen-First) — refined v2 ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters (shape: (n_params,)).
                The 'params' argument is directly updated by the optimization library.
                Do not reassign or modify 'params' itself.
        """
        # 0) Prepare HF state |HF> by flipping first n_electrons qubits to |1>
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

        # Parameter pointer
        p = 0

        # 1) U_fiber: Givens-like nearest-neighbor rotations using SingleExcitation
        for _ in range(self.fiber_layers):
            if self.n_qubits >= 2:
                gamma_even = params[p]
                p += 1
                for (i, j) in self.edges_even:
                    qml.SingleExcitation(phi=gamma_even, wires=[i, j])
                gamma_odd = params[p]
                p += 1
                for (i, j) in self.edges_odd:
                    qml.SingleExcitation(phi=gamma_odd, wires=[i, j])
            else:
                # still increment parameters to keep consistent pointer
                p += 2

        # 2) U_core: two-color NN XY, de-tied (per-edge independent angles)
        # even color
        for (i, j) in self.edges_even:
            theta = params[p]
            p += 1
            qml.IsingXX(phi=theta, wires=[i, j])
            qml.IsingYY(phi=theta, wires=[i, j])
        # odd color
        for (i, j) in self.edges_odd:
            theta = params[p]
            p += 1
            qml.IsingXX(phi=theta, wires=[i, j])
            qml.IsingYY(phi=theta, wires=[i, j])

        # 3) U_OV: occupied->virtual XY edges (angles tied per OV distance bin)
        if self._ov_param_count > 0:
            ov_thetas = []
            for _ in range(self.ov_bins):
                ov_thetas.append(params[p])
                p += 1
            for (u, v, b) in self.ov_edges:
                theta_bin = ov_thetas[b if b < len(ov_thetas) else -1]
                qml.IsingXX(phi=theta_bin, wires=[u, v])
                qml.IsingYY(phi=theta_bin, wires=[u, v])

        # 4) U_XY-echo^(1): ZZ(alpha_bin) · XXYY(theta_edge) · ZZ(-alpha_bin)
        echo_alphas = []
        for _ in range(self.echo_bins):
            echo_alphas.append(params[p])
            p += 1
        for (i, j) in self.ring_edges:
            d = self._ring_distance(i, j)
            b = self._distance_bin(d, self.echo_bins)
            theta_edge = params[p]
            p += 1
            alpha = echo_alphas[b if b < len(echo_alphas) else -1]
            qml.IsingZZ(phi=alpha, wires=[i, j])
            qml.IsingXX(phi=theta_edge, wires=[i, j])
            qml.IsingYY(phi=theta_edge, wires=[i, j])
            qml.IsingZZ(phi=-alpha, wires=[i, j])

        # 5) U_pair^(1): seniority-zero pair generator on spin-locked pairs (shared angle)
        phi_pair1 = params[p]
        p += 1
        for (i, j) in self.pair_edges_spin:
            qml.IsingXX(phi=phi_pair1, wires=[i, j])
            qml.IsingYY(phi=phi_pair1, wires=[i, j])

        # 6) U_JLap^(1): ZZ Jastrow with distance bins
        j1_phis = []
        for _ in range(self.j1_bins):
            j1_phis.append(params[p])
            p += 1
        for (i, j) in self.ring_edges:
            d = self._ring_distance(i, j)
            b = self._distance_bin(d, self.j1_bins)
            phi = j1_phis[b if b < len(j1_phis) else -1]
            qml.IsingZZ(phi=phi, wires=[i, j])

        # 7) Screened layer l=2 with optional density mixture (K sub-unitaries)
        if self._l2_block_param_count > 0:
            # Base pointer for the mixture block
            base_block_start = p
            total_block_span = self._K_eff * self._l2_block_param_count
            # Select which sub-unitary is active
            active_k = (self.selected_subunitary % self._K_eff) if self._K_eff > 0 else 0
            k_start = base_block_start + active_k * self._l2_block_param_count
            idx = k_start

            # l=2 XY parameters (per bin; anisotropic optional)
            l2_theta_x = []
            l2_theta_y = []
            for _ in range(self._l2_bins):
                l2_theta_x.append(params[idx])
                idx += 1
            if self.anisotropic_xy_l2:
                for _ in range(self._l2_bins):
                    l2_theta_y.append(params[idx])
                    idx += 1
            else:
                # share with theta_x
                l2_theta_y = l2_theta_x

            # l=2 pair parameter
            l2_phi_pair = params[idx]
            idx += 1

            # l=2 Jastrow ZZ parameters (per bin)
            l2_phi_j = []
            for _ in range(self._l2_bins):
                l2_phi_j.append(params[idx])
                idx += 1

            # Apply l=2 screened AXY in commuting color blocks, per bin
            for b in range(self._l2_bins):
                edges_color0 = self.screened_edges_by_bin_color.get(b, {}).get(0, [])
                edges_color1 = self.screened_edges_by_bin_color.get(b, {}).get(1, [])
                # color 0
                for (i, j) in edges_color0:
                    qml.IsingXX(phi=l2_theta_x[b], wires=[i, j])
                    qml.IsingYY(phi=l2_theta_y[b], wires=[i, j])
                # color 1
                for (i, j) in edges_color1:
                    qml.IsingXX(phi=l2_theta_x[b], wires=[i, j])
                    qml.IsingYY(phi=l2_theta_y[b], wires=[i, j])

            # Apply l=2 pair block
            for (i, j) in self.pair_edges_spin:
                qml.IsingXX(phi=l2_phi_pair, wires=[i, j])
                qml.IsingYY(phi=l2_phi_pair, wires=[i, j])

            # Apply l=2 Jastrow ZZ per bin on ring edges according to distance
            for (i, j) in self.ring_edges:
                d = self._ring_distance(i, j)
                b = self._distance_bin(d, self._l2_bins)
                qml.IsingZZ(phi=l2_phi_j[b], wires=[i, j])

            # Advance pointer past the entire mixture parameter span (all K blocks)
            p = base_block_start + total_block_span

        # No measurements here; expectation is handled by the VQE driver.
