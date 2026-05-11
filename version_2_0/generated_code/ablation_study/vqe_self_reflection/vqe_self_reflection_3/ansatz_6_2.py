from typing import cast, List, Tuple, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as qnp


class EdgeEchoOVPRingAXY2PairEchoFinal(BaseVQEAnsatz):
    """EDGE-ECHO OV+PRing (AXY-2 + Pair-Echo) — Final Refinement.

    Topology (frozen-first core + refined screened layer):
      U_fiber -> U_core(two-color NN XY, untied) -> U_OV(binned) -> U_XY-echo^(1)
      -> U_pair-echo^(1) -> U_JLap^(1) -> [l=2: U_AXY^(2) (anisotropic, binned, colored)
      -> U_pair^(2) -> U_JLap^(2)] -> optional U_boost.

    The ansatz works for any number of qubits and sets practical defaults aimed at
    strong accuracy and trainability.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (uses only get_* methods)
        fiber_layers (int): number of initial Givens-like layers. Default: 1
        delta_xy2 (int): degree cap per node for screened AXY layer (l=2). Default: 2
        delta_j2 (int): degree cap per node for screened Jastrow layer (l=2). Default: 2
        ov_degree (int): per-occupied OV connections to closest virtuals. Default: 1
        max_range (int|None): max ring distance considered for screened layers; None -> min(3, n_qubits//2). Default: None
        echo_bins (int): distance bins for XY echo ZZ angles in layer 1. Default: 1
        pair_echo_bins (int): bins for pair-echo ZZ angles in layer 1. Default: 1
        j1_bins (int|None): bins for Jastrow layer 1; None -> min(2, screen_bins). Default: None
        anisotropic_xy_l2 (bool): if True, split XX/YY params per bin in layer 2. Default: True
        use_boost (bool): enable final shallow boost wrapper. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        fiber_layers: int = 1,
        delta_xy2: int = 2,
        delta_j2: int = 2,
        ov_degree: int = 1,
        max_range: int | None = None,
        echo_bins: int = 1,
        pair_echo_bins: int = 1,
        j1_bins: int | None = None,
        anisotropic_xy_l2: bool = True,
        use_boost: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes (only via allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        if self.n_electrons > self.n_qubits:
            self.n_electrons = self.n_qubits

        # Hyperparameters
        self.fiber_layers: int = max(0, int(fiber_layers))
        self.delta_xy2: int = max(0, int(delta_xy2))
        self.delta_j2: int = max(0, int(delta_j2))
        self.ov_degree: int = max(0, int(ov_degree))
        self.anisotropic_xy_l2: bool = bool(anisotropic_xy_l2)
        self.use_boost: bool = bool(use_boost)

        # Derived distances and binning
        if self.n_qubits <= 1:
            self._max_range: int = 0
        else:
            default_range = max(1, min(3, self.n_qubits // 2))
            self._max_range = int(default_range if max_range is None else max(0, min(int(max_range), self.n_qubits // 2)))

        self.echo_bins: int = max(1, int(echo_bins))
        self.pair_echo_bins: int = max(1, int(pair_echo_bins))
        self.screen_bins: int = self._max_range if self._max_range > 0 else 1
        self.ov_bins: int = self.screen_bins
        self.j1_bins: int = (min(2, self.screen_bins) if j1_bins is None else max(1, int(j1_bins)))

        # Precompute geometry: ring and colorings
        self.edges_even, self.edges_odd = self._build_two_color_ring_edges()
        self.ring_edges = self._build_ring_edges_unique()
        self.pair_edges_spin = self._build_spin_locked_pairs()
        self.ov_edges = self._build_ov_edges()
        self.screened_edges_by_bin_color = self._build_screened_edges_by_bin_color()

        # Parameter counting
        self._fiber_param_count = 2 * self.fiber_layers  # even/odd per layer
        self._core_param_count = len(self.edges_even) + len(self.edges_odd)  # per-edge untied
        self._ov_param_count = self.ov_bins  # tied per OV distance bin
        self._xy_echo_alpha_param_count = self.echo_bins  # tied by distance bins
        self._xy_echo_theta1_param_count = len(self.ring_edges)  # per NN edge untied
        self._pair_echo_zeta_param_count = self.pair_echo_bins  # pair echo ZZ bins
        self._pair1_param_count = 1  # shared pair varphi in layer 1
        self._j1_param_count = self.j1_bins  # Jastrow1 bins

        # Layer 2: anisotropic AXY per bin + single pair angle + Jastrow per bin
        self._l2_bins = max(1, self.screen_bins)
        self._l2_xy_params_per_bin = 2 if self.anisotropic_xy_l2 else 1
        self._l2_xy_param_count = self._l2_bins * self._l2_xy_params_per_bin
        self._l2_pair_param_count = 1
        self._l2_j_param_count = self._l2_bins

        # Boost wrapper (2 shared angles: RX, RZ)
        self._boost_param_count = 2 if self.use_boost else 0

        self.n_params = (
            self._fiber_param_count
            + self._core_param_count
            + self._ov_param_count
            + self._xy_echo_alpha_param_count
            + self._xy_echo_theta1_param_count
            + self._pair_echo_zeta_param_count
            + self._pair1_param_count
            + self._j1_param_count
            + self._l2_xy_param_count
            + self._l2_pair_param_count
            + self._l2_j_param_count
            + self._boost_param_count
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
        if n_bins <= 1 or self._max_range <= 1:
            return 0
        d = max(1, min(d, self._max_range))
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
        for i in range(0, n, 2):
            j = (i + 1) % n
            if i == j:
                continue
            e = self._canonical_pair(i, j)
            if e not in seen:
                even_edges.append(e)
                seen.add(e)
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
        pairs: List[Tuple[int, int]] = []
        for k in range(0, self.n_qubits, 2):
            i = k
            j = k + 1
            if j < self.n_qubits:
                pairs.append((i, j))
        return pairs

    def _build_ov_edges(self) -> List[Tuple[int, int, int]]:
        edges: List[Tuple[int, int, int]] = []
        n = self.n_qubits
        if n <= 1 or self.n_electrons <= 0 or self.n_electrons >= n:
            return edges
        occ = list(range(self.n_electrons))
        virt = list(range(self.n_electrons, n))
        for i in occ:
            v_sorted = sorted(virt, key=lambda a: self._ring_distance(i, a))
            for a in v_sorted[: self.ov_degree]:
                d = self._ring_distance(i, a)
                b = self._distance_bin(d, max(1, self.ov_bins))
                p, q = self._canonical_pair(i, a)
                edges.append((p, q, b))
        return edges

    def _build_screened_edges_by_bin_color(self) -> Dict[int, Dict[int, List[Tuple[int, int]]]]:
        res: Dict[int, Dict[int, List[Tuple[int, int]]]] = {}
        n = self.n_qubits
        if n <= 1 or self._max_range == 0:
            res[0] = {0: [], 1: []}
            return res
        deg_xy = [0] * n
        for d in range(1, self._max_range + 1):
            bin_idx = self._distance_bin(d, max(1, self.screen_bins)) if self.screen_bins > 1 else 0
            if bin_idx not in res:
                res[bin_idx] = {0: [], 1: []}
            candidates: List[Tuple[int, int]] = []
            for i in range(n):
                j = (i + d) % n
                if i == j:
                    continue
                candidates.append(self._canonical_pair(i, j))
            for (u, v) in sorted(set(candidates)):
                if self.delta_xy2 > 0 and (deg_xy[u] >= self.delta_xy2 or deg_xy[v] >= self.delta_xy2):
                    continue
                color = (min(u, v) % 2)
                res[bin_idx][color].append((u, v))
                deg_xy[u] += 1
                deg_xy[v] += 1
        for b in range(max(1, self.screen_bins)):
            res.setdefault(b, {0: [], 1: []})
        return res

    # ------------------------------- Circuit -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EDGE-ECHO OV+PRing (AXY-2 + Pair-Echo) ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized (shape: (n_params,)).
        """
        # Prepare Hartree-Fock |HF> (fill first n_electrons)
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

        p = 0

        # U_fiber: Givens-like nearest-neighbor SingleExcitation, two-color per layer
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
                p += 2  # keep pointer consistent

        # U_core: two-color NN XY (per-edge untied)
        for (i, j) in self.edges_even:
            theta = params[p]
            p += 1
            qml.IsingXX(phi=theta, wires=[i, j])
            qml.IsingYY(phi=theta, wires=[i, j])
        for (i, j) in self.edges_odd:
            theta = params[p]
            p += 1
            qml.IsingXX(phi=theta, wires=[i, j])
            qml.IsingYY(phi=theta, wires=[i, j])

        # U_OV: occupied->virtual XY, angles tied per OV distance bin
        if self._ov_param_count > 0:
            ov_thetas = []
            for _ in range(self.ov_bins):
                ov_thetas.append(params[p])
                p += 1
            for (u, v, b) in self.ov_edges:
                theta_bin = ov_thetas[b if b < len(ov_thetas) else -1]
                qml.IsingXX(phi=theta_bin, wires=[u, v])
                qml.IsingYY(phi=theta_bin, wires=[u, v])

        # U_XY-echo^(1): ZZ(alpha_bin) · XXYY(theta_edge) · ZZ(-alpha_bin)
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

        # U_pair-echo^(1): ZZ(zeta_bin) · XXYY(varphi_shared) · ZZ(-zeta_bin) on spin-locked pairs
        zetas = []
        for _ in range(self.pair_echo_bins):
            zetas.append(params[p])
            p += 1
        varphi_pair1 = params[p]
        p += 1
        for (i, j) in self.pair_edges_spin:
            d = self._ring_distance(i, j)
            b = self._distance_bin(d, self.pair_echo_bins)
            zeta = zetas[b if b < len(zetas) else -1]
            qml.IsingZZ(phi=zeta, wires=[i, j])
            qml.IsingXX(phi=varphi_pair1, wires=[i, j])
            qml.IsingYY(phi=varphi_pair1, wires=[i, j])
            qml.IsingZZ(phi=-zeta, wires=[i, j])

        # U_JLap^(1): ZZ Jastrow per distance bin over ring edges
        j1_phis = []
        for _ in range(self.j1_bins):
            j1_phis.append(params[p])
            p += 1
        for (i, j) in self.ring_edges:
            d = self._ring_distance(i, j)
            b = self._distance_bin(d, self.j1_bins)
            phi = j1_phis[b if b < len(j1_phis) else -1]
            qml.IsingZZ(phi=phi, wires=[i, j])

        # l=2 screened AXY (anisotropic) -> pair -> Jastrow; commuting color blocks per bin
        # AXY^(2)
        l2_theta_x = []
        for _ in range(self._l2_bins):
            l2_theta_x.append(params[p])
            p += 1
        if self.anisotropic_xy_l2:
            l2_theta_y = []
            for _ in range(self._l2_bins):
                l2_theta_y.append(params[p])
                p += 1
        else:
            l2_theta_y = l2_theta_x
        for b in range(self._l2_bins):
            edges_c0 = self.screened_edges_by_bin_color.get(b, {}).get(0, [])
            edges_c1 = self.screened_edges_by_bin_color.get(b, {}).get(1, [])
            for (i, j) in edges_c0:
                qml.IsingXX(phi=l2_theta_x[b], wires=[i, j])
                qml.IsingYY(phi=l2_theta_y[b], wires=[i, j])
            for (i, j) in edges_c1:
                qml.IsingXX(phi=l2_theta_x[b], wires=[i, j])
                qml.IsingYY(phi=l2_theta_y[b], wires=[i, j])

        # pair^(2) shared
        varphi_pair2 = params[p]
        p += 1
        for (i, j) in self.pair_edges_spin:
            qml.IsingXX(phi=varphi_pair2, wires=[i, j])
            qml.IsingYY(phi=varphi_pair2, wires=[i, j])

        # JLap^(2) per bin on ring edges
        l2_phi_j = []
        for _ in range(self._l2_bins):
            l2_phi_j.append(params[p])
            p += 1
        for (i, j) in self.ring_edges:
            d = self._ring_distance(i, j)
            b = self._distance_bin(d, self._l2_bins)
            qml.IsingZZ(phi=l2_phi_j[b], wires=[i, j])

        # U_boost: shallow global RX/RZ with shared angles
        if self.use_boost:
            lam_x = params[p]
            p += 1
            lam_z = params[p]
            p += 1
            for w in range(self.n_qubits):
                qml.RX(phi=lam_x, wires=w)
                qml.RZ(phi=lam_z, wires=w)

        # No measurements; VQE driver handles expectations.
