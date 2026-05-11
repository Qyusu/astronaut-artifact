from typing import cast, Optional, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class LRXJCPDv3(BaseVQEAnsatz):
    """LRXJ-CPD v3 — Cost‑Gated Commutator Corrections (structure hooks),
    Scalable Orthonormalization proxy layers, and Deterministic compiled passes.

    This implementation provides the compiled XY passes, compiled ZZ/Jastrow couplings,
    a sparse XY micro-layer, and an optional on-site alpha-beta Jastrow. It adapts to
    any number of (active) spin orbitals, preparing the HF reference automatically.

    Notes:
        - The v3 cost-gated commutator acceptance pipeline is designed to run outside the
          QNode. This class exposes a structural hook via `accepted_commutators_count` but
          does not perform acceptance tests inside `circuit` (no measurements allowed).
        - If no commutator corrections are supplied, a deterministic two-pass compiled XY
          fallback is used per layer, following the v3 guidance.

    Args:
        device (BaseDevice): Quantum device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian handle.
        layers (int, optional): Number of repeated layers L. Defaults to 2.
        xy_range (int, optional): Spatial neighbor range for main XY compiled pass.
            Edge (p, q) included if |p-q| <= xy_range. Defaults to 3.
        zz_range (int, optional): Spatial neighbor range for ZZ/Jastrow couplings.
            Defaults to 4.
        micro_sparse_fraction (float, optional): Fraction of complementary spatial pairs
            to include in sparse XY micro-layer (per layer). Defaults to 0.3.
        include_onsite (bool, optional): Include on-site alpha-beta Jastrow per layer.
            Defaults to True.
        two_pass_if_no_commutators (bool, optional): If True and no commutator corrections
            provided, apply two independent compiled XY passes per layer. Defaults to True.
        connectivity (str, optional): Spatial connectivity pattern ('linear' only for now).
            Defaults to 'linear'.
        seed (Optional[int], optional): Seed for deterministic micro-layer edge selection.
            Defaults to None.
        accepted_commutators_count (int, optional): Placeholder hook to account for the
            number of accepted commutator corrections (gated externally). If > 0, the
            second compiled XY pass fallback is disabled. Defaults to 0.

    Example:
        The optimizer should supply a parameter vector of shape (n_params,) matching
        `self.n_params` computed at initialization.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        xy_range: int = 3,
        zz_range: int = 4,
        micro_sparse_fraction: float = 0.3,
        include_onsite: bool = True,
        two_pass_if_no_commutators: bool = True,
        connectivity: str = "linear",
        seed: Optional[int] = None,
        accepted_commutators_count: int = 0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Wires / system sizes (use only allowed accessors)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # Prefer active space information when available
        n_spin_orb_active = int(self.hamiltonian.get_active_spin_orbitals())
        self.n_spin_orb: int = n_spin_orb_active if n_spin_orb_active > 0 else self.n_qubits
        # spatial orbitals assumed arranged as [p_alpha, p_beta] -> wires 2p, 2p+1
        self.n_spatial: int = max(0, self.n_spin_orb // 2)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.xy_range: int = max(1, int(xy_range)) if self.n_spatial >= 2 else 0
        self.zz_range: int = max(1, int(zz_range)) if self.n_spatial >= 2 else 0
        self.micro_sparse_fraction: float = float(np.clip(micro_sparse_fraction, 0.0, 1.0))
        self.include_onsite: bool = bool(include_onsite)
        self.connectivity: str = connectivity
        self.seed: Optional[int] = seed
        self.accepted_commutators_count: int = max(0, int(accepted_commutators_count))

        # Two-pass compiled XY fallback if no commutators were accepted
        self.two_pass_if_no_commutators: bool = bool(two_pass_if_no_commutators)
        self.xy_passes_per_layer: int = 2 if (self.two_pass_if_no_commutators and self.accepted_commutators_count == 0) else 1

        # Deterministically build edge sets from spatial layout
        self.edges_xy_main: List[Tuple[int, int]] = self._build_linear_edges(self.xy_range)
        self.edges_zz: List[Tuple[int, int]] = self._build_linear_edges(self.zz_range)
        self.edges_xy_micro: List[Tuple[int, int]] = self._build_micro_edges()

        # Parameter accounting per layer
        self.xy_main_count = len(self.edges_xy_main)
        self.zz_count = len(self.edges_zz)
        self.xy_micro_count = len(self.edges_xy_micro)
        self.onsite_count = 1 if self.include_onsite and self.n_spatial >= 1 else 0

        self._per_layer_param_count = (
            self.xy_passes_per_layer * self.xy_main_count
            + self.zz_count
            + self.xy_micro_count
            + self.onsite_count
        )

        self.n_params = self.layers * self._per_layer_param_count

    def _build_linear_edges(self, neighbor_range: int) -> List[Tuple[int, int]]:
        """Build linear-chain spatial edges up to given neighbor range.

        Returns list of (p, q) with 0 <= p < q < n_spatial.
        """
        if self.n_spatial < 2 or neighbor_range <= 0:
            return []
        edges: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            max_d = min(neighbor_range, self.n_spatial - 1 - p)
            for d in range(1, max_d + 1):
                q = p + d
                edges.append((p, q))
        return edges

    def _build_micro_edges(self) -> List[Tuple[int, int]]:
        """Build sparse additional XY edges (micro-layer) deterministically.

        Uses a stride-based ring-chord construction excluding main XY edges.
        The count is micro_sparse_fraction * total_complement_edges (capped by n_spatial).
        """
        if self.n_spatial < 3 or self.micro_sparse_fraction <= 0.0:
            return []

        # Set RNG for deterministic selection when seed provided
        rng = np.random.default_rng(self.seed)

        # All possible spatial pairs (p<q)
        all_pairs: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                all_pairs.append((p, q))

        main_set = set(self.edges_xy_main)
        complement_pairs = [e for e in all_pairs if e not in main_set]
        if not complement_pairs:
            return []

        target_count = max(0, int(self.micro_sparse_fraction * len(complement_pairs)))
        target_count = min(target_count, max(0, self.n_spatial))
        if target_count == 0:
            return []

        # Prefer equally spaced chords via stride, then fill randomly if needed
        stride = max(2, int(np.round(self.n_spatial * 0.618)))
        candidate_chords: List[Tuple[int, int]] = []
        seen = set()
        for p in range(self.n_spatial):
            q = (p + stride) % self.n_spatial
            if p == q:
                continue
            a, b = (p, q) if p < q else (q, p)
            if a == b:
                continue
            if (a, b) in main_set or (a, b) in seen:
                continue
            seen.add((a, b))
            candidate_chords.append((a, b))

        # Merge with random fill from complement if needed
        remainder = [e for e in complement_pairs if e not in candidate_chords]
        rng.shuffle(remainder)
        chosen = candidate_chords[:target_count]
        if len(chosen) < target_count:
            chosen += remainder[: (target_count - len(chosen))]

        return chosen

    def _spatial_to_wires_alpha_beta(self, p: int) -> Tuple[int, int]:
        """Map spatial orbital index to (alpha_wire, beta_wire)."""
        return 2 * p, 2 * p + 1

    def _apply_xy_pair(self, theta: float, p: int, q: int) -> None:
        """Apply exp(i theta (X_p X_q + Y_p Y_q)) on both spin sectors alpha/beta.
        Implemented via commuting IsingXX and IsingYY rotations with angle=-2*theta.
        """
        pa, pb = self._spatial_to_wires_alpha_beta(p)
        qa, qb = self._spatial_to_wires_alpha_beta(q)
        # alpha sector
        qml.IsingXX(phi=-2.0 * theta, wires=[pa, qa])
        qml.IsingYY(phi=-2.0 * theta, wires=[pa, qa])
        # beta sector
        qml.IsingXX(phi=-2.0 * theta, wires=[pb, qb])
        qml.IsingYY(phi=-2.0 * theta, wires=[pb, qb])

    def _apply_zz_pair(self, gamma: float, p: int, q: int) -> None:
        """Apply exp(i gamma (Z_pα+Z_pβ)(Z_qα+Z_qβ)) as four ZZ rotations with angle=-2*gamma."""
        pa, pb = self._spatial_to_wires_alpha_beta(p)
        qa, qb = self._spatial_to_wires_alpha_beta(q)
        ang = -2.0 * gamma
        qml.IsingZZ(phi=ang, wires=[pa, qa])
        qml.IsingZZ(phi=ang, wires=[pa, qb])
        qml.IsingZZ(phi=ang, wires=[pb, qa])
        qml.IsingZZ(phi=ang, wires=[pb, qb])

    def _apply_onsite_alpha_beta(self, eta: float) -> None:
        """Apply on-site alpha-beta Jastrow exp(i eta sum_p Z_pα Z_pβ)."""
        if self.n_spatial < 1:
            return
        ang = -2.0 * eta
        for p in range(self.n_spatial):
            pa, pb = self._spatial_to_wires_alpha_beta(p)
            qml.IsingZZ(phi=ang, wires=[pa, pb])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRXJ-CPD v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself. Access by index only.
        """
        # Prepare HF reference state (fill lowest active spin orbitals)
        try:
            n_active_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_active_elec = 0
        if n_active_elec <= 0:
            # fall back to total electrons when active space not set
            try:
                n_active_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_active_elec = 0
        n_active_elec = max(0, min(self.n_spin_orb, n_active_elec))
        if self.n_qubits > 0:
            hf_bits = qml.numpy.zeros(self.n_qubits, dtype=int)
            if n_active_elec > 0:
                hf_bits[:n_active_elec] = 1
            qml.BasisState(state=hf_bits, wires=range(self.n_qubits))

        # Layered ansatz
        idx = 0
        for _ in range(self.layers):
            # Compiled XY main pass (1 or 2 passes depending on fallback flag)
            for _pass in range(self.xy_passes_per_layer):
                for (p, q) in self.edges_xy_main:
                    theta = params[idx]
                    idx += 1
                    self._apply_xy_pair(theta=theta, p=p, q=q)

            # Compiled ZZ/Jastrow
            for (p, q) in self.edges_zz:
                gamma = params[idx]
                idx += 1
                self._apply_zz_pair(gamma=gamma, p=p, q=q)

            # Sparse XY micro-layer
            for (p, q) in self.edges_xy_micro:
                kappa = params[idx]
                idx += 1
                self._apply_xy_pair(theta=kappa, p=p, q=q)

            # On-site alpha-beta (single shared parameter per layer)
            if self.onsite_count == 1:
                eta = params[idx]
                idx += 1
                self._apply_onsite_alpha_beta(eta=eta)

        # Ensure full consumption of params
        # (no action needed; correctness enforced by n_params computation in __init__)
        return None
