from typing import List, Tuple, Optional, cast
import math
import numpy as np

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVSeededSU2IGCMFAnsatzV2(BaseVQEAnsatz):
    """OV-Seeded SU2-IG-CMF (Refined v2) ansatz.

    This ansatz implements a particle-number and spin-symmetry preserving structure with:
      - Deterministic ORF pre-rotation (small SingleExcitation on selected spatial pairs)
      - SU2 exchange blocks with ZZ entanglers and cross-spin exchange (tied by bins)
      - Optional symmetric commutator packets between selected triples
      - Optional additional micro-rotations
      - Optional start/end on-site phase layers

    The construction is independent of the number of qubits and adapts automatically to
    the system size from the provided MolecularHamiltonian.

    Args:
        device (BaseDevice): target device wrapper (not directly used here).
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor. Only the allowed
            get_* methods are used to infer register sizes and electron count.
        layers (int, optional): number of SU2-IG-CMF layers L. Default is 2.
        max_bins (int, optional): maximum number of tying bins B. If None, set to 5. Default is None.
        include_phase_layers (bool, optional): include start/end local RZ phase layers. Default True.
        pre_pairs (int, optional): number of deterministic ORF pre-rotation spatial pairs P. Default 2.
        delta0 (float, optional): small pre-rotation angle for ORF pre-rotate. Default 0.02.
        num_commutators (int, optional): number of commutator triples K. If None, set adaptively. Default None.
        commutator_reps (int, optional): repetitions r of each commutator packet. Default 1.
        symmetric_commutator (bool, optional): use symmetric compensated product U_cb(eps)·U_cb(-eps). Default True.
        micro_pairs (int, optional): number of additional micro-rotation spatial pairs. If None, set adaptively. Default None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        max_bins: Optional[int] = None,
        include_phase_layers: bool = True,
        pre_pairs: int = 2,
        delta0: float = 0.02,
        num_commutators: Optional[int] = None,
        commutator_reps: int = 1,
        symmetric_commutator: bool = True,
        micro_pairs: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Treat available qubits as spin orbitals; spatial orbitals are paired (alpha, beta)
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(0, self.n_spin_orbitals // 2)

        # Electrons for HF preparation (active if available, else total)
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_e = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(n_e, self.n_spin_orbitals))

        # Hyperparameters with robust defaults
        self.layers: int = max(0, int(layers))
        self.max_bins: int = 5 if max_bins is None else max(1, int(max_bins))
        self.include_phase_layers: bool = bool(include_phase_layers)
        self.pre_pairs: int = max(0, int(pre_pairs))
        self.delta0: float = float(delta0)
        self.commutator_reps: int = max(1, int(commutator_reps))
        self.symmetric_commutator: bool = bool(symmetric_commutator)

        # Derive bin count as ceil(log2(N_s)) but capped
        self.n_bins: int = max(1, min(self.max_bins, math.ceil(math.log2(self.n_spatial)) if self.n_spatial > 1 else 1))

        # Default adaptive counts for commutators and micro-rotations
        if num_commutators is None:
            # Up to 2 triples if spatial orbitals allow; 0 when too small
            self.num_commutators: int = 0 if self.n_spatial < 3 else min(2, self.n_spatial - 2)
        else:
            self.num_commutators = max(0, int(num_commutators))

        if micro_pairs is None:
            # Up to 2 non-neighbor pairs if available
            self.num_micro_pairs: int = 0 if self.n_spatial < 3 else min(2, self.n_spatial - 1)
        else:
            self.num_micro_pairs = max(0, int(micro_pairs))

        # Precompute deterministic structures (pairs, bins, commutator triples)
        self.pre_rotation_pairs: List[Tuple[int, int]] = self._select_pre_rotation_pairs()
        self.layer_bin_pairs: List[List[List[Tuple[int, int]]]] = self._build_layer_bin_pairs()
        self.parity_entangler_bins: List[List[int]] = self._build_parity_bins()
        self.commutator_triples: List[Tuple[int, int, int]] = self._build_commutator_triples()
        self.micro_rotation_pairs: List[Tuple[int, int]] = self._select_micro_pairs()

        # Parameter count (tied per (layer, bin) for 4 channels; plus commutators, micro, and phase layers)
        n_phase_start = self.n_spatial if self.include_phase_layers else 0
        n_phase_end = self.n_spatial if self.include_phase_layers else 0
        n_layer_bin_params = 4 * self.layers * self.n_bins  # theta, phi, eta, gamma per (l, b)
        n_comm_params = self.num_commutators  # epsilons (one per triple)
        n_micro_params = len(self.micro_rotation_pairs)  # one per micro pair

        self.n_params = n_phase_start + n_layer_bin_params + (self.commutator_reps * n_comm_params * (2 if self.symmetric_commutator else 1) // 1) * 0 + n_comm_params + n_micro_params + n_phase_end
        # Note: commutator_reps and symmetric-commutator affect gate count, not parameter count (still one epsilon per triple)
        # Ensure integer
        self.n_params = int(self.n_params)

    # ------------------------------
    # Helper index mapping
    # ------------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # ------------------------------
    # Structure builders
    # ------------------------------
    def _select_pre_rotation_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial < 2 or self.pre_pairs <= 0:
            return pairs
        # Choose far-separated pairs to break Brillouin cancellations deterministically
        left, right = 0, self.n_spatial - 1
        while left < right and len(pairs) < self.pre_pairs:
            pairs.append((left, right))
            left += 1
            right -= 1
        return pairs

    def _build_layer_bin_pairs(self) -> List[List[List[Tuple[int, int]]]]:
        # Build brickwork nearest-neighbor pairs with alternating offset per layer
        layer_pairs: List[List[List[Tuple[int, int]]]] = []
        for l in range(self.layers):
            offset = l % 2  # emulate half-FSWAP staggering
            base_pairs: List[Tuple[int, int]] = []
            for s in range(offset, max(0, self.n_spatial - 1), 2):
                if s + 1 < self.n_spatial:
                    base_pairs.append((s, s + 1))
            # Distribute into bins round-robin
            bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_bins)]
            for idx, pq in enumerate(base_pairs):
                bins[idx % self.n_bins].append(pq)
            layer_pairs.append(bins)
        return layer_pairs

    def _build_parity_bins(self) -> List[List[int]]:
        # Bin spatial orbitals by index modulo n_bins for on-site parity entanglers
        bins: List[List[int]] = [[] for _ in range(self.n_bins)]
        for s in range(self.n_spatial):
            bins[s % self.n_bins].append(s)
        return bins

    def _build_commutator_triples(self) -> List[Tuple[int, int, int]]:
        triples: List[Tuple[int, int, int]] = []
        if self.num_commutators <= 0 or self.n_spatial < 3:
            return triples
        # Choose simple linear triples (p, p+1, p+2)
        for p in range(0, max(0, self.n_spatial - 2)):
            triples.append((p, p + 1, p + 2))
            if len(triples) >= self.num_commutators:
                break
        return triples

    def _select_micro_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.num_micro_pairs <= 0 or self.n_spatial < 3:
            return pairs
        # Choose non-neighbor separated by 2 where available
        for p in range(0, self.n_spatial - 2):
            pairs.append((p, p + 2))
            if len(pairs) >= self.num_micro_pairs:
                break
        return pairs

    # ------------------------------
    # Gate macros
    # ------------------------------
    def _apply_orf_pre_rotation(self) -> None:
        # Apply the same small Givens rotation to both spins for selected spatial pairs
        for (p, q) in self.pre_rotation_pairs:
            if self._alpha(q) < self.n_spin_orbitals:
                qml.SingleExcitation(phi=self.delta0, wires=(self._alpha(p), self._alpha(q)))
                qml.SingleExcitation(phi=self.delta0, wires=(self._beta(p), self._beta(q)))

    def _apply_su2_block(self, theta: float, phi: float, p: int, q: int) -> None:
        # Exchange between same-spin orbitals (alpha-alpha, beta-beta)
        qml.SingleExcitation(phi=theta, wires=(self._alpha(p), self._alpha(q)))
        qml.SingleExcitation(phi=theta, wires=(self._beta(p), self._beta(q)))
        # ZZ entangler on same-spin pairs; angle mapping: desired -i(phi/4) ZZ -> IsingZZ(angle=phi/2)
        qml.IsingZZ(phi / 2.0, wires=(self._alpha(p), self._alpha(q)))
        qml.IsingZZ(phi / 2.0, wires=(self._beta(p), self._beta(q)))

    def _apply_cross_spin_exchange(self, eta: float, p: int, q: int) -> None:
        # Cross-spin exchange terms (alpha_p <-> beta_q) and (beta_p <-> alpha_q)
        qml.SingleExcitation(phi=eta, wires=(self._alpha(p), self._beta(q)))
        qml.SingleExcitation(phi=eta, wires=(self._beta(p), self._alpha(q)))

    def _apply_parity_entangler_bin(self, gamma: float, spatial_indices: List[int]) -> None:
        # On-site parity entangler between alpha and beta of the same spatial orbital
        for s in spatial_indices:
            qml.IsingZZ(gamma, wires=(self._alpha(s), self._beta(s)))

    def _apply_commutator_packet(self, eps: float, p: int, q: int, r: int) -> None:
        # Primitive A between (p, q); B between (p, r); both applied to alpha and beta spins
        def apply_U_cb(local_eps: float) -> None:
            # +i eps A
            qml.IsingXX(-local_eps, wires=(self._alpha(p), self._alpha(q)))
            qml.IsingYY(-local_eps, wires=(self._alpha(p), self._alpha(q)))
            qml.IsingXX(-local_eps, wires=(self._beta(p), self._beta(q)))
            qml.IsingYY(-local_eps, wires=(self._beta(p), self._beta(q)))
            # +i eps B
            qml.IsingXX(-local_eps, wires=(self._alpha(p), self._alpha(r)))
            qml.IsingYY(-local_eps, wires=(self._alpha(p), self._alpha(r)))
            qml.IsingXX(-local_eps, wires=(self._beta(p), self._beta(r)))
            qml.IsingYY(-local_eps, wires=(self._beta(p), self._beta(r)))
            # -i eps A
            qml.IsingXX(local_eps, wires=(self._alpha(p), self._alpha(q)))
            qml.IsingYY(local_eps, wires=(self._alpha(p), self._alpha(q)))
            qml.IsingXX(local_eps, wires=(self._beta(p), self._beta(q)))
            qml.IsingYY(local_eps, wires=(self._beta(p), self._beta(q)))
            # -i eps B
            qml.IsingXX(local_eps, wires=(self._alpha(p), self._alpha(r)))
            qml.IsingYY(local_eps, wires=(self._alpha(p), self._alpha(r)))
            qml.IsingXX(local_eps, wires=(self._beta(p), self._beta(r)))
            qml.IsingYY(local_eps, wires=(self._beta(p), self._beta(r)))

        for _ in range(self.commutator_reps):
            apply_U_cb(eps)
            if self.symmetric_commutator:
                apply_U_cb(-eps)

    # ------------------------------
    # Circuit
    # ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the variational circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        # Prepare HF computational basis state with first n_electrons spin-orbitals occupied
        if self.n_qubits > 0 and self.n_electrons > 0:
            occ = np.zeros(self.n_qubits, dtype=int)
            occ[: self.n_electrons] = 1
            qml.BasisState(state=occ, wires=range(self.n_qubits))

        pidx = 0

        # Start on-site phases (tied per spatial orbital, applied to both spins)
        if self.include_phase_layers:
            for s in range(self.n_spatial):
                angle = params[pidx]
                pidx += 1
                qml.RZ(phi=angle, wires=self._alpha(s))
                if self._beta(s) < self.n_spin_orbitals:
                    qml.RZ(phi=angle, wires=self._beta(s))

        # Deterministic ORF pre-rotation
        self._apply_orf_pre_rotation()

        # Main layered SU2-IG-CMF blocks with bin-tying
        for l in range(self.layers):
            bins = self.layer_bin_pairs[l] if l < len(self.layer_bin_pairs) else [[] for _ in range(self.n_bins)]
            for b in range(self.n_bins):
                theta_lb = params[pidx]
                phi_lb = params[pidx + 1]
                eta_lb = params[pidx + 2]
                gamma_lb = params[pidx + 3]
                pidx += 4

                # Apply on all edges in this (layer, bin)
                for (p, q) in bins[b]:
                    self._apply_su2_block(theta=theta_lb, phi=phi_lb, p=p, q=q)
                    self._apply_cross_spin_exchange(eta=eta_lb, p=p, q=q)

                # Parity entanglers for spatial orbitals assigned to this bin
                if b < len(self.parity_entangler_bins):
                    self._apply_parity_entangler_bin(gamma=gamma_lb, spatial_indices=self.parity_entangler_bins[b])

        # Commutator-boost packets
        for j, (p, q, r) in enumerate(self.commutator_triples):
            if pidx >= len(params):
                break
            eps_j = params[pidx]
            pidx += 1
            self._apply_commutator_packet(eps=eps_j, p=p, q=q, r=r)

        # Additional micro-rotations
        for (p, q) in self.micro_rotation_pairs:
            if pidx >= len(params):
                break
            varphi = params[pidx]
            pidx += 1
            qml.SingleExcitation(phi=varphi, wires=(self._alpha(p), self._alpha(q)))
            qml.SingleExcitation(phi=varphi, wires=(self._beta(p), self._beta(q)))

        # End on-site phases
        if self.include_phase_layers:
            for s in range(self.n_spatial):
                angle = params[pidx]
                pidx += 1
                qml.RZ(phi=angle, wires=self._alpha(s))
                if self._beta(s) < self.n_spin_orbitals:
                    qml.RZ(phi=angle, wires=self._beta(s))

        # No measurements here; expectation evaluation is handled externally
        return
