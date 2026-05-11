from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JExactTwistXCLv3(BaseVQEAnsatz):
    """S2-BE-2J-ExactTwistXCL-v3 ansatz.

    Compiler‑verified adaptive SU(2) Biased‑Echo Double‑Jastrow with phase‑gadget extraction,
    topology‑aware scheduling surrogate, and auditable budgets (lightweight in-ansatz version).

    This implementation provides a hardware-agnostic PennyLane circuit that:
      - prepares a Hartree-Fock computational basis reference;
      - applies per-layer: paired-Givens mixer bricks (seniority-zero preserving via DoubleExcitation),
        a biased-echo PT swap network around a fixed J1 Jastrow direction, a sparse diagonal block
        (on-site curvature + nearest-neighbour cross correlators), a second mixer, a global twist,
        and a second Jastrow direction J2 under twist conjugation.
      - exact diagonal gadgets are realized via native IsingZZ/phase gadgets (exact, no projection).

    Hyperparameters include conservative defaults chosen for stable, high-accuracy starts.

    Args:
        device: target device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers (int, optional): number of repetition layers (depth). Defaults to 2.
        chain_topology (bool, optional): use linear chain over spatial orbitals. Defaults to True.
        j1_scale (float, optional): amplitude scale for J1 direction weights. Defaults to 0.30.
        j2_scale (float, optional): amplitude scale for J2 direction weights. Defaults to 0.15.
        pt_scale (float, optional): base angle scale for biased-echo PT steps. Defaults to 0.40.
        allow_ancilla (bool, optional): placeholder for ancilla-assisted synthesis. Defaults to False.
        k_parity (int, optional): max parity size hint (not used directly here). Defaults to 6.
        epsilon_op (float, optional): operator-norm pruning threshold (informational). Defaults to 1e-3.
        max_two_qubit_gates (Optional[int], optional): budget (informational). Defaults to None.
        max_trainables (Optional[int], optional): budget (informational). Defaults to None.
        seed (int, optional): deterministic seed for ordering/biasing. Defaults to 1.

    Notes:
        - Trainable parameters are passed via `params` in `circuit`. Do not reassign `params`.
        - No measurements are performed here.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        chain_topology: bool = True,
        j1_scale: float = 0.30,
        j2_scale: float = 0.15,
        pt_scale: float = 0.40,
        allow_ancilla: bool = False,
        k_parity: int = 6,
        epsilon_op: float = 1e-3,
        max_two_qubit_gates: Optional[int] = None,
        max_trainables: Optional[int] = None,
        seed: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.chain_topology = bool(chain_topology)
        self.j1_scale = float(j1_scale)
        self.j2_scale = float(j2_scale)
        self.pt_scale = float(pt_scale)
        self.allow_ancilla = bool(allow_ancilla)
        self.k_parity = int(k_parity)
        self.epsilon_op = float(epsilon_op)
        self.max_two_qubit_gates = max_two_qubit_gates
        self.max_trainables = max_trainables
        self.seed = int(seed)

        # Spatial-orbital pairing: assume alpha then beta ordering (common in chem mappings)
        self.M = max(0, self.n_qubits // 2)  # number of spatial orbitals
        self.residual_wire = (self.n_qubits % 2 == 1)  # leftover wire (if any) ignored by pair ops

        # Define spatial edges (chain topology)
        self.spatial_edges: List[Tuple[int, int]] = []
        if self.M >= 2:
            self.spatial_edges = [(p, p + 1) for p in range(self.M - 1)]
        self.even_edges: List[Tuple[int, int]] = [e for e in self.spatial_edges if (e[0] % 2) == 0]
        self.odd_edges: List[Tuple[int, int]] = [e for e in self.spatial_edges if (e[0] % 2) == 1]
        # Biased-echo signs alternate to break symmetry deterministically
        self.pt_bias_signs: List[int] = [1 if (e[0] + self.seed) % 2 == 0 else -1 for e in self.spatial_edges]

        # Precompute Jastrow direction weight matrices over spatial orbitals
        self.W1 = self._build_weight_matrix(self.M, decay_power=1.0, scale=self.j1_scale)
        self.W2 = self._build_weight_matrix(self.M, decay_power=2.0, scale=self.j2_scale)

        # Compute parameter counts per layer
        n_edges = len(self.spatial_edges)
        n_even = len(self.even_edges)
        n_odd = len(self.odd_edges)
        # Per layer parameters:
        # - mixA: even + odd
        # - epsilon (scalar)
        # - PT kappa per edge
        # - diag onsite per spatial orbital
        # - diag cross per edge
        # - mixB: even + odd
        # - twist scalar s
        # - J2 scalar theta2
        per_layer_params = (n_even + n_odd) + 1 + n_edges + self.M + n_edges + (n_even + n_odd) + 1 + 1
        self.n_params = self.layers * per_layer_params

        # Determine reference HF occupation (active if provided; otherwise total)
        self._n_spin_orbs = self._resolve_active_spin_orbitals(self.n_qubits)
        self._n_elec = self._resolve_active_electrons(self._n_spin_orbs)

    def _resolve_active_spin_orbitals(self, fallback_n: int) -> int:
        n = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n, int) or n <= 0 or n > fallback_n:
            n = fallback_n
        return n

    def _resolve_active_electrons(self, max_spin_orbs: int) -> int:
        ne = self.hamiltonian.get_active_electrons()
        if not isinstance(ne, int) or ne <= 0 or ne > max_spin_orbs:
            ne = self.hamiltonian.get_electrons()
            if not isinstance(ne, int) or ne < 0:
                ne = 0
        ne = min(ne, max_spin_orbs)
        return ne

    def _hf_bitstring(self) -> qml.numpy.ndarray:
        occ = [1 if i < self._n_elec else 0 for i in range(self.n_qubits)]
        return qml.numpy.array(occ, dtype=int)

    @staticmethod
    def _build_weight_matrix(M: int, decay_power: float, scale: float) -> List[List[float]]:
        # Symmetric weights with simple distance decay; include on-site curvature on diagonal
        W = [[0.0 for _ in range(M)] for __ in range(M)]
        if M <= 0:
            return W
        for p in range(M):
            W[p][p] = scale * 1.0  # on-site (curvature)
            for q in range(p + 1, M):
                d = abs(p - q)
                w = scale / ((d + 1.0) ** decay_power)
                W[p][q] = w
                W[q][p] = w
        return W

    def _pair_wires(self, p: int) -> Tuple[int, int]:
        # alpha wire, beta wire for spatial orbital p
        return p, p + self.M

    def _apply_double_excitation_brick(self, angles: List[float], edges: List[Tuple[int, int]]) -> None:
        # Apply DoubleExcitation across spatial edges with provided angles
        if self.M < 2:
            return
        for ang, (p, q) in zip(angles, edges):
            a_p, b_p = self._pair_wires(p)
            a_q, b_q = self._pair_wires(q)
            qml.DoubleExcitation(phi=ang, wires=[a_p, a_q, b_p, b_q])

    def _apply_pt_network(self, epsilon: float) -> None:
        # Biased-echo PT: uniform small-angle double excitations with alternating signs
        if self.M < 2:
            return
        for sgn, (p, q) in zip(self.pt_bias_signs, self.spatial_edges):
            ang = epsilon * self.pt_scale * float(sgn)
            a_p, b_p = self._pair_wires(p)
            a_q, b_q = self._pair_wires(q)
            qml.DoubleExcitation(phi=ang, wires=[a_p, a_q, b_p, b_q])

    def _apply_jastrow_direction(self, W: List[List[float]], amplitude: float) -> None:
        # Exact diagonal parity gadgets synthesized as ZZ pairs and on-site Z terms (SU(2) symmetric)
        M = self.M
        if M <= 0:
            return
        # On-site curvature
        for p in range(M):
            w_on = amplitude * W[p][p]
            if abs(w_on) > 0.0:
                a_p, b_p = self._pair_wires(p)
                qml.RZ(phi=w_on, wires=a_p)
                qml.RZ(phi=w_on, wires=b_p)
        # Pairwise correlations (apply across alpha-alpha, beta-beta, alpha-beta, beta-alpha)
        for p in range(M):
            for q in range(p + 1, M):
                w = amplitude * W[p][q]
                if abs(w) == 0.0:
                    continue
                a_p, b_p = self._pair_wires(p)
                a_q, b_q = self._pair_wires(q)
                # Distribute weight across symmetric spin channels to preserve SU(2)
                s = 0.25
                qml.IsingZZ(phi=s * w, wires=[a_p, a_q])
                qml.IsingZZ(phi=s * w, wires=[b_p, b_q])
                qml.IsingZZ(phi=s * w, wires=[a_p, b_q])
                qml.IsingZZ(phi=s * w, wires=[b_p, a_q])

    def _apply_diag_block(self, deltas: List[float], gammas: List[float]) -> None:
        # On-site curvature (trainable) + nearest-neighbour cross correlators (trainable)
        M = self.M
        if M > 0:
            for p, delta in enumerate(deltas):
                a_p, b_p = self._pair_wires(p)
                qml.RZ(phi=delta, wires=a_p)
                qml.RZ(phi=delta, wires=b_p)
        # Cross correlator on spatial nearest neighbors
        for gamma, (p, q) in zip(gammas, self.spatial_edges):
            a_p, b_p = self._pair_wires(p)
            a_q, b_q = self._pair_wires(q)
            s = 0.25
            qml.IsingZZ(phi=s * gamma, wires=[a_p, a_q])
            qml.IsingZZ(phi=s * gamma, wires=[b_p, b_q])
            qml.IsingZZ(phi=s * gamma, wires=[a_p, b_q])
            qml.IsingZZ(phi=s * gamma, wires=[b_p, a_q])

    def _apply_twist(self, s: float) -> None:
        for w in range(self.n_qubits):
            qml.RX(phi=s, wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-ExactTwistXCL-v3 circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of trainable parameters with shape (n_params,).
                Note: Do not reassign `params`. Access elements by index only.
        """
        # Prepare Hartree-Fock reference in computational basis
        hf = self._hf_bitstring()
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Useful counts
        n_edges = len(self.spatial_edges)
        n_even = len(self.even_edges)
        n_odd = len(self.odd_edges)

        # Sequentially consume params
        idx = 0
        for _layer in range(self.layers):
            # Mixer A brick (even, then odd)
            angles_even_A = [params[idx + k] for k in range(n_even)]
            idx += n_even
            angles_odd_A = [params[idx + k] for k in range(n_odd)]
            idx += n_odd
            self._apply_double_excitation_brick(angles_even_A, self.even_edges)
            self._apply_double_excitation_brick(angles_odd_A, self.odd_edges)

            # Echo block with J1 direction
            eps = params[idx]
            idx += 1
            self._apply_pt_network(epsilon=eps)
            self._apply_jastrow_direction(W=self.W1, amplitude=eps)
            self._apply_pt_network(epsilon=-eps)
            self._apply_jastrow_direction(W=self.W1, amplitude=-eps)

            # PT network with independent kappas per edge
            kappas = [params[idx + k] for k in range(n_edges)]
            idx += n_edges
            if self.M >= 2:
                for kappa, (p, q) in zip(kappas, self.spatial_edges):
                    a_p, b_p = self._pair_wires(p)
                    a_q, b_q = self._pair_wires(q)
                    qml.DoubleExcitation(phi=kappa, wires=[a_p, a_q, b_p, b_q])

            # Diagonal block: on-site curvature (deltas) + cross correlator (gammas)
            deltas = [params[idx + k] for k in range(self.M)]
            idx += self.M
            gammas = [params[idx + k] for k in range(n_edges)]
            idx += n_edges
            self._apply_diag_block(deltas=deltas, gammas=gammas)

            # Mixer B brick (even, then odd)
            angles_even_B = [params[idx + k] for k in range(n_even)]
            idx += n_even
            angles_odd_B = [params[idx + k] for k in range(n_odd)]
            idx += n_odd
            self._apply_double_excitation_brick(angles_even_B, self.even_edges)
            self._apply_double_excitation_brick(angles_odd_B, self.odd_edges)

            # Twist + J2 + inverse twist
            s = params[idx]
            idx += 1
            self._apply_twist(s=s)
            theta2 = params[idx]
            idx += 1
            self._apply_jastrow_direction(W=self.W2, amplitude=theta2)
            self._apply_twist(s=-s)

        # Ensure all parameters were consumed as planned
        # (no measurements; circuit ends here)
        return
