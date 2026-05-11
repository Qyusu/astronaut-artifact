from typing import cast, List, Tuple, Dict, Optional
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CDCXJ(BaseVQEAnsatz):
    """CDC-XJ: Convolutional Dual-Channel Exchange–Jastrow with Dilations.

    One block applies, for each dilation d in {1,2,4,...}, parallel two-qubit layers:
      - Exchange (number-conserving): exp(-i theta (XX+YY)/2) via SingleExcitation
      - Jastrow: exp(-i gamma Z_i Z_j)
      - Shared per-dilation phases RZ(beta) on all (or spin-partitioned) qubits
    Then repeats across B blocks.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        D: Optional[int] = None,  # number of dilation scales; auto if None
        w: int = 1,  # filter width (number of offsets per dilation)
        share_phases: bool = True,  # True: one beta per dilation for all qubits; False: alpha/beta split
        layout: str = "auto",  # 'auto' (chooses grouped), 'grouped', or 'interleaved'
        exchange_decay_power: float = 1.0,  # scale theta by 1/(r*d)^p
        jastrow_decay_power: float = 1.0,   # scale gamma by 1/(r*d)^p
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb != self.n_qubits:
            n_spin_orb = self.n_qubits
        # Spatial orbitals
        self.S: int = max(1, n_spin_orb // 2)

        # Electrons (closed shell split)
        nelec = self.hamiltonian.get_electrons()
        n_alpha = min((nelec + 1) // 2, self.S)
        n_beta = min(nelec // 2, self.S)

        # Store hyperparameters
        self.blocks: int = max(1, int(blocks))
        self.w: int = max(1, int(w))
        self.share_phases: bool = bool(share_phases)
        self.exchange_decay_power: float = float(exchange_decay_power)
        self.jastrow_decay_power: float = float(jastrow_decay_power)

        # Choose spin layout
        layout_choice = layout.lower().strip()
        if layout_choice not in {"auto", "grouped", "interleaved"}:
            layout_choice = "auto"
        if layout_choice == "auto":
            layout_choice = "grouped"  # preserves S_z with common spin-orbital ordering
        self.layout: str = layout_choice

        # Build HF reference |HF>
        self.hf_state = self._build_hf_state(n_alpha=n_alpha, n_beta=n_beta)

        # Build spin chains (alpha and beta)
        self.alpha_wires, self.beta_wires = self._build_spin_chains()

        # Determine dilation schedule
        self.dilations: List[int] = self._build_dilations(D=D)

        # Build valid filters (r, d) that have at least one pair on a spin chain
        self.filters_by_d: Dict[int, List[int]] = {}
        for d in self.dilations:
            valid_r = [r for r in range(1, self.w + 1) if r * d < self.S]
            if valid_r:
                self.filters_by_d[d] = valid_r
        # Remove dilations with no valid filters
        self.dilations = [d for d in self.dilations if d in self.filters_by_d]

        # Precompute pair lists and amplitude scales
        # pairs[(spin, d, r)] => List[Tuple[int,int]]; spin in {"a","b"}
        self.pairs: Dict[Tuple[str, int, int], List[Tuple[int, int]]] = {}
        self.theta_scales: Dict[Tuple[int, int], float] = {}
        self.gamma_scales: Dict[Tuple[int, int], float] = {}
        for d in self.dilations:
            for r in self.filters_by_d[d]:
                self.theta_scales[(d, r)] = (1.0 / float(r * d) ** self.exchange_decay_power) if (r * d) > 0 else 1.0
                self.gamma_scales[(d, r)] = (1.0 / float(r * d) ** self.jastrow_decay_power) if (r * d) > 0 else 1.0
                # Alpha chain pairs
                apairs: List[Tuple[int, int]] = []
                for i in range(0, self.S - r * d):
                    apairs.append((self.alpha_wires[i], self.alpha_wires[i + r * d]))
                # Beta chain pairs
                bpairs: List[Tuple[int, int]] = []
                for i in range(0, self.S - r * d):
                    bpairs.append((self.beta_wires[i], self.beta_wires[i + r * d]))
                self.pairs[("a", d, r)] = apairs
                self.pairs[("b", d, r)] = bpairs

        # Parameter counts per block
        n_filters = sum(len(self.filters_by_d[d]) for d in self.dilations)
        self.n_theta_per_block: int = n_filters
        self.n_gamma_per_block: int = n_filters
        self.n_beta_per_block: int = (len(self.dilations) if self.share_phases else 2 * len(self.dilations))

        self.params_per_block: int = self.n_theta_per_block + self.n_gamma_per_block + self.n_beta_per_block
        self.n_params: int = self.blocks * self.params_per_block

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """CDC-XJ ansatz circuit.

        Parameter layout per block:
          - thetas:  [theta_{r,d}] in dilation-major then r=1..w order (valid filters only)
          - gammas:  [gamma_{r,d}] in same order
          - betas:   [beta_d] for each dilation d (or [beta_d^alpha, beta_d^beta] if share_phases=False)
        """
        # Prepare HF state
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        if self.params_per_block == 0:
            return

        # Local references
        dilations = self.dilations
        filters_by_d = self.filters_by_d

        offset = 0
        for _ in range(self.blocks):
            # 1) Exchange layers across dilations
            theta_params = params[offset : offset + self.n_theta_per_block]
            offset += self.n_theta_per_block
            t_idx = 0
            for d in dilations:
                for r in filters_by_d[d]:
                    theta = theta_params[t_idx] * self.theta_scales[(d, r)]
                    t_idx += 1
                    # Apply in parallel over alpha and beta chains
                    for (i, j) in self.pairs[("a", d, r)]:
                        qml.SingleExcitation(phi=theta, wires=[i, j])
                    for (i, j) in self.pairs[("b", d, r)]:
                        qml.SingleExcitation(phi=theta, wires=[i, j])

            # 2) Jastrow ZZ layers across dilations
            gamma_params = params[offset : offset + self.n_gamma_per_block]
            offset += self.n_gamma_per_block
            g_idx = 0
            for d in dilations:
                for r in filters_by_d[d]:
                    gamma = gamma_params[g_idx] * self.gamma_scales[(d, r)]
                    g_idx += 1
                    # Implement exp(-i gamma Z_i Z_j) via IsingZZ(phi=2*gamma)
                    phi = 2.0 * gamma
                    for (i, j) in self.pairs[("a", d, r)]:
                        qml.IsingZZ(phi=phi, wires=[i, j])
                    for (i, j) in self.pairs[("b", d, r)]:
                        qml.IsingZZ(phi=phi, wires=[i, j])

            # 3) Per-dilation shared phases
            beta_params = params[offset : offset + self.n_beta_per_block]
            offset += self.n_beta_per_block
            b_idx = 0
            if self.share_phases:
                for _d in dilations:
                    beta = beta_params[b_idx]
                    b_idx += 1
                    for w in range(self.n_qubits):
                        qml.RZ(phi=beta, wires=w)
            else:
                for _d in dilations:
                    beta_a = beta_params[b_idx]
                    beta_b = beta_params[b_idx + 1]
                    b_idx += 2
                    for w in self.alpha_wires:
                        qml.RZ(phi=beta_a, wires=w)
                    for w in self.beta_wires:
                        qml.RZ(phi=beta_b, wires=w)

    # -------------------------
    # Helpers
    # -------------------------

    def _build_hf_state(self, n_alpha: int, n_beta: int):
        S = self.S
        occ = [0] * (2 * S)
        for p in range(n_alpha):
            occ[p] = 1
        for p in range(n_beta):
            occ[S + p] = 1
        return qml.numpy.array(occ, dtype=int)

    def _build_spin_chains(self) -> Tuple[List[int], List[int]]:
        S = self.S
        if self.layout == "interleaved":
            # Chain indices assuming interleaved mapping [a0, b0, a1, b1, ...]
            alpha = [2 * p for p in range(S) if 2 * p < self.n_qubits]
            beta = [2 * p + 1 for p in range(S) if 2 * p + 1 < self.n_qubits]
            # If lengths mismatch due to backend mapping, fallback to grouped
            if len(alpha) != S or len(beta) != S:
                alpha = [p for p in range(S)]
                beta = [S + p for p in range(S)]
        else:
            # Grouped mapping [a0..a_{S-1} | b0..b_{S-1}]
            alpha = [p for p in range(S)]
            beta = [S + p for p in range(S)]
        return alpha, beta

    def _build_dilations(self, D: Optional[int]) -> List[int]:
        # Build powers-of-two dilations up to chain length
        S = self.S
        if S < 2:
            return []
        if D is None:
            D_eff = max(1, int(math.ceil(math.log2(max(2, S)))))
        else:
            D_eff = max(1, int(D))
        dilations: List[int] = []
        d = 1
        for _ in range(D_eff):
            if d < S:
                dilations.append(d)
            d *= 2
        return dilations
