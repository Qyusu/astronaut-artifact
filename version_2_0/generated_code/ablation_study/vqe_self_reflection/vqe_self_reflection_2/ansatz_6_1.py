from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class HK3CPDCPAnsatz(BaseVQEAnsatz):
    """HF‑Kicked 3‑Cycle Pair‑Dressed Backbone with Inter‑Pair Cross‑Plaquettes (HK‑3CPD‑CP).

    This implementation follows the refined design with:
      - HF preparation in the computational basis (default)
      - Optional pre-layer kick and dimer seeding
      - 3-cycle backbone across disjoint matchings (fermionic SWAP-based, particle-number conserving)
      - Pair-dressed updates on a cycling set
      - Inter-pair cross-plaquette XY + differential RZZ couplings (stabilized with clipping)
      - Per-layer mixers and lightweight tree/FSWAP network scheduling (linear-depth adjacency)

    The structure and parameterization scale linearly with the number of qubits and are independent
    of the specific system size beyond counts derived from the Hamiltonian interface.

    Notes:
      - Only the allowed MolecularHamiltonian get_* methods are used.
      - This class does not initialize trainable parameters; an optimizer should supply them.
      - All hyperparameters have defaults and are set to robust values for general accuracy.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        enable_clifford_loader: bool = False,
        pre_layer_kick: bool = True,
        dimer_preparation: bool = True,
        mixer_density: float = 0.5,
        cross_fraction_small: float = 1.0 / 3.0,
        cross_fraction_large: float = 0.5,
        zeta_max: float = 0.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes (only via allowed API)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_act_elec = self.hamiltonian.get_active_electrons()
        if not isinstance(n_act_elec, int) or n_act_elec <= 0:
            n_act_elec = self.hamiltonian.get_electrons()
            if not isinstance(n_act_elec, int) or n_act_elec <= 0:
                # Conservative fallback if electron count is unavailable
                n_act_elec = min(self.n_qubits // 2, self.n_qubits)

        # Layer count heuristic: L = clamp(ceil(eta/2), 3, 6)
        if L is None:
            L_candidate = int(math.ceil(n_act_elec / 2.0))
            self.L: int = max(3, min(6, L_candidate))
        else:
            self.L = max(1, int(L))

        # Hyperparameters
        self.enable_clifford_loader: bool = bool(enable_clifford_loader)
        self.pre_layer_kick: bool = bool(pre_layer_kick)
        self.dimer_preparation: bool = bool(dimer_preparation)
        self.mixer_density: float = float(mixer_density)
        self.cross_fraction_small: float = float(cross_fraction_small)
        self.cross_fraction_large: float = float(cross_fraction_large)
        self.zeta_max: float = float(zeta_max)

        # Define occupied/virtual partitions deterministically from counts
        self.n_occ: int = max(0, min(n_act_elec, self.n_qubits))
        self.occ: List[int] = list(range(self.n_occ))
        self.vir: List[int] = list(range(self.n_occ, self.n_qubits))
        self.K: int = min(len(self.occ), len(self.vir))  # number of occ-vir pairs available

        # Build three disjoint matchings by cyclically shifting virtual indices
        self.matchings: List[List[Tuple[int, int]]] = [
            self._build_cyclic_matching(shift=s) for s in range(3)
        ]

        # Pair sets cycle A/B/C as matchings 0/1/2
        self.pair_sets: List[List[Tuple[int, int]]] = [self.matchings[0], self.matchings[1], self.matchings[2]]

        # Per-layer selected matching index s(ell) = ell % 3; pair-set index t(ell) = ell % 3
        # Build cross-plaquettes for each matching. Fraction depends on small vs large active space.
        frac = self.cross_fraction_small if self.n_qubits < 8 else self.cross_fraction_large
        self.plaquettes_by_matching: List[List[Tuple[Tuple[int, int], Tuple[int, int]]]] = [
            self._build_cross_plaquettes(self.matchings[m], frac) for m in range(3)
        ]

        # Mixer selection S_Γ^(ell) equals the active matching for that layer (density affects how many pairs used)
        self.mixer_pairs_by_matching: List[List[Tuple[int, int]]] = [
            self._select_mixer_pairs(self.matchings[m], self.mixer_density) for m in range(3)
        ]

        # Fermionic SWAP scheduling edges (linear-depth): even and odd layers over a line topology
        self.even_edges: List[Tuple[int, int]] = [(w, w + 1) for w in range(0, self.n_qubits - 1, 2)]
        self.odd_edges: List[Tuple[int, int]] = [(w, w + 1) for w in range(1, self.n_qubits - 1, 2)]

        # Precompute per-layer counts for parameter accounting
        self.Q_by_matching: List[int] = [len(self.plaquettes_by_matching[m]) for m in range(3)]
        self.K_by_matching: List[int] = [len(self.matchings[m]) for m in range(3)]
        self.S_by_matching: List[int] = [len(self.mixer_pairs_by_matching[m]) for m in range(3)]

        E1 = len(self.even_edges)
        E2 = len(self.odd_edges)

        # Total number of parameters
        pre_params = 0
        if self.pre_layer_kick:
            pre_params += self.n_qubits  # delta per qubit
        if self.dimer_preparation:
            pre_params += 2 * self.K  # alpha & beta per initial pair (matching 0)

        per_layer_params = 0
        # Use average across cycle (they are equal by construction here), but compute explicitly per layer
        for ell in range(self.L):
            s = ell % 3
            K_s = self.K_by_matching[s]
            Q_s = self.Q_by_matching[s]
            S_s = self.S_by_matching[s]
            # D_Γ(+/- zeta) per pair + backbone theta per pair
            per_layer_params += K_s  # zeta per pair
            per_layer_params += K_s  # theta per pair
            # Pair-dressed
            per_layer_params += K_s  # kappa per pair (cycling set)
            # Cross-plaquettes (eta and zeta per plaquette)
            per_layer_params += 2 * Q_s
            # C_Γ phases per qubit
            per_layer_params += self.n_qubits
            # Mixer vars per selected pairs
            per_layer_params += S_s
            # U_tree (IsingZZ on even and odd edges)
            per_layer_params += E1 + E2
            # pFSWAP networks
            per_layer_params += E1  # pFSWAP_1 (even)
            per_layer_params += E2  # pFSWAP_2 (odd)

        self.n_params: int = pre_params + per_layer_params

    def _build_cyclic_matching(self, shift: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.K == 0:
            return pairs
        Lv = len(self.vir)
        for i in range(self.K):
            j = (i + shift) % Lv if Lv > 0 else 0
            pairs.append((self.occ[i], self.vir[j]))
        return pairs

    def _build_cross_plaquettes(
        self, pairs: List[Tuple[int, int]], frac: float
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        # Choose disjoint pairs-of-pairs consecutively
        if not pairs:
            return []
        q_target = int(math.floor(len(pairs) * max(0.0, min(1.0, frac))))
        q_target = max(0, min(q_target, len(pairs) // 2))
        chosen: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for k in range(q_target):
            p1 = pairs[2 * k]
            p2 = pairs[2 * k + 1]
            chosen.append((p1, p2))
        return chosen

    def _select_mixer_pairs(
        self, pairs: List[Tuple[int, int]], density: float
    ) -> List[Tuple[int, int]]:
        if not pairs:
            return []
        k_target = int(math.ceil(max(0.0, min(1.0, density)) * len(pairs)))
        return pairs[:k_target]

    def _apply_hf_reference(self) -> None:
        # Prepare a computational-basis HF state: set first n_occ qubits to 1, rest to 0
        if self.n_qubits <= 0:
            return
        occ_bits = [1 if w < self.n_occ else 0 for w in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK-3CPD-CP ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Do not reassign or mutate; consume by index only.
        """
        # Initialize Hartree-Fock reference (computational basis)
        self._apply_hf_reference()

        # Optional: placeholder for a fixed Clifford/Givens loader (non-trainable). Disabled by default.
        # If enabled in future, insert fixed qml.QubitUnitary or compiled rotations here (no trainable params).

        idx = 0

        # Pre-layer kick and dimer seeding
        if self.pre_layer_kick:
            for w in range(self.n_qubits):
                angle = params[idx]
                idx += 1
                qml.RZ(phi=angle, wires=w)
        if self.dimer_preparation and self.K > 0:
            init_pairs = self.matchings[0]
            for (i, a) in init_pairs:
                alpha = params[idx]
                idx += 1
                beta = params[idx]
                idx += 1
                # Light correlated dimer: FSWA P exchange then weak ZZ phase
                qml.FermionicSWAP(phi=alpha, wires=[i, a])
                qml.IsingZZ(phi=beta, wires=[i, a])

        # Main layered structure
        E1 = len(self.even_edges)
        E2 = len(self.odd_edges)

        for ell in range(self.L):
            s = ell % 3  # matching index for backbone and mixers
            t = ell % 3  # cycling pair set index

            matching_pairs = self.matchings[s]
            pair_set_pairs = self.pair_sets[t]
            cross_plaquettes = self.plaquettes_by_matching[s]
            mixer_pairs = self.mixer_pairs_by_matching[s]

            # Dressing + backbone per pair
            for (i, a) in matching_pairs:
                zeta = params[idx]
                idx += 1
                # Pre-dress (diagonal phases with opposite sign)
                qml.RZ(phi=zeta, wires=i)
                qml.RZ(phi=-zeta, wires=a)

                theta = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=theta, wires=[i, a])

                # Undo dressing
                qml.RZ(phi=-zeta, wires=i)
                qml.RZ(phi=zeta, wires=a)

            # Pair-dressed updates on cycling set
            for (i, a) in pair_set_pairs:
                kappa = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=kappa, wires=[i, a])

            # Cross-plaquette XY + differential RZZ with clipping
            for ((i, a), (j, b)) in cross_plaquettes:
                eta = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=eta, wires=[i, a])
                qml.FermionicSWAP(phi=eta, wires=[j, b])

                zetaP_raw = params[idx]
                idx += 1
                zetaP = qml.numpy.clip(zetaP_raw, -self.zeta_max, self.zeta_max)
                # Differential: +ZZ on (i,j) and -ZZ on (a,b)
                qml.IsingZZ(phi=zetaP, wires=[i, j])
                qml.IsingZZ(phi=-zetaP, wires=[a, b])

            # Local phases C_Γ across all qubits
            for w in range(self.n_qubits):
                phi_w = params[idx]
                idx += 1
                qml.RZ(phi=phi_w, wires=w)

            # Mixer on selected pairs
            for (i, a) in mixer_pairs:
                varphi = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=varphi, wires=[i, a])

            # U_tree: ZZ couplings along even and odd edges (linear-depth, number-conserving)
            for (u, v) in self.even_edges:
                beta_e = params[idx]
                idx += 1
                qml.IsingZZ(phi=beta_e, wires=[u, v])
            for (u, v) in self.odd_edges:
                nu_e = params[idx]
                idx += 1
                qml.IsingZZ(phi=nu_e, wires=[u, v])

            # pFSWAP networks for scheduling long-range couplings (angle parameters are trainable)
            for (u, v) in self.even_edges:
                eta_p = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=eta_p, wires=[u, v])
            for (u, v) in self.odd_edges:
                eta_tilde = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=eta_tilde, wires=[u, v])

        # Optional: one could add an assertion to verify idx == self.n_params during development.
        # However, avoid raising inside production VQE circuit.
        # if idx != self.n_params:
        #     qml.defer_measurements()  # no-op placeholder to keep the circuit valid if needed.
