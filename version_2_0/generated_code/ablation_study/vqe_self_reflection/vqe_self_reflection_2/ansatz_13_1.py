from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil, floor
import numpy as np


class HKPSJ0Ansatz(BaseVQEAnsatz):
    """HK+PSJ0; 3-Cycle Backbone → Pair-Doubles → ABC Plaquettes → APSJ → Sparse Mixer → Pair-Forest → Alternating FDB → pPSWAP.

    Deterministic, device-independent construction based only on MolecularHamiltonian getters.

    Hyperparameters are kept with safe defaults derived from the idea: small HF kick, small symmetry-breaking RZ,
    ABC plaquettes capped by Q = floor(min(|occ|,|vir|)/2), sparse mixer density, Top-k selection for APSJ, and
    per-layer A/B alternating FDB. All diagonal number-number gadgets are implemented with Z, ZZ Pauli rotations.

    Args:
        device: backend device (provided by framework)
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        n_layers (int, optional): number of HKPSJ0 layers. Default 2.
        rho_m (float, optional): mixer density fraction in [0,1]. Default 0.5.
        tau_topk (float, optional): APSJ Top-k promotion threshold. Default 0.8.
        hf_kick_delta (float, optional): small HF kick phase on occupied orbitals. Default 0.02.
        symmetry_breaking_eps (float, optional): tiny RZ seed per layer and qubit. Default 0.01.
        pfswap_phi (float, optional): final refinement PSWAP angle. Default 0.05.
        gamma_max (float, optional): |gamma| clipping in APSJ. Default 0.2.
        rng_seed (int, optional): seed for deterministic symmetry-breaking phases. Default 23.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_m: float = 0.5,
        tau_topk: float = 0.8,
        hf_kick_delta: float = 0.02,
        symmetry_breaking_eps: float = 0.01,
        pfswap_phi: float = 0.05,
        gamma_max: float = 0.2,
        rng_seed: int = 23,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        # Use provided API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_layers: int = max(1, int(n_layers))
        self.rho_m: float = float(max(0.0, min(1.0, rho_m)))
        self.tau_topk: float = float(tau_topk)
        self.hf_kick_delta: float = float(hf_kick_delta)
        self.symmetry_breaking_eps: float = float(max(0.0, symmetry_breaking_eps))
        self.pfswap_phi: float = float(pfswap_phi)
        self.gamma_max: float = float(abs(gamma_max))
        self.rng_seed: int = int(rng_seed)

        # Build basic orbital partitions using only allowed getters
        n_elec_active = self.hamiltonian.get_active_electrons()
        n_elec_total = self.hamiltonian.get_electrons()
        n_elec = n_elec_active if 0 < n_elec_active <= self.n_qubits else min(n_elec_total, self.n_qubits)

        self.occ: List[int] = list(range(n_elec))
        self.vir: List[int] = list(range(n_elec, self.n_qubits))
        self.n_occ = len(self.occ)
        self.n_vir = len(self.vir)
        self.m_min = min(self.n_occ, self.n_vir)
        self.Q_cap = floor(self.m_min / 2)

        # Deterministic small symmetry-breaking phases per layer and per qubit
        # Fixed classical numbers (no randomness during circuit execution)
        rs = np.random.RandomState(self.rng_seed)
        self.layer_sym_break: List[List[float]] = []
        for _ in range(self.n_layers):
            signs = rs.choice([-1.0, 1.0], size=(self.n_qubits,))
            phases = (self.symmetry_breaking_eps * signs).tolist()
            self.layer_sym_break.append(phases)

        # Backbone base matching pairs (i->a)
        self.base_pairs: List[Tuple[int, int]] = [(self.occ[i], self.vir[i]) for i in range(self.m_min)]

        # Precompute 3-cycle backbone pairings per layer by cyclically shifting virtuals
        self.layer_backbone_pairs: List[List[Tuple[int, int]]] = []
        for ell in range(self.n_layers):
            shift = ell % 3
            pairs = [(self.occ[i], self.vir[(i + shift) % self.m_min]) for i in range(self.m_min)] if self.m_min > 0 else []
            self.layer_backbone_pairs.append(pairs)

        # Immediate pair-doubles per layer: neighbor pairing within the chosen backbone pairing
        self.layer_pair_doubles: List[List[Tuple[Tuple[int, int], Tuple[int, int]]]] = []
        for ell in range(self.n_layers):
            bp = self.layer_backbone_pairs[ell]
            doubles = []
            for k in range(0, len(bp) - 1, 2):
                (i0, a0) = bp[k]
                (i1, a1) = bp[k + 1]
                doubles.append(((i0, i1), (a0, a1)))
            self.layer_pair_doubles.append(doubles)

        # ABC plaquette families (disjoint within each family and trimmed to Q_cap)
        A, B, C = self._build_abc_plaquettes()
        self.plaq_families: List[List[Tuple[int, int, int, int]]] = [A, B, C]
        # Layer family choice cycles A->B->C
        self.layer_plaquettes: List[List[Tuple[int, int, int, int]]] = [self.plaq_families[ell % 3] for ell in range(self.n_layers)]

        # APSJ Top-k map and normalized weights
        self.topk_map: Dict[int, List[Tuple[int, float]]] = self._build_topk_apjs()

        # Sparse mixer edges S: top ceil(rho_m * m_min) edges from base pairs
        self.mixer_edges: List[Tuple[int, int]] = self.base_pairs[: ceil(self.rho_m * self.m_min)]

        # Pair-forest edges: connect consecutive base pairs to form a simple spanning forest
        self.forest_edges: List[Tuple[Tuple[int, int], Tuple[int, int]]]= []
        if len(self.base_pairs) > 1:
            for k in range(len(self.base_pairs) - 1):
                self.forest_edges.append((self.base_pairs[k], self.base_pairs[k + 1]))

        # FDB A/B deterministic choices
        self.fdb_A: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        self.fdb_B: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        if len(self.base_pairs) >= 2:
            self.fdb_A = (self.base_pairs[0], self.base_pairs[-1])
        if len(self.base_pairs) >= 4:
            self.fdb_B = (self.base_pairs[1], self.base_pairs[-2])
        if self.fdb_B is None:
            self.fdb_B = self.fdb_A

        # Pre-compute per-layer FDB selection (A on odd layers, B on even layers; 0-indexed: ell%2==0 -> A)
        self.layer_fdb: List[Optional[Tuple[Tuple[int, int], Tuple[int, int]]]] = []
        for ell in range(self.n_layers):
            self.layer_fdb.append(self.fdb_A if (ell % 2 == 0) else self.fdb_B)

        # Count trainable parameters per layer and total
        self.layer_param_counts: List[int] = []
        total = 0
        for ell in range(self.n_layers):
            count = 0
            # Backbone singles: one angle per backbone pair
            count += len(self.layer_backbone_pairs[ell])
            # Pair-doubles: one angle per double
            count += len(self.layer_pair_doubles[ell])
            # Plaquettes: 3 angles per plaquette
            count += 3 * len(self.layer_plaquettes[ell])
            # APSJ: zeta_i per occupied + one gamma per layer
            count += self.n_occ + 1
            # Sparse mixer: one angle per edge
            count += len(self.mixer_edges)
            # Pair-forest: one angle per forest edge
            count += len(self.forest_edges)
            # FDB: one angle if selected
            count += 1 if self.layer_fdb[ell] is not None else 0

            self.layer_param_counts.append(count)
            total += count

        self.n_params = total

    def _build_abc_plaquettes(self) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        """Deterministic ABC plaquette families using greedy disjointness and trim to Q_cap.
        Returns three lists of quadruples (i, j, a, b) with i<j in occ, a<b in vir.
        """
        occ_pairs: List[Tuple[int, int]] = []
        for x in range(self.n_occ):
            for y in range(x + 1, self.n_occ):
                occ_pairs.append((self.occ[x], self.occ[y]))
        vir_pairs: List[Tuple[int, int]] = []
        for x in range(self.n_vir):
            for y in range(x + 1, self.n_vir):
                vir_pairs.append((self.vir[x], self.vir[y]))

        candidates: List[Tuple[int, int, int, int]] = []
        L = min(len(occ_pairs), len(vir_pairs))
        for k in range(L):
            i, j = occ_pairs[k]
            a, b = vir_pairs[k]
            candidates.append((i, j, a, b))

        A: List[Tuple[int, int, int, int]] = []
        B: List[Tuple[int, int, int, int]] = []
        C: List[Tuple[int, int, int, int]] = []
        usedA: set = set()
        usedB: set = set()
        usedC: set = set()

        for P in candidates:
            (i, j, a, b) = P
            # Try add to A then B then C with disjointness
            if len(A) < self.Q_cap and (i not in usedA) and (j not in usedA) and (a not in usedA) and (b not in usedA):
                A.append(P)
                usedA.update([i, j, a, b])
                continue
            if len(B) < self.Q_cap and (i not in usedB) and (j not in usedB) and (a not in usedB) and (b not in usedB):
                B.append(P)
                usedB.update([i, j, a, b])
                continue
            if len(C) < self.Q_cap and (i not in usedC) and (j not in usedC) and (a not in usedC) and (b not in usedC):
                C.append(P)
                usedC.update([i, j, a, b])
                continue
            # stop early if all full
            if len(A) >= self.Q_cap and len(B) >= self.Q_cap and len(C) >= self.Q_cap:
                break

        return A, B, C

    def _pair_weight(self, i: int, a: int) -> float:
        """Deterministic proxy weight: prefer lower-lying virtuals; normalized later per occupied i.
        w_pair(i,a) ~ 1/(1 + rank_of_virtual(a)).
        """
        if a in self.vir:
            idx = self.vir.index(a)
        else:
            idx = 0
        return 1.0 / (1.0 + idx)

    def _build_topk_apjs(self) -> Dict[int, List[Tuple[int, float]]]:
        """Build Top-k set for each occupied i with normalized weights and tau-based promotion.
        Returns dict i -> list of (a, w_hat) sorted by weight.
        """
        topk: Dict[int, List[Tuple[int, float]]] = {}
        for i in self.occ:
            weights = [(a, self._pair_weight(i, a)) for a in self.vir]
            if not weights:
                topk[i] = []
                continue
            # Normalize by mass M2_i
            M2 = sum(w for _, w in weights)
            weights = [(a, (w / M2 if M2 > 0 else 0.0)) for a, w in weights]
            # sort descending by normalized weight
            weights.sort(key=lambda t: t[1], reverse=True)
            # choose k=2 or promote to 3 if sum of top2 < tau
            k = 2
            if len(weights) >= 3:
                s2 = weights[0][1] + weights[1][1]
                if s2 < self.tau_topk:
                    k = 3
            k = min(k, len(weights))
            topk[i] = weights[:k]
        return topk

    def _apply_hf_state(self) -> None:
        """Prepare Hartree-Fock reference |HF> as a computational basis state (first n_occ ones)."""
        if self.n_qubits == 0:
            return
        bitstring = np.zeros((self.n_qubits,), dtype=int)
        if self.n_occ > 0:
            bitstring[: self.n_occ] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_qubits)))

    def _apply_nn_phase(self, theta: float, w1: int, w2: int) -> None:
        """Apply exp(-i theta n_{w1} n_{w2}) exactly via Z, ZZ (global phase omitted).
        Decomposition: exp(-i theta/4 (1 - Z1 - Z2 + Z1 Z2)) ≈ RZ(-theta/2) on w1 and w2, and PauliRot(theta/2,'ZZ').
        """
        if w1 == w2:
            return
        if theta == 0.0:
            return
        qml.RZ(phi=-theta / 2.0, wires=w1)
        qml.RZ(phi=-theta / 2.0, wires=w2)
        qml.PauliRot(theta=theta / 2.0, pauli_word="ZZ", wires=[w1, w2])

    def _apply_apjs_gadget(self, zeta_i: float, gamma_l, i: int, top_list: List[Tuple[int, float]]) -> None:
        """Apply APSJ diagonal gadget for occupied orbital i with Top-k virtuals and normalized weights."""
        if not top_list:
            return
        # clip gamma for stability without breaking autodiff
        g = qml.math.clip(gamma_l, -self.gamma_max, self.gamma_max)
        for a, w_hat in top_list:
            # exp(-i zeta_i * w_hat (n_i - 1) n_a) = exp(+i z/4 Z_i) * exp(-i z/4 Z_i Z_a)
            # Implemented as: RZ(-z/2) on i, PauliRot(z/2,'ZZ') on (i,a)
            z = zeta_i * w_hat
            if z != 0.0:
                qml.RZ(phi=-(z) / 2.0, wires=i)
                qml.PauliRot(theta=(z) / 2.0, pauli_word="ZZ", wires=[i, a])
        # quadratic term on the two heaviest virtuals if available
        if len(top_list) >= 2:
            a1, w1 = top_list[0]
            a2, w2 = top_list[1]
            theta = g * zeta_i * w1 * w2
            self._apply_nn_phase(theta=theta, w1=a1, w2=a2)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HKPSJ0 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of shape (n_params,). Do not modify in-place.
        """
        # 0) Prepare |HF> and small HF kick + symmetry-breaking RZ
        self._apply_hf_state()
        for w in self.occ:
            qml.RZ(phi=self.hf_kick_delta, wires=w)

        # tiny symmetry-breaking phases per layer
        # (fixed constants outside optimization for better convergence)
        for ell in range(self.n_layers):
            phases = self.layer_sym_break[ell]
            for w in range(self.n_qubits):
                if phases[w] != 0.0:
                    qml.RZ(phi=phases[w], wires=w)

        # 1) Layers
        idx = 0
        for ell in range(self.n_layers):
            # 1.1) 3-cycle backbone singles
            backbone_pairs = self.layer_backbone_pairs[ell]
            for (i, a) in backbone_pairs:
                if idx >= len(params):
                    break
                theta = params[idx]
                idx += 1
                qml.FermionicSingleExcitation(weight=theta, wires=[i, a])

            # 1.2) Immediate pair-doubles
            for ((i0, i1), (a0, a1)) in self.layer_pair_doubles[ell]:
                if idx >= len(params):
                    break
                theta = params[idx]
                idx += 1
                qml.FermionicDoubleExcitation(weight=theta, wires1=[i0, i1], wires2=[a0, a1])

            # 1.3) ABC plaquettes (one family per layer), three angles each
            for (i, j, a, b) in self.layer_plaquettes[ell]:
                if idx + 2 >= len(params):
                    break
                eta = params[idx]
                zeta = params[idx + 1]
                chi = params[idx + 2]
                idx += 3
                # non-diagonal double excitation core
                qml.FermionicDoubleExcitation(weight=eta, wires1=[i, j], wires2=[a, b])
                # diagonal number-number phases inside plaquette
                # apply zeta on matches (i,a),(j,b)
                self._apply_nn_phase(theta=zeta, w1=i, w2=a)
                self._apply_nn_phase(theta=zeta, w1=j, w2=b)
                # apply chi on cross terms (i,b),(j,a)
                self._apply_nn_phase(theta=chi, w1=i, w2=b)
                self._apply_nn_phase(theta=chi, w1=j, w2=a)

            # 1.4) APSJ per occupied (zeta_i per i) + gamma per layer
            # collect zeta_i
            zetas: List[float] = []
            for _ in range(self.n_occ):
                if idx >= len(params):
                    zetas.append(0.0)
                else:
                    zetas.append(params[idx])
                    idx += 1
            gamma_l = 0.0
            if idx < len(params):
                gamma_l = params[idx]
                idx += 1
            # apply gadgets
            for ii, i in enumerate(self.occ):
                zeta_i = zetas[ii] if ii < len(zetas) else 0.0
                self._apply_apjs_gadget(zeta_i=zeta_i, gamma_l=gamma_l, i=i, top_list=self.topk_map.get(i, []))

            # 1.5) Sparse mixer on selected edges (fermionic swap-like mixing)
            for (i, a) in self.mixer_edges:
                if idx >= len(params):
                    break
                phi = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=phi, wires=[i, a])

            # 1.6) Pair-forest couplings between pairs (mix via PSWAP on virtuals)
            for ((i0, a0), (i1, a1)) in self.forest_edges:
                if idx >= len(params):
                    break
                omega = params[idx]
                idx += 1
                qml.PSWAP(phi=omega, wires=[a0, a1])

            # 1.7) FDB alternating (A on odd, B on even) – single parameter per layer
            pair = self.layer_fdb[ell]
            if pair is not None and idx < len(params):
                psi = params[idx]
                idx += 1
                (p0, p1) = pair
                (i0, a0) = p0
                (i1, a1) = p1
                # bridge via PSWAP on virtuals to connect distant resonances
                qml.PSWAP(phi=psi, wires=[a0, a1])

        # 2) Final refinement: two PSWAPs (fixed small angles)
        if self.m_min >= 1:
            qml.PSWAP(phi=self.pfswap_phi, wires=[self.base_pairs[0][0], self.base_pairs[0][1]])
        if self.m_min >= 2:
            qml.PSWAP(phi=self.pfswap_phi, wires=[self.base_pairs[-1][0], self.base_pairs[-1][1]])
