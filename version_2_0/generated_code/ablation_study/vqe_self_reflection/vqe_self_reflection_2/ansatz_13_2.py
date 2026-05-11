from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil, floor
import numpy as np


class HKPSJ0_3C_ABC_iSEP_aAPSJ_PF_FDBg_pF(BaseVQEAnsatz):
    """HK+PSJ0-3C-ABC-iSEP-aAPSJ(γ per-irrep global)-PF-FDBg(A/B)-pF (stability-tuned).

    Device- and size-independent ansatz using only MolecularHamiltonian getters.

    Structure (per layer): 3-cycle backbone singles → immediate pair-doubles → ABC disjoint plaquettes →
    adaptive APSJ number-number phases (per-occupied local amplitudes + single global γ) → sparse mixer →
    pair-forest couplings → alternating FDB bridge (A/B, single global ψ). Final refinement pF is a global
    partial swap angle. All trainable DoFs are real rotation angles.

    Args:
        device: target device
        hamiltonian: MolecularHamiltonian with get_* API
        n_layers: number of layers; if None, set to max(2, min(6, ceil(min(n_occ,n_vir)/4))). Default None.
        rho_m: mixer density fraction in [0,1], default 0.5
        tau_topk: APSJ cumulative threshold for Top-k(i), default 0.8
        hf_kick_delta: small HF kick (RZ on occupied), default 0.02
        symmetry_breaking_eps: tiny fixed RZ seed per layer/qubit to break degeneracies, default 0.01
        gamma_max: clamp for global γ in APSJ, default 0.2
        rng_seed: seed for deterministic symmetry-breaking phases, default 23
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: Optional[int] = None,
        rho_m: float = 0.5,
        tau_topk: float = 0.8,
        hf_kick_delta: float = 0.02,
        symmetry_breaking_eps: float = 0.01,
        gamma_max: float = 0.2,
        rng_seed: int = 23,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        ne_act = self.hamiltonian.get_active_electrons()
        ne_tot = self.hamiltonian.get_electrons()
        n_elec = ne_act if 0 < ne_act <= self.n_qubits else min(ne_tot, self.n_qubits)

        # Occupied/virtual sets (simple contiguous HF occupancy model)
        self.occ: List[int] = list(range(n_elec))
        self.vir: List[int] = list(range(n_elec, self.n_qubits))
        self.n_occ: int = len(self.occ)
        self.n_vir: int = len(self.vir)
        self.m_min: int = min(self.n_occ, self.n_vir)

        # Hyperparameters
        if n_layers is None:
            auto_L = max(2, min(6, ceil(self.m_min / 4)))
            self.n_layers: int = int(auto_L)
        else:
            self.n_layers = max(1, int(n_layers))
        self.rho_m: float = float(max(0.0, min(1.0, rho_m)))
        self.tau_topk: float = float(tau_topk)
        self.hf_kick_delta: float = float(hf_kick_delta)
        self.symmetry_breaking_eps: float = float(max(0.0, symmetry_breaking_eps))
        self.gamma_max: float = float(abs(gamma_max))
        self.rng_seed: int = int(rng_seed)

        # Capacity for ABC plaquettes
        self.Q_cap: int = floor(self.m_min / 2)

        # Deterministic tiny symmetry-breaking RZ phases per layer/qubit
        rs = np.random.RandomState(self.rng_seed)
        self.layer_sym_break: List[List[float]] = []
        for _ in range(self.n_layers):
            signs = rs.choice([-1.0, 1.0], size=(self.n_qubits,))
            self.layer_sym_break.append((self.symmetry_breaking_eps * signs).tolist())

        # Base one-to-one pairs (i->a) for rankings and sets
        self.base_pairs: List[Tuple[int, int]] = [(self.occ[i], self.vir[i]) for i in range(self.m_min)]

        # 3-cycle backbone per layer (cyclically shift virtuals)
        self.layer_backbone_pairs: List[List[Tuple[int, int]]] = []
        for ell in range(self.n_layers):
            s = ell % 3
            pairs = [
                (self.occ[i], self.vir[(i + s) % self.m_min]) for i in range(self.m_min)
            ] if self.m_min > 0 else []
            self.layer_backbone_pairs.append(pairs)

        # Immediate pair-doubles per layer (neighboring backbone pairs)
        self.layer_pair_doubles: List[List[Tuple[Tuple[int, int], Tuple[int, int]]]] = []
        for ell in range(self.n_layers):
            bp = self.layer_backbone_pairs[ell]
            doubles: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
            for k in range(0, len(bp) - 1, 2):
                (i0, a0) = bp[k]
                (i1, a1) = bp[k + 1]
                doubles.append(((i0, i1), (a0, a1)))
            self.layer_pair_doubles.append(doubles)

        # ABC disjoint plaquettes built once, cycled across layers
        A, B, C = self._build_abc_plaquettes()
        self.plaq_families: List[List[Tuple[int, int, int, int]]] = [A, B, C]
        self.layer_plaquettes: List[List[Tuple[int, int, int, int]]] = [self.plaq_families[ell % 3] for ell in range(self.n_layers)]

        # APSJ Top-k per occupied with normalized weights
        self.topk_map: Dict[int, List[Tuple[int, float]]] = self._build_topk()

        # Sparse mixer edges: choose top ceil(rho_m*m_min) base pairs by weight
        ranked_pairs = sorted(self.base_pairs, key=lambda ia: self._pair_weight(ia[0], ia[1]), reverse=True)
        self.mixer_edges: List[Tuple[int, int]] = ranked_pairs[: ceil(self.rho_m * self.m_min)]

        # Pair-forest: simple chain over ranked pairs
        self.forest_edges: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for k in range(len(ranked_pairs) - 1):
            self.forest_edges.append((ranked_pairs[k], ranked_pairs[k + 1]))

        # FDB global bridges A/B (disjoint if possible)
        self.fdb_A: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        self.fdb_B: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        if len(ranked_pairs) >= 2:
            self.fdb_A = (ranked_pairs[0], ranked_pairs[-1])
        if len(ranked_pairs) >= 4:
            self.fdb_B = (ranked_pairs[1], ranked_pairs[-2])
        else:
            self.fdb_B = self.fdb_A
        self.layer_fdb_choice: List[Optional[Tuple[Tuple[int, int], Tuple[int, int]]]] = []
        for ell in range(self.n_layers):
            self.layer_fdb_choice.append(self.fdb_A if (ell % 2 == 0) else self.fdb_B)

        # Parameter counting: global scalars (gamma_global, psi_global, pF_global) + per-layer locals
        self.layer_param_counts: List[int] = []
        total = 3  # gamma_global, psi_global, pF_global
        for ell in range(self.n_layers):
            count = 0
            count += len(self.layer_backbone_pairs[ell])  # backbone singles
            count += len(self.layer_pair_doubles[ell])    # pair-doubles
            count += 3 * len(self.layer_plaquettes[ell])  # plaquettes (eta,zeta,chi)
            count += self.n_occ                           # APSJ zeta_i per occupied
            count += len(self.mixer_edges)                # sparse mixer
            count += len(self.forest_edges)               # pair-forest
            # FDB uses global psi -> no per-layer param
            self.layer_param_counts.append(count)
            total += count
        self.n_params = total

    def _pair_weight(self, i: int, a: int) -> float:
        # Simple deterministic proxy: prefer lower-index virtuals
        idx = self.vir.index(a) if a in self.vir else 0
        return 1.0 / (1.0 + idx)

    def _build_topk(self) -> Dict[int, List[Tuple[int, float]]]:
        topk: Dict[int, List[Tuple[int, float]]] = {}
        for i in self.occ:
            wts = [(a, self._pair_weight(i, a)) for a in self.vir]
            if not wts:
                topk[i] = []
                continue
            mass = sum(w for _, w in wts)
            normed = [(a, (w / mass if mass > 0 else 0.0)) for a, w in wts]
            normed.sort(key=lambda t: t[1], reverse=True)
            k = 2
            if len(normed) >= 3:
                if normed[0][1] + normed[1][1] < self.tau_topk:
                    k = 3
            k = min(k, len(normed))
            topk[i] = normed[:k]
        return topk

    def _build_abc_plaquettes(self) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        # Disjoint greedy selection, trimmed to Q_cap per family
        occ_pairs: List[Tuple[int, int]] = []
        for x in range(self.n_occ):
            for y in range(x + 1, self.n_occ):
                occ_pairs.append((self.occ[x], self.occ[y]))
        vir_pairs: List[Tuple[int, int]] = []
        for x in range(self.n_vir):
            for y in range(x + 1, self.n_vir):
                vir_pairs.append((self.vir[x], self.vir[y]))
        L = min(len(occ_pairs), len(vir_pairs))
        candidates: List[Tuple[int, int, int, int]] = []
        for k in range(L):
            (i, j) = occ_pairs[k]
            (a, b) = vir_pairs[k]
            candidates.append((i, j, a, b))

        A: List[Tuple[int, int, int, int]] = []
        B: List[Tuple[int, int, int, int]] = []
        C: List[Tuple[int, int, int, int]] = []
        usedA, usedB, usedC = set(), set(), set()
        for P in candidates:
            (i, j, a, b) = P
            if len(A) < self.Q_cap and i not in usedA and j not in usedA and a not in usedA and b not in usedA:
                A.append(P); usedA.update([i, j, a, b]); continue
            if len(B) < self.Q_cap and i not in usedB and j not in usedB and a not in usedB and b not in usedB:
                B.append(P); usedB.update([i, j, a, b]); continue
            if len(C) < self.Q_cap and i not in usedC and j not in usedC and a not in usedC and b not in usedC:
                C.append(P); usedC.update([i, j, a, b]); continue
            if len(A) >= self.Q_cap and len(B) >= self.Q_cap and len(C) >= self.Q_cap:
                break
        return A, B, C

    def _apply_hf_state(self) -> None:
        if self.n_qubits == 0:
            return
        bs = qml.numpy.zeros((self.n_qubits,), dtype=int)
        if self.n_occ > 0:
            bs[: self.n_occ] = 1
        qml.BasisState(state=bs, wires=list(range(self.n_qubits)))

    def _apply_cp(self, phi: float, w1: int, w2: int) -> None:
        if w1 == w2:
            return
        # Avoid problematic truth-testing on autodiff types; only short-circuit for plain scalars
        if isinstance(phi, (int, float, np.floating)) and phi == 0.0:
            return
        qml.CPhase(phi, wires=[w1, w2])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector with length n_params. Do not modify in-place.
        """
        # Prepare HF and preamble phases
        self._apply_hf_state()
        for w in self.occ:
            qml.RZ(phi=self.hf_kick_delta, wires=w)
        # Fixed small symmetry-breaking RZ per layer/qubit
        for ell in range(self.n_layers):
            phases = self.layer_sym_break[ell]
            for w in range(self.n_qubits):
                if phases[w] != 0.0:
                    qml.RZ(phi=phases[w], wires=w)

        # Global scalars (shared across layers)
        idx = 0
        gamma_global = 0.0
        psi_global = 0.0
        pF_global = 0.0
        if idx < len(params):
            gamma_global = params[idx]; idx += 1
        if idx < len(params):
            psi_global = params[idx]; idx += 1
        if idx < len(params):
            pF_global = params[idx]; idx += 1
        # clamp gamma for stability (differentiable clip)
        gamma_global = qml.numpy.clip(gamma_global, -self.gamma_max, self.gamma_max)

        # Layers
        for ell in range(self.n_layers):
            # 3-cycle backbone singles
            for (i, a) in self.layer_backbone_pairs[ell]:
                if idx >= len(params):
                    break
                theta = params[idx]; idx += 1
                qml.SingleExcitation(theta, wires=[i, a])

            # Immediate pair-doubles
            for ((i0, i1), (a0, a1)) in self.layer_pair_doubles[ell]:
                if idx >= len(params):
                    break
                kappa = params[idx]; idx += 1
                qml.DoubleExcitation(kappa, wires=[i0, i1, a0, a1])

            # ABC plaquettes (eta, zeta, chi per plaquette)
            for (i, j, a, b) in self.layer_plaquettes[ell]:
                if idx + 2 >= len(params):
                    break
                eta = params[idx]; zeta = params[idx + 1]; chi = params[idx + 2]; idx += 3
                # core double-excitation mixing
                qml.DoubleExcitation(eta, wires=[i, j, a, b])
                # diagonal number-number phases (CP on |11>) with negative sign to implement e^{-i α n n}
                self._apply_cp(phi=-zeta, w1=i, w2=a)
                self._apply_cp(phi=-zeta, w1=j, w2=b)
                self._apply_cp(phi=-chi, w1=i, w2=b)
                self._apply_cp(phi=-chi, w1=j, w2=a)

            # APSJ per occupied: zeta_i local amplitude and global gamma on virtual-virtual pair
            # Collect per-occupied local amplitudes for this layer
            zetas_layer: List[float] = []
            for _ in range(self.n_occ):
                if idx < len(params):
                    zetas_layer.append(params[idx]); idx += 1
                else:
                    zetas_layer.append(0.0)
            for ii, i in enumerate(self.occ):
                z_i = zetas_layer[ii] if ii < len(zetas_layer) else 0.0
                top_list = self.topk_map.get(i, [])
                if not top_list:
                    continue
                # first factor: CP(i,a) with angle - z_i * w_hat
                for a, w_hat in top_list:
                    self._apply_cp(phi=-(z_i * w_hat), w1=i, w2=a)
                # second factor (virtual-virtual) using two heaviest virtuals
                if len(top_list) >= 2:
                    (a1, w1), (a2, w2) = top_list[0], top_list[1]
                    self._apply_cp(phi=-(gamma_global * z_i * w1 * w2), w1=a1, w2=a2)

            # Sparse mixer: single-excitation on selected edges
            for (i, a) in self.mixer_edges:
                if idx >= len(params):
                    break
                phi_ang = params[idx]; idx += 1
                qml.SingleExcitation(phi_ang, wires=[i, a])

            # Pair-forest: PSWAP on virtuals along forest edges
            for ((_, a0), (_, a1)) in self.forest_edges:
                if idx >= len(params):
                    break
                omega = params[idx]; idx += 1
                qml.PSWAP(omega, wires=[a0, a1])

            # FDB global bridge (A on even ell, B on odd ell): use psi_global
            pair = self.layer_fdb_choice[ell]
            if pair is not None:
                (p0, p1) = pair
                (_, a0) = p0
                (_, a1) = p1
                qml.PSWAP(psi_global, wires=[a0, a1])

        # Final refinement pF: light partial swaps on first and last backbone pairs
        if self.m_min >= 1:
            i0, a0 = self.base_pairs[0]
            qml.PSWAP(pF_global, wires=[i0, a0])
        if self.m_min >= 2:
            i1, a1 = self.base_pairs[-1]
            qml.PSWAP(pF_global, wires=[i1, a1])
