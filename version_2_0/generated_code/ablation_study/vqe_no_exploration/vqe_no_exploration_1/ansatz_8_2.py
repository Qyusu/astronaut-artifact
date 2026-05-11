from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class LrRestoreMesSinglesUfpV3Ansatz(BaseVQEAnsatz):
    """LR-Restore-MES+Singles-UFP (v3)

    Backbone order:
        U_pair_loc^pruned · U_gem · U_SA-FLR2^(2) · U_F^\dagger · U_EXJX(core)
        · U_SA-FLR2^(1) · U_FP^\dagger · U_FP · U_F · U_MES(guarded) · U_singles
        · U_XJX^S2(early) · U_orb · |HF>

    The MES block uses per-matching shared angles with up to K_corr<=2
    orthonormal corrective modes u_k(edge) per matching (zero-mean), so that
        phi_edge = lambda_shared + sum_k alpha_k * u_k(edge).

    Hyperparameters default to accuracy-oriented yet size-aware choices.

    Args:
        device: wrapped execution device
        hamiltonian: MolecularHamiltonian (use only allowed getters)
        use_reference: prepare HF reference by flipping first N_e spins
        depth_orb: orbital-like brickwork SingleExcitation layers
        singles_k: number of virtual targets per occupied for singles
        k_pair: pruned localized singles count (additional to singles)
        k_gem: number of disjoint geminal double excitations
        r1: SA-FLR2 first stage depth (low-rank ZZ layers)
        r2: SA-FLR2 second stage depth
        echo_reps: echoed ZZ-X-ZZ repetitions in EXJX core
        enable_mes_corrections: enable guarded MES corrective modes
        k_corr_max: maximum corrective modes per matching (<=2 recommended)
        periodic_brickwork: allow wrap-around in brickwork matchings
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        use_reference: bool = True,
        depth_orb: int = 2,
        singles_k: int = 3,
        k_pair: Optional[int] = None,
        k_gem: Optional[int] = None,
        r1: Optional[int] = None,
        r2: Optional[int] = None,
        echo_reps: int = 1,
        enable_mes_corrections: bool = True,
        k_corr_max: int = 2,
        periodic_brickwork: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes (allowed getters only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        active_e = self.hamiltonian.get_active_electrons()
        if active_e is None or active_e <= 0:
            active_e = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(max(0, min(self.n_qubits, active_e)))

        # hyperparameters
        self.use_reference: bool = bool(use_reference)
        self.depth_orb: int = max(0, int(depth_orb))
        self.singles_k: int = max(0, int(singles_k))
        self.echo_reps: int = max(0, int(echo_reps))
        self.enable_mes_corrections: bool = bool(enable_mes_corrections)
        self.k_corr_max: int = max(0, int(k_corr_max))
        self.periodic_brickwork: bool = bool(periodic_brickwork)

        # chain/brickwork helpers
        self.edges_chain: List[Tuple[int, int]] = self._chain_edges()
        self.matchings: List[List[Tuple[int, int]]] = [
            self._brick_pairs(offset=0),
            self._brick_pairs(offset=1),
        ]

        # occupied/virtual partition and derived sets
        self.occ_indices: List[int] = list(range(min(self.n_electrons, self.n_qubits)))
        self.virt_indices: List[int] = list(range(len(self.occ_indices), self.n_qubits))

        # counts chosen for accuracy and size-awareness
        if k_pair is None:
            # few extra localized singles for refinement
            self.k_pair: int = min(6, max(0, len(self.occ_indices) * 2))
        else:
            self.k_pair = max(0, int(k_pair))

        if k_gem is None:
            self.k_gem: int = max(
                0,
                min(2, len(self.occ_indices) // 2, len(self.virt_indices) // 2),
            )
        else:
            self.k_gem = max(0, int(k_gem))

        # low-rank depths default to modest values that scale with edges
        num_edges = len(self.edges_chain)
        if r1 is None:
            self.r1: int = max(0, min(4, num_edges))
        else:
            self.r1 = max(0, int(r1))
        if r2 is None:
            self.r2: int = max(0, min(2, num_edges))
        else:
            self.r2 = max(0, int(r2))

        # build parameterized structures
        self.pairs_per_brick: int = self.n_qubits // 2
        self.singles_pairs: List[Tuple[int, int]] = self._build_singles_pairs()
        self.pair_loc_pairs: List[Tuple[int, int]] = self._build_pair_loc_pairs()
        self.gem_quads: List[Tuple[int, int, int, int]] = self._build_gem_quads()

        # MES corrective bases per matching (orthonormal, zero-mean)
        self.mes_Kcorr: List[int] = []
        self.mes_bases: List[List[List[float]]] = []  # [m][k][edge_idx]
        for m, pairs in enumerate(self.matchings):
            L = len(pairs)
            if not self.enable_mes_corrections or L <= 1 or self.k_corr_max <= 0:
                self.mes_Kcorr.append(0)
                self.mes_bases.append([])
                continue
            K = min(self.k_corr_max, max(0, L - 1))
            basis: List[List[float]] = []
            for k in range(K):
                vec = [math.sin(math.pi * (k + 1) * (j + 1) / (L + 1)) for j in range(L)]
                mu = sum(vec) / float(L)
                vec = [v - mu for v in vec]
                # Gram-Schmidt against previous
                for b in basis:
                    dot = sum(vb * vv for vb, vv in zip(b, vec))
                    vec = [vv - dot * vb for vv, vb in zip(vec, b)]
                norm = math.sqrt(max(1e-12, sum(vv * vv for vv in vec)))
                vec = [vv / norm for vv in vec]
                basis.append(vec)
            self.mes_Kcorr.append(len(basis))
            self.mes_bases.append(basis)

        # parameter counts per block
        self.num_orb_params: int = self.depth_orb * self.pairs_per_brick
        self.num_xjx_early_params: int = len(self.edges_chain)
        self.num_singles_params: int = len(self.singles_pairs)
        # MES: one shared lambda per matching + Kcorr alphas per matching
        self.num_mes_params: int = sum(1 + K for K in self.mes_Kcorr)
        # Frame transforms
        self.num_F_in_params: int = self.n_qubits
        self.num_FP_in_params: int = self.n_qubits
        self.num_FP_out_params: int = self.n_qubits
        self.num_SA1_params: int = self.r1 * len(self.edges_chain)
        self.num_EXJX_params: int = 2 * self.echo_reps * len(self.edges_chain)
        self.num_F_out_params: int = self.n_qubits
        self.num_SA2_params: int = self.r2 * len(self.edges_chain)
        self.num_gem_params: int = len(self.gem_quads)
        self.num_pair_loc_params: int = len(self.pair_loc_pairs)

        # total parameters
        self.n_params = (
            self.num_orb_params
            + self.num_xjx_early_params
            + self.num_singles_params
            + self.num_mes_params
            + self.num_F_in_params
            + self.num_FP_in_params
            + self.num_FP_out_params
            + self.num_SA1_params
            + self.num_EXJX_params
            + self.num_F_out_params
            + self.num_SA2_params
            + self.num_gem_params
            + self.num_pair_loc_params
        )

    # -------------------------- topology helpers --------------------------

    def _chain_edges(self) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(max(0, self.n_qubits - 1))]

    def _brick_pairs(self, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = 1 if (offset % 2 == 1) else 0
        i = start
        while i + 1 < self.n_qubits:
            pairs.append((i, i + 1))
            i += 2
        if self.periodic_brickwork and (self.n_qubits % 2 == 1) and self.n_qubits > 1:
            last = self.n_qubits - 1
            if (last, 0) not in pairs and (0, last) not in pairs:
                pairs.append((last, 0))
        return pairs

    def _build_singles_pairs(self) -> List[Tuple[int, int]]:
        if not self.occ_indices or not self.virt_indices or self.singles_k <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        V = len(self.virt_indices)
        for oi, p in enumerate(self.occ_indices):
            take = min(self.singles_k, V)
            for t in range(take):
                a = self.virt_indices[(oi * self.singles_k + t) % V]
                pair = (p, a) if p < a else (a, p)
                pairs.append(pair)
        # deduplicate, keep order
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for pr in pairs:
            if pr not in seen:
                seen.add(pr)
                uniq.append(pr)
        return uniq

    def _build_pair_loc_pairs(self) -> List[Tuple[int, int]]:
        # prioritize close-by indices
        all_pairs: List[Tuple[int, int]] = []
        for p in self.occ_indices:
            for a in self.virt_indices:
                all_pairs.append((p, a) if p < a else (a, p))
        all_pairs = sorted(set(all_pairs), key=lambda pr: abs(pr[0] - pr[1]))
        return all_pairs[: self.k_pair]

    def _build_gem_quads(self) -> List[Tuple[int, int, int, int]]:
        quads: List[Tuple[int, int, int, int]] = []
        occ_pairs: List[Tuple[int, int]] = []
        virt_pairs: List[Tuple[int, int]] = []
        for i in range(0, len(self.occ_indices) - 1, 2):
            occ_pairs.append((self.occ_indices[i], self.occ_indices[i + 1]))
        for i in range(0, len(self.virt_indices) - 1, 2):
            virt_pairs.append((self.virt_indices[i], self.virt_indices[i + 1]))
        take = min(self.k_gem, len(occ_pairs), len(virt_pairs))
        for t in range(take):
            i, j = occ_pairs[t]
            a, b = virt_pairs[t]
            quads.append((i, j, a, b))
        return quads

    # ------------------------------ blocks ------------------------------

    def _prepare_reference(self) -> None:
        if self.use_reference and self.n_electrons > 0:
            for w in range(min(self.n_electrons, self.n_qubits)):
                qml.PauliX(wires=w)

    def _U_orb(self, params: qml.numpy.ndarray, idx: int) -> int:
        for l in range(self.depth_orb):
            pairs = self._brick_pairs(offset=l)
            for (i, j) in pairs:
                qml.SingleExcitation(phi=params[idx], wires=[i, j])
                idx += 1
        return idx

    def _U_XJX_early(self, params: qml.numpy.ndarray, idx: int) -> int:
        for w in range(self.n_qubits):
            qml.PauliX(wires=w)
        for (i, j) in self.edges_chain:
            qml.IsingZZ(phi=params[idx], wires=[i, j])
            idx += 1
        for w in range(self.n_qubits):
            qml.PauliX(wires=w)
        return idx

    def _U_singles(self, params: qml.numpy.ndarray, idx: int) -> int:
        for (p, a) in self.singles_pairs:
            qml.SingleExcitation(phi=params[idx], wires=[p, a])
            idx += 1
        return idx

    def _U_MES_guarded(self, params: qml.numpy.ndarray, idx: int) -> int:
        # For each matching: shared lambda + Kcorr alphas; apply XX+YY with per-edge angle
        for m, pairs in enumerate(self.matchings):
            L = len(pairs)
            if L == 0:
                continue
            lam = params[idx]; idx += 1
            K = self.mes_Kcorr[m]
            alphas: List[float] = []
            for _ in range(K):
                alphas.append(params[idx])
                idx += 1
            # compute edge-wise angles
            if K > 0:
                bases = self.mes_bases[m]
                for e_idx, (i, j) in enumerate(pairs):
                    corr = 0.0
                    for k in range(K):
                        corr += alphas[k] * bases[k][e_idx]
                    phi = lam + corr
                    qml.IsingXX(phi=phi, wires=[i, j])
                    qml.IsingYY(phi=phi, wires=[i, j])
            else:
                for (i, j) in pairs:
                    qml.IsingXX(phi=lam, wires=[i, j])
                    qml.IsingYY(phi=lam, wires=[i, j])
        return idx

    def _U_F(self, params: qml.numpy.ndarray, idx: int) -> int:
        for w in range(self.n_qubits):
            qml.RY(phi=params[idx], wires=w)
            idx += 1
        return idx

    def _U_FP(self, params: qml.numpy.ndarray, idx: int) -> int:
        for w in range(self.n_qubits):
            qml.RZ(phi=params[idx], wires=w)
            idx += 1
        return idx

    def _U_FP_dagger(self, params: qml.numpy.ndarray, idx: int) -> int:
        for w in range(self.n_qubits):
            qml.RZ(phi=-params[idx], wires=w)
            idx += 1
        return idx

    def _U_SA_FLR2(self, params: qml.numpy.ndarray, idx: int, depth_r: int) -> int:
        for _ in range(depth_r):
            for (i, j) in self.edges_chain:
                qml.IsingZZ(phi=params[idx], wires=[i, j])
                idx += 1
        return idx

    def _U_EXJX_core(self, params: qml.numpy.ndarray, idx: int) -> int:
        for _ in range(self.echo_reps):
            for (i, j) in self.edges_chain:
                qml.IsingZZ(phi=params[idx], wires=[i, j])  # gamma
                idx += 1
            for w in range(self.n_qubits):
                qml.PauliX(wires=w)
            for (i, j) in self.edges_chain:
                qml.IsingZZ(phi=params[idx], wires=[i, j])  # theta
                idx += 1
        return idx

    def _U_F_dagger(self, params: qml.numpy.ndarray, idx: int) -> int:
        for w in range(self.n_qubits):
            qml.RY(phi=-params[idx], wires=w)
            idx += 1
        return idx

    def _U_gem(self, params: qml.numpy.ndarray, idx: int) -> int:
        for (i, j, a, b) in self.gem_quads:
            qml.DoubleExcitation(phi=params[idx], wires=[i, j, a, b])
            idx += 1
        return idx

    def _U_pair_loc_pruned(self, params: qml.numpy.ndarray, idx: int) -> int:
        for (p, a) in self.pair_loc_pairs:
            qml.SingleExcitation(phi=params[idx], wires=[p, a])
            idx += 1
        return idx

    # ------------------------------ main circuit ------------------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-Restore-MES+Singles-UFP (v3) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,)
        """
        # Reference state
        self._prepare_reference()

        p = 0
        # U_orb
        p = self._U_orb(params=params, idx=p)
        # U_XJX^S2 (early)
        p = self._U_XJX_early(params=params, idx=p)
        # U_singles (HF->virt)
        p = self._U_singles(params=params, idx=p)
        # U_MES (guarded shared+corrective per matching)
        p = self._U_MES_guarded(params=params, idx=p)
        # U_F(in)
        p = self._U_F(params=params, idx=p)
        # U_FP(in)
        p = self._U_FP(params=params, idx=p)
        # U_FP(out)^dagger
        p = self._U_FP_dagger(params=params, idx=p)
        # U_SA-FLR2^(1)
        p = self._U_SA_FLR2(params=params, idx=p, depth_r=self.r1)
        # U_EXJX(core)
        p = self._U_EXJX_core(params=params, idx=p)
        # U_F(out)^dagger
        p = self._U_F_dagger(params=params, idx=p)
        # U_SA-FLR2^(2)
        p = self._U_SA_FLR2(params=params, idx=p, depth_r=self.r2)
        # U_gem
        p = self._U_gem(params=params, idx=p)
        # U_pair_loc^pruned
        _ = self._U_pair_loc_pruned(params=params, idx=p)
