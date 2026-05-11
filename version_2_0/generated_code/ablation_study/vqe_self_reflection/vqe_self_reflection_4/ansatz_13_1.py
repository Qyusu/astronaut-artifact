from typing import Dict, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class MSTBackbonedDualMatchingCoreV2(BaseVQEAnsatz):
    """MST‑Backboned Dual‑Matching Core with Shared‑λ Double Rank‑3 ZZ, r=2 Geminals+Mixer,
    Cross‑Density Jastrow, Dyadic Pass, and 2‑Bin Pair‑Density (Refined v2).

    Default hyperparameters are chosen to be depth-efficient yet accurate for typical small/medium
    active spaces and independent of the number of qubits.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,  # number of dual-sandwich macro-layers (>=2 for nontrivial dual matching)
        k_max: int = 3,  # geminal channel-2 clip size
        use_even_odd_matchings: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.L = max(2, int(L))
        self.k_max = max(1, int(k_max))
        self.use_even_odd_matchings = bool(use_even_odd_matchings)

        # wires
        self.wires: List[int] = list(range(self.n_qubits))

        # Protected MST backbone as a simple chain (Fiedler-like ordering surrogate)
        self.mst_edges: List[Tuple[int, int]] = self._chain_edges(self.n_qubits)

        # Even/odd matchings on the ring (dual matching core)
        self.matching0_edges: List[Tuple[int, int]] = self._matching_edges(self.n_qubits, offset=0)
        self.matching1_edges: List[Tuple[int, int]] = self._matching_edges(self.n_qubits, offset=1)

        # Ring edges (closed chain)
        self.ring_edges: List[Tuple[int, int]] = self._ring_edges(self.n_qubits)

        # Dyadic pass distances (limited for practicality)
        self.dyadic_distances: List[int] = [d for d in [2, 4] if d < max(1, self.n_qubits)]

        # Geminal channels
        self.geminal_ch1: List[Tuple[int, int]] = list(self.matching0_edges)
        self.geminal_ch2: List[Tuple[int, int]] = self._second_neighbor_pairs(self.n_qubits, cap=self.k_max)

        # 2-bin partition for pair-density and cross-density blocks
        self.bin0: List[int] = [i for i in range(self.n_qubits) if i < self.n_qubits // 2]
        self.bin1: List[int] = [i for i in range(self.n_qubits) if i not in self.bin0]

        # Rank-3 vectors v^(0..2) and cross-density weights w (normalized)
        self.v_vectors: List[qml.numpy.ndarray] = self._rank3_vectors(self.n_qubits)
        self.w_cross: qml.numpy.ndarray = self._normalize_vector(
            qml.numpy.cos(qml.numpy.linspace(0.0, qml.numpy.pi, num=max(1, self.n_qubits)))
        )

        # Parameter layout (store slices/indices to reuse shared-λ block twice)
        self._param_slices: Dict[str, Tuple[int, int]] = {}
        p = 0
        # U_G^min (χ1, χ2)
        self._param_slices["ugmin"] = (p, p + 2)
        p += 2
        # U_backbone: per-edge exchanges (Θ0)
        self._param_slices["backbone_theta"] = (p, p + len(self.mst_edges))
        p += len(self.mst_edges)
        # shared ZZ on backbone (Λ0)
        self._param_slices["backbone_lambda"] = (p, p + 1)
        p += 1
        # U_L1: per-edge exchanges on matching0 + one shared ZZ λ
        self._param_slices["l1_theta"] = (p, p + len(self.matching0_edges))
        p += len(self.matching0_edges)
        self._param_slices["l1_lambda"] = (p, p + 1)
        p += 1
        # rank-3 shared λ0..λ2
        self._param_slices["rank3"] = (p, p + 3)
        p += 3
        # 4 brickwork scalars ϑ1..ϑ4
        self._param_slices["brickwork"] = (p, p + 4)
        p += 4
        # dyadic pass scalar
        self._param_slices["dyadic"] = (p, p + 1)
        p += 1
        # pair-density (η1, η2, ε_b)
        self._param_slices["pair_density"] = (p, p + 3)
        p += 3
        # cross-density (μ)
        self._param_slices["cross_density"] = (p, p + 1)
        p += 1
        # geminals (κ1, κ2)
        self._param_slices["geminals"] = (p, p + 2)
        p += 2
        # geminal mixer (ρ)
        self._param_slices["geminal_mixer"] = (p, p + 1)
        p += 1
        # ring (ζA, ζB)
        self._param_slices["ring"] = (p, p + 2)
        p += 2
        # dual-sandwich from ℓ=2..L (two scalars per layer: even/odd)
        dual_sandwich_count = max(0, 2 * (self.L - 1))
        self._param_slices["dualsand"] = (p, p + dual_sandwich_count)
        p += dual_sandwich_count
        # bridges (φ, μ_bridge)
        self._param_slices["bridges"] = (p, p + 2)
        p += 2

        self.n_params = p

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the MST-backboned dual-matching core ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,)
        """
        n = self.n_qubits
        if n == 0:
            return

        # Prepare HF reference |HF>
        n_elec = self._active_electrons_or_total()
        hf = qml.numpy.zeros((n,), dtype=int)
        hf[: min(n, n_elec)] = 1
        qml.BasisState(state=hf, wires=self.wires)

        # U_G^min: gradient-safe entrance (shared on all qubits)
        s, e = self._param_slices["ugmin"]
        chi1, chi2 = params[s], params[s + 1]
        for w in self.wires:
            qml.RY(phi=chi1, wires=w)
            qml.RZ(phi=chi2, wires=w)

        # U_backbone: MST exchanges + shared ZZ
        s, e = self._param_slices["backbone_theta"]
        for idx, (i, j) in enumerate(self.mst_edges):
            theta = params[s + idx]
            self._exchange_block(i, j, theta)
        lb_s, lb_e = self._param_slices["backbone_lambda"]
        lam_bk = params[lb_s]
        for (i, j) in self.mst_edges:
            self._zz(i, j, 2.0 * lam_bk)

        # U_L1: first matching exchanges + shared ZZ
        s, e = self._param_slices["l1_theta"]
        for idx, (i, j) in enumerate(self.matching0_edges):
            th = params[s + idx]
            self._exchange_block(i, j, th)
        ls, le = self._param_slices["l1_lambda"]
        lam_l1 = params[ls]
        for (i, j) in self.matching0_edges:
            self._zz(i, j, 2.0 * lam_l1)

        # Rank-3 ZZ (shared λ0..λ2), placement #1
        r3s, r3e = self._param_slices["rank3"]
        self._rank3_zz(params[r3s : r3e])

        # U_BW: 4 brickwork layers (global scalars)
        bs, be = self._param_slices["brickwork"]
        br_angles = [params[bs + k] for k in range(4)]
        bw_patterns = [self.matching0_edges, self.matching1_edges, self.matching0_edges, self.matching1_edges]
        for k in range(4):
            ang = br_angles[k]
            for (i, j) in bw_patterns[k]:
                self._exchange_block(i, j, ang)

        # U_dyad: dyadic pass with long-range ZZ
        ds, de = self._param_slices["dyadic"]
        dyad = params[ds]
        scale = 1.0 / max(1, n)
        for dist in self.dyadic_distances:
            for i in range(n):
                j = (i + dist) % n
                if i < j:
                    self._zz(i, j, 2.0 * dyad * scale)

        # Rank-3 ZZ (shared λ0..λ2), placement #2 (reuse same indices)
        self._rank3_zz(params[r3s : r3e])

        # U_PD: 2-bin pair-density stir (η1 within-bin, η2 across, ε_b bias)
        pds, pde = self._param_slices["pair_density"]
        eta1, eta2, eps_b = params[pds], params[pds + 1], params[pds + 2]
        norm_within = 1.0 / max(1, len(self.bin0) * max(1, len(self.bin0) - 1) + len(self.bin1) * max(1, len(self.bin1) - 1))
        norm_across = 1.0 / max(1, len(self.bin0) * max(1, len(self.wires)))
        # within-bin ZZ
        for B in [self.bin0, self.bin1]:
            for a_idx in range(len(B)):
                for b_idx in range(a_idx + 1, len(B)):
                    i, j = B[a_idx], B[b_idx]
                    self._zz(i, j, 2.0 * eta1 * norm_within)
        # across-bin ZZ (bin0 to all wires)
        for i in self.bin0:
            for j in self.wires:
                if i < j:
                    self._zz(i, j, 2.0 * eta2 * norm_across)
        # small local bin bias
        for i in self.bin0:
            qml.RZ(phi=eps_b, wires=i)
        for j in self.bin1:
            qml.RZ(phi=-eps_b, wires=j)

        # U_cross: cross-density Jastrow with normalized w_cross and bin0 aggregator
        cds, cde = self._param_slices["cross_density"]
        mu = params[cds]
        if len(self.bin0) > 0:
            coeff = mu / float(len(self.bin0))
            for i in self.bin0:
                for j in range(n):
                    if i < j:
                        self._zz(i, j, 2.0 * coeff * self.w_cross[j])

        # U_gem^{(2)}: geminal channels on clipped supports
        gs, ge = self._param_slices["geminals"]
        k1, k2 = params[gs], params[gs + 1]
        for (i, j) in self.geminal_ch1:
            self._exchange_block(i, j, k1)
        for (i, j) in self.geminal_ch2:
            self._exchange_block(i, j, k2)

        # U_gem-mix: light mixer
        ms, me = self._param_slices["geminal_mixer"]
        rho = params[ms]
        for w in self.wires:
            qml.RX(phi=rho, wires=w)

        # U_ring: two ring scalars ζA (XX/YY) and ζB (ZZ)
        rs, re = self._param_slices["ring"]
        zA, zB = params[rs], params[rs + 1]
        for (i, j) in self.ring_edges:
            self._exchange_block(i, j, zA)
            self._zz(i, j, 2.0 * zB / max(1, n))

        # [∏_{ℓ=2}^L U_dualSand^{(ℓ)}]: alternating even/odd matchings per layer
        ds_s, ds_e = self._param_slices["dualsand"]
        idx = 0
        for _layer in range(2, self.L + 1):
            if ds_s + idx + 1 >= ds_e:
                break
            ang_even = params[ds_s + idx]
            ang_odd = params[ds_s + idx + 1]
            idx += 2
            for (i, j) in self.matching0_edges:
                self._exchange_block(i, j, ang_even)
            for (i, j) in self.matching1_edges:
                self._exchange_block(i, j, ang_odd)

        # U_bridges: final long bridges
        bs, be = self._param_slices["bridges"]
        phi, mu_bridge = params[bs], params[bs + 1]
        if n >= 2:
            # end-to-end XX/YY bridge
            self._exchange_block(0, n - 1, phi)
        # ZZ bridges across halves
        half = n // 2
        if half > 0:
            bridge_pairs = [(i, (i + half) % n) for i in range(half)]
            norm_b = 1.0 / max(1, len(bridge_pairs))
            for (i, j) in bridge_pairs:
                if i < j:
                    self._zz(i, j, 2.0 * mu_bridge * norm_b)

    # ---------------------- helpers ----------------------
    def _active_electrons_or_total(self) -> int:
        # Prefer active electrons if provided, else total electrons
        try:
            ae = int(self.hamiltonian.get_active_electrons())
            aso = int(self.hamiltonian.get_active_spin_orbitals())
            if ae > 0 and aso == self.n_qubits:
                return ae
        except Exception:
            pass
        try:
            return int(self.hamiltonian.get_electrons())
        except Exception:
            return min(self.n_qubits, 0)

    @staticmethod
    def _chain_edges(n: int) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(max(0, n - 1))]

    @staticmethod
    def _matching_edges(n: int, offset: int = 0) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        edges: List[Tuple[int, int]] = []
        start = offset % 2
        for i in range(start, n - 1, 2):
            edges.append((i, i + 1))
        return edges

    @staticmethod
    def _ring_edges(n: int) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        return [(i, (i + 1) % n) for i in range(n)]

    @staticmethod
    def _second_neighbor_pairs(n: int, cap: int) -> List[Tuple[int, int]]:
        if n < 3:
            return []
        pairs: List[Tuple[int, int]] = []
        for i in range(n - 2):
            pairs.append((i, i + 2))
            if len(pairs) >= cap:
                break
        return pairs

    @staticmethod
    def _normalize_vector(v: qml.numpy.ndarray) -> qml.numpy.ndarray:
        v = qml.numpy.array(v, dtype=float)
        nrm = float(qml.numpy.linalg.norm(v))
        if nrm == 0.0:
            return qml.numpy.ones_like(v)
        return v / nrm

    def _rank3_vectors(self, n: int) -> List[qml.numpy.ndarray]:
        if n <= 1:
            v0 = qml.numpy.array([1.0])
            return [self._normalize_vector(v0), self._normalize_vector(v0), self._normalize_vector(v0)]
        idx = qml.numpy.arange(n, dtype=float)
        v0 = qml.numpy.cos(2.0 * qml.numpy.pi * idx / float(n))
        v1 = qml.numpy.sin(2.0 * qml.numpy.pi * idx / float(n))
        v2 = idx - qml.numpy.mean(idx)
        return [self._normalize_vector(v0), self._normalize_vector(v1), self._normalize_vector(v2)]

    def _exchange_block(self, i: int, j: int, angle: float) -> None:
        # e^{-i angle/2 (XX+YY)} via IsingXX + IsingYY (commuting)
        if i == j:
            return
        qml.IsingXX(phi=angle, wires=[i, j])
        qml.IsingYY(phi=angle, wires=[i, j])

    def _zz(self, i: int, j: int, angle: float) -> None:
        if i == j:
            return
        qml.IsingZZ(phi=angle, wires=[i, j])

    def _rank3_zz(self, lambdas: qml.numpy.ndarray) -> None:
        # Implements exp[-i sum_t λ_t (sum_p v_t[p] Z_p)^2] up to a global phase by pairwise ZZs
        if len(lambdas) < 3:
            return
        n = self.n_qubits
        if n < 2:
            return
        v_list = self.v_vectors
        for t in range(3):
            lam = lambdas[t]
            v = v_list[t]
            for p in range(n):
                vp = v[p]
                for q in range(p + 1, n):
                    vq = v[q]
                    self._zz(p, q, 2.0 * lam * vp * vq)
