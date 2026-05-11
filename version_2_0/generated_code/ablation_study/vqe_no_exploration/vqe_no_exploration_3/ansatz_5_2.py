from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class AGGCSeedXJ2V12Ansatz(BaseVQEAnsatz):
    """AG-GC-Seed-XJ2 v1.2 — Statistically-Governed & Low-Cost Dual-Basis Fallbacks

    Spin-adapted, number-preserving core with dual-basis micro-sandwich and low-cost fallbacks.

    Layer structure (per layer l):
      U3_grp(ξ_l) · G2_k^†(Θ_l) · UJ_grp(η'_l) · G2_k(Θ_l) · U_hex_grp(χ_l) · U_PEX_grp(κ_l)
      · UJ_grp(η_l) · U_pairZ(ζ_l) · U_G^SA(Θ_l)

    Seed operations (fixed small angles) applied to |HF> before layers: XY-like single-excitation
    seeds and a small singlet PEX seed. The dual-basis G2_k automatically selects a cost mode:
      - 'full'   : dense spin-tied Givens network on k orbitals
      - 'sketch' : randomized low-rank-esque subset of pairs (deterministic pattern)
      - 'local'  : repeated local q=2 micro-mixes on nearest neighbours within k

    Defaults are chosen to provide high accuracy with moderate cost across sizes.

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian
        L (int, optional): number of macro-layers. Default: 2
        k_frac (float, optional): fraction of spatial orbitals in dual-basis block (k=ceil(k_frac*M)). Default: 0.25
        kappa_J (int, optional): Jastrow edge multiplier (≈ kappa_J*M). Default: 2
        kappa_P (int, optional): PEX edge multiplier (≈ kappa_P*M). Default: 1
        include_hex (bool, optional): include grouped Heisenberg block. Default: True
        include_u3 (bool, optional): include grouped 3-body diagonal block. Default: True
        triples_frac (float, optional): fraction of consecutive triples used if include_u3. Default: 0.03
        ring_connectivity (bool, optional): use ring for edge sets. Default: False
        # Dual-basis fallback policy
        cmax_budget_frac (float, optional): fraction budget heuristic for dual-basis selection. Default: 0.15
        full_k_max (int, optional): prefer full G2 when k <= full_k_max. Default: 8
        sketch_r (int, optional): target rank (number of pairs) for sketch mode. Default: 4
        local_q (int, optional): micro-mix size for local mode (2 or 3 supported, implemented q=2). Default: 2
        local_repeats (int, optional): repeated local mixes count. Default: None (auto= min(6, max(2, k//2)))
        # Seeds
        seed_xy_angle (float, optional): small spin-tied XY seed angle (rad). Default: 2e-2
        seed_pex_angle (float, optional): small PEX seed angle (rad). Default: 1e-2
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        k_frac: float = 0.25,
        kappa_J: int = 2,
        kappa_P: int = 1,
        include_hex: bool = True,
        include_u3: bool = True,
        triples_frac: float = 0.03,
        ring_connectivity: bool = False,
        cmax_budget_frac: float = 0.15,
        full_k_max: int = 8,
        sketch_r: int = 4,
        local_q: int = 2,
        local_repeats: Optional[int] = None,
        seed_xy_angle: float = 2e-2,
        seed_pex_angle: float = 1e-2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Qubit/orbital bookkeeping
        n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb is None or n_spin_orb == 0:
            n_spin_orb = n_qubits
        self.n_qubits = int(n_qubits)
        self.M: int = max(1, int(n_spin_orb) // 2)  # spatial orbitals

        # Electron count for HF preparation
        ne = self.hamiltonian.get_active_electrons()
        if ne is None or ne == 0:
            ne = self.hamiltonian.get_electrons()
        self.nelec: int = int(ne)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.k_frac: float = float(k_frac)
        self.kappa_J: int = max(1, int(kappa_J))
        self.kappa_P: int = max(0, int(kappa_P))
        self.include_hex: bool = bool(include_hex)
        self.include_u3: bool = bool(include_u3)
        self.triples_frac: float = max(0.0, float(triples_frac))
        self.ring_connectivity: bool = bool(ring_connectivity)

        # Fallback policy controls
        self.cmax_budget_frac: float = float(cmax_budget_frac)
        self.full_k_max: int = max(2, int(full_k_max))
        self.sketch_r: int = max(1, int(sketch_r))
        self.local_q: int = 2 if int(local_q) != 3 else 3  # currently q=2 implemented
        # Determine k and auto local repeats
        self.k: int = max(2, min(self.M, math.ceil(self.k_frac * self.M)))
        self.local_repeats: int = (
            min(6, max(2, self.k // 2)) if local_repeats is None else max(1, int(local_repeats))
        )

        # Seeds
        self.seed_xy_angle: float = float(seed_xy_angle)
        self.seed_pex_angle: float = float(seed_pex_angle)

        # Build spatial connectivity
        self.edges_nn: List[Tuple[int, int]] = self._make_nn_edges(self.M, self.ring_connectivity)
        self.edges_skip1: List[Tuple[int, int]] = self._make_skip_edges(self.M, step=2, ring=self.ring_connectivity)

        # Jastrow edges: prioritize NN, then skip-1 up to kappa_J*M
        ej_target = min(self.kappa_J * self.M, len(self.edges_nn) + len(self.edges_skip1))
        ej: List[Tuple[int, int]] = []
        ej.extend(self.edges_nn)
        if len(ej) < ej_target:
            for e in self.edges_skip1:
                if len(ej) >= ej_target:
                    break
                ej.append(e)
        self.edges_J: List[Tuple[int, int]] = ej

        # PEX edges: subset of NN
        ep_target = min(self.kappa_P * self.M, len(self.edges_nn))
        self.edges_PEX: List[Tuple[int, int]] = self.edges_nn[:ep_target]

        # Heisenberg edges: NN
        self.edges_hex: List[Tuple[int, int]] = list(self.edges_nn)

        # Dual-basis G2 block pair selection and fallback mode
        self.dual_basis_mode: str
        self.g2_pairs: List[Tuple[int, int]]
        self._select_dual_basis_mode()

        # Triples for U3
        all_triples = [(p, p + 1, p + 2) for p in range(max(0, self.M - 2))]
        t_cap = max(0, min(len(all_triples), math.ceil(self.triples_frac * self.M)))
        self.triples: List[Tuple[int, int, int]] = all_triples[:t_cap]

        # Parameter counting per layer
        per_layer = 0
        per_layer += len(self.g2_pairs)  # U_G^SA
        per_layer += self.M  # U_pairZ
        per_layer += len(self.edges_J)  # UJ pre
        per_layer += len(self.edges_PEX)  # UPEX
        if self.include_hex:
            per_layer += len(self.edges_hex)  # UHEX
        per_layer += len(self.edges_J)  # UJ post
        if self.include_u3:
            per_layer += len(self.triples)  # U3
        self.n_params = self.L * per_layer

    # ---------- helpers ----------
    @staticmethod
    def _make_nn_edges(M: int, ring: bool) -> List[Tuple[int, int]]:
        edges = [(p, p + 1) for p in range(max(0, M - 1))]
        if ring and M > 2:
            edges.append((M - 1, 0))
        return edges

    @staticmethod
    def _make_skip_edges(M: int, step: int = 2, ring: bool = False) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for p in range(M):
            q = (p + step) % M if ring else p + step
            if ring or q < M:
                if p < q:
                    out.append((p, q))
        return out

    @staticmethod
    def _wa(p: int) -> int:
        return 2 * p

    @staticmethod
    def _wb(p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _alpha_chain(p: int, q: int) -> List[int]:
        i, j = (p, q) if p <= q else (q, p)
        return list(range(2 * i, 2 * j + 1))

    @staticmethod
    def _beta_chain(p: int, q: int) -> List[int]:
        i, j = (p, q) if p <= q else (q, p)
        return list(range(2 * i + 1, 2 * j + 2))

    def _select_dual_basis_mode(self) -> None:
        # Simple deterministic policy combining problem size and heuristic budget
        k = self.k
        M = self.M
        # rough cost estimates in excitation count units
        cost_full = k * (k - 1)  # two spins accounted by doubling application
        cost_sketch = 2 * self.sketch_r
        cost_local = 2 * self.local_repeats  # q=2 pairs per repeat

        # Baseline budget in same units: scale with M
        budget = max(4, int(self.cmax_budget_frac * max(1, 2 * M)))

        if k <= self.full_k_max and cost_full <= max(budget, 3 * self.sketch_r):
            self.dual_basis_mode = "full"
            # all pairs among first k orbitals
            pairs: List[Tuple[int, int]] = []
            for p in range(k):
                for q in range(p + 1, k):
                    pairs.append((p, q))
            self.g2_pairs = pairs
            return

        # try sketch
        step = max(1, (k - 1) // self.sketch_r)
        pairs_s: List[Tuple[int, int]] = []
        i = 0
        while len(pairs_s) < self.sketch_r and i + step < k:
            pairs_s.append((i, i + step))
            i += max(1, step // 2)
        if cost_sketch <= budget or cost_full > 2 * budget:
            self.dual_basis_mode = "sketch"
            self.g2_pairs = pairs_s
            return

        # fallback local
        self.dual_basis_mode = "local"
        base_pairs = [(p, p + 1) for p in range(max(0, k - 1))]
        # repeat deterministically, cycling
        pairs_l: List[Tuple[int, int]] = []
        for r in range(self.local_repeats):
            if not base_pairs:
                break
            pairs_l.append(base_pairs[r % len(base_pairs)])
        self.g2_pairs = pairs_l

    # ---------- building blocks ----------
    def _prepare_hf(self) -> None:
        # Occupy lowest-energy spin orbitals by filling first nelec qubits
        for w in range(min(self.nelec, self.n_qubits)):
            qml.X(wires=w)

    def _apply_seeds(self) -> None:
        # XY-like small single-excitation seeds on up to two NN edges
        for (p, q) in self.edges_nn[: min(2, len(self.edges_nn))]:
            qml.FermionicSingleExcitation(weight=self.seed_xy_angle, wires=self._alpha_chain(p, q))
            qml.FermionicSingleExcitation(weight=self.seed_xy_angle, wires=self._beta_chain(p, q))
        # Small singlet PEX seed on first NN edge
        if len(self.edges_nn) > 0 and self.seed_pex_angle != 0.0:
            p, q = self.edges_nn[0]
            qml.FermionicDoubleExcitation(
                weight=self.seed_pex_angle,
                wires1=[self._wa(p), self._wb(p)],
                wires2=[self._wa(q), self._wb(q)],
            )

    def _UG_spin_adapted(self, thetas: List[float]) -> None:
        for (theta, (p, q)) in zip(thetas, self.g2_pairs):
            qml.FermionicSingleExcitation(weight=theta, wires=self._alpha_chain(p, q))
            qml.FermionicSingleExcitation(weight=theta, wires=self._beta_chain(p, q))

    def _UpairZ(self, zetas: List[float]) -> None:
        for p, z in enumerate(zetas):
            qml.IsingZZ(phi=z, wires=[self._wa(p), self._wb(p)])

    def _UJ_grouped(self, etas: List[float]) -> None:
        # (N_p-1)(N_q-1) = 1/4 sum_{σσ'} Z_{pσ} Z_{qσ'}
        for (eta, (p, q)) in zip(etas, self.edges_J):
            phi = 0.5 * eta
            qml.IsingZZ(phi=phi, wires=[self._wa(p), self._wa(q)])
            qml.IsingZZ(phi=phi, wires=[self._wa(p), self._wb(q)])
            qml.IsingZZ(phi=phi, wires=[self._wb(p), self._wa(q)])
            qml.IsingZZ(phi=phi, wires=[self._wb(p), self._wb(q)])

    def _UPEX_grouped(self, kappas: List[float]) -> None:
        for (kappa, (p, q)) in zip(kappas, self.edges_PEX):
            qml.FermionicDoubleExcitation(
                weight=kappa,
                wires1=[self._wa(p), self._wb(p)],
                wires2=[self._wa(q), self._wb(q)],
            )

    def _UHEX_grouped(self, chis: List[float]) -> None:
        # Same-spin Heisenberg-like couplings (XX + YY + ZZ) per channel
        for (chi, (p, q)) in zip(chis, self.edges_hex):
            # alpha channel
            qml.IsingXX(phi=chi, wires=[self._wa(p), self._wa(q)])
            qml.IsingYY(phi=chi, wires=[self._wa(p), self._wa(q)])
            qml.IsingZZ(phi=chi, wires=[self._wa(p), self._wa(q)])
            # beta channel
            qml.IsingXX(phi=chi, wires=[self._wb(p), self._wb(q)])
            qml.IsingYY(phi=chi, wires=[self._wb(p), self._wb(q)])
            qml.IsingZZ(phi=chi, wires=[self._wb(p), self._wb(q)])

    def _U3_grouped(self, xis: List[float]) -> None:
        # (N_p-1)(N_q-1)(N_r-1) = -(1/8) sum Z_pσ Z_qσ' Z_rσ''
        for (xi, (p, q, r)) in zip(xis, self.triples):
            theta = -0.25 * xi  # PauliRot: exp(-i theta/2 ZZZ)
            for sp in (0, 1):
                for sq in (0, 1):
                    for sr in (0, 1):
                        qml.PauliRot(theta=theta, pauli_word="ZZZ", wires=[2 * p + sp, 2 * q + sq, 2 * r + sr])

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the AG-GC-Seed-XJ2 v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector, shape (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself. Access by indexing only.
        """
        # HF reference and seeds (fixed, not trainable)
        self._prepare_hf()
        self._apply_seeds()

        idx = 0
        for _ in range(self.L):
            # U_G^SA
            g2_sz = len(self.g2_pairs)
            thetas = [params[idx + i] for i in range(g2_sz)]
            idx += g2_sz
            self._UG_spin_adapted(thetas)

            # U_pairZ
            z_sz = self.M
            zetas = [params[idx + i] for i in range(z_sz)]
            idx += z_sz
            self._UpairZ(zetas)

            # UJ (pre)
            j1_sz = len(self.edges_J)
            etas1 = [params[idx + i] for i in range(j1_sz)]
            idx += j1_sz
            self._UJ_grouped(etas1)

            # UPEX
            pex_sz = len(self.edges_PEX)
            kappas = [params[idx + i] for i in range(pex_sz)]
            idx += pex_sz
            self._UPEX_grouped(kappas)

            # UHEX (optional)
            if self.include_hex:
                hx_sz = len(self.edges_hex)
                chis = [params[idx + i] for i in range(hx_sz)]
                idx += hx_sz
                self._UHEX_grouped(chis)

            # G2_k dagger
            qml.adjoint(self._UG_spin_adapted)(thetas)

            # UJ (post)
            j2_sz = len(self.edges_J)
            etas2 = [params[idx + i] for i in range(j2_sz)]
            idx += j2_sz
            self._UJ_grouped(etas2)

            # U3 (optional)
            if self.include_u3:
                u3_sz = len(self.triples)
                xis = [params[idx + i] for i in range(u3_sz)]
                idx += u3_sz
                self._U3_grouped(xis)

        _ = idx  # consumed parameter index (framework may validate externally)
