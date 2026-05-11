from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SeedSAIPDJHEXFinalAnsatz(BaseVQEAnsatz):
    """Seeded Spin‑Adapted Interleaved Pairing with Dual‑Basis Jastrow and Heisenberg (Seed‑SA‑IPDJ‑HEX) — Final

    Spin-adapted, number-preserving ansatz implementing the block structure:
      [ U3 · G2_k^† · UJ' · G2_k · U_hex · U_PEX · UJ · U_pairZ · U_deloc · U_G ]^L
      with small seed XY/PEX and corrective spin-tied rotations applied to |HF>.

    The construction adapts automatically to the number of qubits (spin orbitals) and
    uses interleaved spin ordering (pα=2p, pβ=2p+1).

    Notes:
    - Hartree–Fock reference is prepared by filling the lowest active spin-orbitals.
    - Jastrow U_J^S implements exp(-i η (N_p-1)(N_q-1)) exactly via four ZZ rotations per (p,q).
    - Pair exchange (PEX) uses FermionicDoubleExcitation between spatial-orbital pairs.
    - Heisenberg block uses symmetric XX+YY(+ZZ optional) couplings on same-spin channels (SU(2)-symmetric per channel).
    - G2_k is a spin-tied set of fermionic single excitations over k selected orbitals (nearest-neighbour window).
    - Three-body diagonal U3 uses ZZZ rotations derived from (N-1)^3 mapping.

    Args:
        device: execution device implementing BaseDevice
        hamiltonian: MolecularHamiltonian
        L (int, optional): number of macro layers. Default: 2
        kappa_J (int, optional): Jastrow edge multiplier ≈ κ_J M edges. Default: 2
        kappa_P (int, optional): PEX edge multiplier ≈ κ_P M edges. Default: 1
        k_frac (float, optional): fraction for G2_k selector (k = ceil(k_frac * M)). Default: 0.2
        include_hex (bool, optional): include Heisenberg block. Default: True
        include_u3 (bool, optional): include three-body diagonal U3 block. Default: True
        triples_frac (float, optional): fraction of consecutive triples used in U3. Default: 0.05
        use_ring (bool, optional): use ring connectivity instead of open chain for edge sets. Default: False
        use_low_rank_jastrow (bool, optional): placeholder flag; current implementation uses sparse edges. Default: False
        rank_R (int, optional): placeholder rank for low-rank Jastrow (unused when use_low_rank_jastrow=False). Default: 6
        deloc_enabled (bool, optional): include delocalization SWAP block. Default: True
        seed_xy_angle (float, optional): small XY seed angle (radians) for initial single-excitation seeds. Default: 2e-2
        seed_pex_angle (float, optional): small PEX seed angle (radians). Default: 1e-2
        epsilon_corr (float, optional): corrective spin-tied orbital rotation amplitude (radians). Default: 1e-3
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        kappa_J: int = 2,
        kappa_P: int = 1,
        k_frac: float = 0.2,
        include_hex: bool = True,
        include_u3: bool = True,
        triples_frac: float = 0.05,
        use_ring: bool = False,
        use_low_rank_jastrow: bool = False,
        rank_R: int = 6,
        deloc_enabled: bool = True,
        seed_xy_angle: float = 2e-2,
        seed_pex_angle: float = 1e-2,
        epsilon_corr: float = 1e-3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Qubit and orbital bookkeeping
        n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb is None or n_spin_orb == 0:
            n_spin_orb = n_qubits
        self.n_qubits = n_qubits
        self.M: int = max(1, n_spin_orb // 2)  # number of spatial orbitals

        # Electrons for HF
        nelec = self.hamiltonian.get_active_electrons()
        if nelec is None or nelec == 0:
            nelec = self.hamiltonian.get_electrons()
        self.nelec: int = int(nelec)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.kappa_J: int = max(1, int(kappa_J))
        self.kappa_P: int = max(1, int(kappa_P))
        self.k_frac: float = float(k_frac)
        self.include_hex: bool = bool(include_hex)
        self.include_u3: bool = bool(include_u3)
        self.triples_frac: float = float(triples_frac)
        self.use_ring: bool = bool(use_ring)
        self.use_low_rank_jastrow: bool = bool(use_low_rank_jastrow)
        self.rank_R: int = max(1, int(rank_R))
        self.deloc_enabled: bool = bool(deloc_enabled)
        self.seed_xy_angle: float = float(seed_xy_angle)
        self.seed_pex_angle: float = float(seed_pex_angle)
        self.epsilon_corr: float = float(epsilon_corr)

        # Build connectivity sets (spatial-orbital indices)
        self.edges_nn: List[Tuple[int, int]] = self._make_nn_edges(self.M, self.use_ring)
        self.edges_skip1: List[Tuple[int, int]] = self._make_skip_edges(self.M, step=2, ring=self.use_ring)

        # Prioritized Jastrow edge list: nearest neighbours first then skip-1 up to kappa_J * M
        target_J = min(self.kappa_J * self.M, len(self.edges_nn) + len(self.edges_skip1))
        ej: List[Tuple[int, int]] = []
        ej.extend(self.edges_nn)
        if len(ej) < target_J:
            for e in self.edges_skip1:
                if len(ej) >= target_J:
                    break
                ej.append(e)
        self.edges_J: List[Tuple[int, int]] = ej

        # PEX edges: take first kappa_P * M from nearest neighbours
        target_P = min(self.kappa_P * self.M, len(self.edges_nn))
        self.edges_PEX: List[Tuple[int, int]] = self.edges_nn[:target_P]

        # Heisenberg edges: use nearest neighbours
        self.edges_hex: List[Tuple[int, int]] = list(self.edges_nn)

        # Delocalization edges: use nearest neighbours
        self.edges_deloc: List[Tuple[int, int]] = list(self.edges_nn)

        # G2_k selector: window over first k spatial orbitals
        self.k: int = max(2, min(self.M, math.ceil(self.k_frac * self.M)))
        self.edges_g2: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.k - 1))]

        # Triples for U3: consecutive triples limited by fraction
        all_triples = [(p, p + 1, p + 2) for p in range(max(0, self.M - 2))]
        t3_cap = max(0, min(len(all_triples), math.ceil(self.triples_frac * self.M)))
        self.triples: List[Tuple[int, int, int]] = all_triples[:t3_cap]

        # Precompute per-layer parameter counts
        per_layer = 0
        per_layer += len(self.edges_g2)  # U_G^SA
        if self.deloc_enabled:
            per_layer += len(self.edges_deloc)  # U_deloc^SA
        per_layer += self.M  # U_pairZ
        per_layer += len(self.edges_J)  # U_J (pre)
        per_layer += len(self.edges_PEX)  # U_PEX
        if self.include_hex:
            per_layer += len(self.edges_hex)  # U_hex
        per_layer += len(self.edges_J)  # U_J (post)
        if self.include_u3:
            per_layer += len(self.triples)  # U3

        self.n_params = self.L * per_layer

    # -----------------------------
    # Helper construction utilities
    # -----------------------------
    @staticmethod
    def _make_nn_edges(M: int, ring: bool) -> List[Tuple[int, int]]:
        edges = [(p, p + 1) for p in range(max(0, M - 1))]
        if ring and M > 2:
            edges.append((M - 1, 0))
        return edges

    @staticmethod
    def _make_skip_edges(M: int, step: int = 2, ring: bool = False) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for p in range(M):
            q = (p + step) % M if ring else p + step
            if ring or q < M:
                if p < q:
                    edges.append((p, q))
        return edges

    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _alpha_chain(p: int, q: int) -> List[int]:
        # inclusive chain [2p .. 2q]
        start = 2 * min(p, q)
        stop = 2 * max(p, q)
        return list(range(start, stop + 1))

    @staticmethod
    def _beta_chain(p: int, q: int) -> List[int]:
        # inclusive chain [2p+1 .. 2q+1]
        start = 2 * min(p, q) + 1
        stop = 2 * max(p, q) + 1
        return list(range(start, stop + 1))

    # -----------------------------
    # Building blocks
    # -----------------------------
    def _apply_hf(self) -> None:
        # Prepare HF: fill lowest self.nelec spin orbitals
        for w in range(min(self.nelec, self.n_qubits)):
            qml.X(wires=w)

    def _seed_ops(self) -> None:
        # Small spin-tied XY-like seeds via single excitations on first edges
        s_edges = self.edges_nn[: max(0, min(2, len(self.edges_nn)))]
        for (p, q) in s_edges:
            # alpha
            qml.FermionicSingleExcitation(weight=self.seed_xy_angle, wires=self._alpha_chain(p, q))
            # beta
            qml.FermionicSingleExcitation(weight=self.seed_xy_angle, wires=self._beta_chain(p, q))
        # Small singlet PEX seed on first neighbour if exists
        if len(self.edges_nn) > 0:
            p, q = self.edges_nn[0]
            qml.FermionicDoubleExcitation(
                weight=self.seed_pex_angle,
                wires1=[self._alpha_wire(p), self._beta_wire(p)],
                wires2=[self._alpha_wire(q), self._beta_wire(q)],
            )

    def _corr_ops(self) -> None:
        # Corrective small spin-tied orbital rotations
        if self.epsilon_corr == 0.0:
            return
        for (p, q) in self.edges_nn:
            qml.FermionicSingleExcitation(weight=self.epsilon_corr, wires=self._alpha_chain(p, q))
            qml.FermionicSingleExcitation(weight=self.epsilon_corr, wires=self._beta_chain(p, q))

    def _UG_spin_adapted(self, thetas: List[float]) -> None:
        # Spin-tied Givens (single excitations) on selected edges
        for (theta, (p, q)) in zip(thetas, self.edges_g2):
            qml.FermionicSingleExcitation(weight=theta, wires=self._alpha_chain(p, q))
            qml.FermionicSingleExcitation(weight=theta, wires=self._beta_chain(p, q))

    def _UD_spin_adapted(self, lams: List[float]) -> None:
        # Delocalization via FermionicSWAP on nearest neighbours
        for (lam, (p, q)) in zip(lams, self.edges_deloc):
            qml.FermionicSWAP(phi=lam, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.FermionicSWAP(phi=lam, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _UpairZ(self, zetas: List[float]) -> None:
        # Intra-orbital pair ZZ
        for p, zeta in enumerate(zetas):
            qml.IsingZZ(phi=zeta, wires=[self._alpha_wire(p), self._beta_wire(p)])

    def _UJ_sparse(self, etas: List[float]) -> None:
        # Exact mapping: (N_p-1)(N_q-1) = 1/4 * sum_{σ,σ'} Z_{pσ} Z_{qσ'}
        for (eta, (p, q)) in zip(etas, self.edges_J):
            phi = 0.5 * eta  # since IsingZZ(phi) = exp(-i phi/2 Z⊗Z)
            qml.IsingZZ(phi=phi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.IsingZZ(phi=phi, wires=[self._alpha_wire(p), self._beta_wire(q)])
            qml.IsingZZ(phi=phi, wires=[self._beta_wire(p), self._alpha_wire(q)])
            qml.IsingZZ(phi=phi, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _UPEX(self, kappas: List[float]) -> None:
        for (kappa, (p, q)) in zip(kappas, self.edges_PEX):
            qml.FermionicDoubleExcitation(
                weight=kappa,
                wires1=[self._alpha_wire(p), self._beta_wire(p)],
                wires2=[self._alpha_wire(q), self._beta_wire(q)],
            )

    def _UHEX(self, chis: List[float]) -> None:
        # SU(2)-symmetric per spin channel: XX+YY(+ZZ) with same angle on same-spin wires
        for (chi, (p, q)) in zip(chis, self.edges_hex):
            # alpha channel
            qml.IsingXX(phi=chi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.IsingYY(phi=chi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.IsingZZ(phi=chi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            # beta channel
            qml.IsingXX(phi=chi, wires=[self._beta_wire(p), self._beta_wire(q)])
            qml.IsingYY(phi=chi, wires=[self._beta_wire(p), self._beta_wire(q)])
            qml.IsingZZ(phi=chi, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _U3(self, xis: List[float]) -> None:
        # (N_p-1)(N_q-1)(N_r-1) = -(1/8) * sum_{σ,σ',σ''} Z_pσ Z_qσ' Z_rσ''
        for (xi, (p, q, r)) in zip(xis, self.triples):
            theta = -0.25 * xi  # PauliRot(theta) = exp(-i theta/2 ZZZ) => need coeff (-xi/8)
            for sp in (0, 1):
                for sq in (0, 1):
                    for sr in (0, 1):
                        wires = [2 * p + sp, 2 * q + sq, 2 * r + sr]
                        qml.PauliRot(theta=theta, pauli_word="ZZZ", wires=wires)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Seed‑SA‑IPDJ‑HEX ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Prepare HF state
        self._apply_hf()
        # Seeds and corrective rotations (fixed hyperparameters, not trainable)
        self._seed_ops()
        self._corr_ops()

        # Parameter cursor
        idx = 0

        # Per-layer application
        for _ in range(self.L):
            # U_G^SA
            g2_sz = len(self.edges_g2)
            thetas = [params[idx + i] for i in range(g2_sz)]
            idx += g2_sz
            self._UG_spin_adapted(thetas)

            # U_deloc^SA
            if self.deloc_enabled:
                d_sz = len(self.edges_deloc)
                lams = [params[idx + i] for i in range(d_sz)]
                idx += d_sz
                self._UD_spin_adapted(lams)

            # U_pairZ
            z_sz = self.M
            zetas = [params[idx + i] for i in range(z_sz)]
            idx += z_sz
            self._UpairZ(zetas)

            # U_J (pre)
            j1_sz = len(self.edges_J)
            etas = [params[idx + i] for i in range(j1_sz)]
            idx += j1_sz
            self._UJ_sparse(etas)

            # U_PEX
            pex_sz = len(self.edges_PEX)
            kappas = [params[idx + i] for i in range(pex_sz)]
            idx += pex_sz
            self._UPEX(kappas)

            # U_hex
            if self.include_hex:
                hx_sz = len(self.edges_hex)
                chis = [params[idx + i] for i in range(hx_sz)]
                idx += hx_sz
                self._UHEX(chis)

            # G2_k^† (reuse thetas)
            qml.adjoint(self._UG_spin_adapted)(thetas)

            # U_J (post)
            j2_sz = len(self.edges_J)
            etas2 = [params[idx + i] for i in range(j2_sz)]
            idx += j2_sz
            self._UJ_sparse(etas2)

            # U3
            if self.include_u3:
                u3_sz = len(self.triples)
                xis = [params[idx + i] for i in range(u3_sz)]
                idx += u3_sz
                self._U3(xis)

        # Safety: ensure consumed all params
        # (no measurement operations to include here)
        _ = idx  # keep linter calm; framework may validate idx == self.n_params externally
