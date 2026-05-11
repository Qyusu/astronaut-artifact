from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ERGDP2CHAnsatz(BaseVQEAnsatz):
    """ERGD-P2CH: Echoed Ring-Geminal with Sparse Pair-Doubles and Correlated-Hopping.

    Symmetry-preserving, seniority-zero ansatz with O(M) parameters per block, where M is the
    number of spatial orbitals. Gates preserve particle number and spin symmetries by tying
    alpha/beta operations and using pair-conserving generators.

    Design choices follow the idea: D_z, Jastrow, echoed sequence of pair-doubles, ring/extra
    geminal exchanges, and correlated-hopping, with distance-binned sparsity on a 1D ring
    of spatial orbitals. The construction is independent of the number of qubits.

    Args:
        device (BaseDevice): Quantum device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (active space supported).
        layers (int, optional): Number of echoed blocks L. Defaults to 2.
        distance_bins (Optional[List[int]], optional): Ring-distance bins for J and correlated-hopping.
            Defaults to [1, 2]. Distances are modulo-ring distances in [1, floor(M/2)].
        k_pair2 (int, optional): Degree cap per orbital for sparse pair-doubles set S_pair2. Defaults to 2.
        m_extra (Optional[int], optional): Number of extra geminal edges beyond ring (rank-selected set).
            Defaults to floor(0.1*M); set 0 for minimal variant.
        echo (bool, optional): Whether to apply echoed half-angle ordering inside each block. Defaults to True.

    Notes:
        - Uses only allowed MolecularHamiltonian getters.
        - Spin-orbital wire mapping: for spatial orbital p, wires are (2p -> alpha, 2p+1 -> beta).
        - Reference state: paired Hartree–Fock-like determinant by filling the first Ne/2 spatial orbitals.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        distance_bins: Optional[List[int]] = None,
        k_pair2: int = 2,
        m_extra: Optional[int] = None,
        echo: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core counts
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Number of spatial orbitals M from active space if available, otherwise from spin orbitals/qubits
        active_orbs: int = self.hamiltonian.get_active_orbitals()
        if active_orbs and active_orbs > 0:
            self.M: int = min(active_orbs, self.n_qubits // 2)
        else:
            spin_orbs: int = self.hamiltonian.get_active_spin_orbitals()
            if not spin_orbs or spin_orbs <= 0:
                spin_orbs = self.hamiltonian.get_spin_orbitals()
            if not spin_orbs or spin_orbs <= 0:
                spin_orbs = self.n_qubits
            self.M = min(spin_orbs // 2, self.n_qubits // 2)

        # Defaults and hyperparameters
        self.layers: int = max(1, int(layers))
        # Distance bins default [1,2] clipped to available ring distances
        if distance_bins is None:
            dbins = [1, 2]
        else:
            dbins = list(distance_bins)
        self.distance_bins: List[int] = self._sanitize_bins(dbins, self.M)
        self.k_pair2: int = max(0, int(k_pair2))
        # m_extra default floor(0.1*M)
        if m_extra is None:
            self.m_extra: int = max(0, int(0.1 * self.M))
        else:
            self.m_extra = max(0, int(m_extra))
        self.echo: bool = bool(echo)

        # Precompute structures on the spatial ring
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges(self.M)
        self.bin_pairs: Dict[int, List[Tuple[int, int]]] = self._build_bins(self.M, self.distance_bins)
        self.pair2_edges: List[Tuple[int, int]] = self._build_pair2_edges(self.M, self.k_pair2)
        self.extra_gem_edges: List[Tuple[int, int]] = self._build_extra_gem_edges(
            self.M, self.m_extra, exclude=set(self.ring_edges)
        )

        # Parameter accounting per block
        n_phi = self.M
        n_lambda = len(self.distance_bins)
        n_gamma = len(self.ring_edges)
        n_eta = len(self.extra_gem_edges)
        n_theta = len(self.pair2_edges)
        n_kappa = len(self.distance_bins)
        self._sizes_per_block = (n_phi, n_lambda, n_gamma, n_eta, n_theta, n_kappa)
        params_per_block = sum(self._sizes_per_block)

        self.n_params: int = self.layers * params_per_block

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ERGD-P2CH ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length self.n_params.
        """
        # 1) Prepare paired Hartree-Fock-like reference state (seniority-zero)
        self._prepare_reference_state()

        # 2) Apply L echoed blocks
        idx = 0
        n_phi, n_lambda, n_gamma, n_eta, n_theta, n_kappa = self._sizes_per_block
        for _ in range(self.layers):
            # Slice parameters of this block
            phi = params[idx : idx + n_phi]
            idx += n_phi
            lambdas = params[idx : idx + n_lambda]
            idx += n_lambda
            gamma = params[idx : idx + n_gamma]
            idx += n_gamma
            eta = params[idx : idx + n_eta]
            idx += n_eta
            theta = params[idx : idx + n_theta]
            idx += n_theta
            kappa = params[idx : idx + n_kappa]
            idx += n_kappa

            # D_z and Jastrow (commuting diagonal terms first)
            self._apply_Dz(phi)
            self._apply_Jastrow(lambdas)

            # Echoed core with half-angles
            if self.echo:
                self._apply_pair2(theta, half=True)
                self._apply_geminal_ring(gamma, half=True)
                self._apply_corr_hop(kappa, half=True)
                self._apply_geminal_extra(eta, half=True)

                self._apply_geminal_extra(eta, half=True)
                self._apply_corr_hop(kappa, half=True)
                self._apply_geminal_ring(gamma, half=True)
                self._apply_pair2(theta, half=True)
            else:
                # Non-echoed variant: full angles in a single ordering
                self._apply_pair2(theta, half=False)
                self._apply_geminal_ring(gamma, half=False)
                self._apply_corr_hop(kappa, half=False)
                self._apply_geminal_extra(eta, half=False)

    # ------------------------ Helper construction methods ------------------------

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _sanitize_bins(self, bins: List[int], M: int) -> List[int]:
        if M <= 1:
            return []
        max_d = M // 2
        out = sorted({d for d in bins if 1 <= int(d) <= max_d})
        return out

    def _build_ring_edges(self, M: int) -> List[Tuple[int, int]]:
        if M <= 1:
            return []
        return [(p, (p + 1) % M) for p in range(M)]

    def _build_bins(self, M: int, bins: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        pairs: Dict[int, List[Tuple[int, int]]] = {d: [] for d in bins}
        if M <= 1:
            return pairs
        for d in bins:
            for p in range(M):
                q = (p + d) % M
                if p < q:
                    pairs[d].append((p, q))
        return pairs

    def _build_pair2_edges(self, M: int, k: int) -> List[Tuple[int, int]]:
        if M <= 1 or k <= 0:
            return []
        deg = [0] * M
        chosen: set = set()
        target_edges = (k * M) // 2
        d = 1
        while len(chosen) < target_edges and d < M:
            for p in range(M):
                q = (p + d) % M
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                if (a, b) in chosen:
                    continue
                if deg[a] < k and deg[b] < k:
                    chosen.add((a, b))
                    deg[a] += 1
                    deg[b] += 1
                    if len(chosen) >= target_edges:
                        break
            d += 1
        return list(chosen)

    def _build_extra_gem_edges(
        self, M: int, m_extra: int, exclude: set
    ) -> List[Tuple[int, int]]:
        if M <= 1 or m_extra <= 0:
            return []
        out: List[Tuple[int, int]] = []
        max_d = M // 2
        for d in range(2, max_d + 1):
            for p in range(M):
                q = (p + d) % M
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                if (a, b) in exclude:
                    continue
                if (a, b) in out:
                    continue
                out.append((a, b))
                if len(out) >= m_extra:
                    return out
        return out

    def _prepare_reference_state(self) -> None:
        # Determine number of electrons, prefer active electrons if provided
        nelec = self.hamiltonian.get_active_electrons()
        if not nelec or nelec <= 0:
            nelec = self.hamiltonian.get_electrons()
        if not nelec or nelec < 0:
            nelec = 0
        n_pairs = max(0, min(self.M, nelec // 2))
        # Fill first n_pairs spatial orbitals with alpha/beta electrons
        for p in range(n_pairs):
            qml.PauliX(wires=self._alpha(p))
            qml.PauliX(wires=self._beta(p))

    # ------------------------ Gate application blocks ------------------------

    def _apply_Dz(self, phi) -> None:
        # e^{-i phi_p (Z_{pα}+Z_{pβ})/2}
        for p in range(self.M):
            a = self._alpha(p)
            b = self._beta(p)
            qml.RZ(phi=phi[p], wires=a)
            qml.RZ(phi=phi[p], wires=b)

    def _apply_Jastrow(self, lambdas) -> None:
        # For each bin d, apply exp[-i λ_d/4 (Zpα+Zpβ)(Zqα+Zqβ)]
        # Implement as four ZZ terms with phi = λ_d/2 in qml.IsingZZ
        for i, d in enumerate(self.distance_bins):
            lam = lambdas[i]
            pairs = self.bin_pairs.get(d, [])
            for (p, q) in pairs:
                pa, pb = self._alpha(p), self._beta(p)
                qa, qb = self._alpha(q), self._beta(q)
                qml.IsingZZ(phi=lam / 2.0, wires=[pa, qa])
                qml.IsingZZ(phi=lam / 2.0, wires=[pa, qb])
                qml.IsingZZ(phi=lam / 2.0, wires=[pb, qa])
                qml.IsingZZ(phi=lam / 2.0, wires=[pb, qb])

    def _apply_geminal_ring(self, gamma, half: bool) -> None:
        # U_gem^ring: For each ring edge (p,q), apply tied-spin iSWAP-like blocks
        scale = 0.5 if half else 1.0
        for i, (p, q) in enumerate(self.ring_edges):
            ang = gamma[i] * scale
            pa, qa = self._alpha(p), self._alpha(q)
            pb, qb = self._beta(p), self._beta(q)
            qml.IsingXX(phi=ang, wires=[pa, qa])
            qml.IsingYY(phi=ang, wires=[pa, qa])
            qml.IsingXX(phi=ang, wires=[pb, qb])
            qml.IsingYY(phi=ang, wires=[pb, qb])

    def _apply_geminal_extra(self, eta, half: bool) -> None:
        # Extra geminal exchanges on selected edges
        if not self.extra_gem_edges:
            return
        scale = 0.5 if half else 1.0
        for i, (p, q) in enumerate(self.extra_gem_edges):
            ang = eta[i] * scale
            pa, qa = self._alpha(p), self._alpha(q)
            pb, qb = self._beta(p), self._beta(q)
            qml.IsingXX(phi=ang, wires=[pa, qa])
            qml.IsingYY(phi=ang, wires=[pa, qa])
            qml.IsingXX(phi=ang, wires=[pb, qb])
            qml.IsingYY(phi=ang, wires=[pb, qb])

    def _apply_pair2(self, theta, half: bool) -> None:
        # Sparse seniority-zero pair-double excitations using FermionicDoubleExcitation
        if not self.pair2_edges:
            return
        scale = 0.5 if half else 1.0
        for i, (p, q) in enumerate(self.pair2_edges):
            ang = theta[i] * scale
            # Pair transfer between spatial orbitals q -> p (undirected set; angle trains sign)
            # Use alpha/beta tied ordering per PennyLane's FermionicDoubleExcitation
            qa, qb = self._alpha(q), self._beta(q)
            pa, pb = self._alpha(p), self._beta(p)
            # Occupied pair wires (q_alpha, q_beta), virtual pair wires (p_alpha, p_beta)
            qml.FermionicDoubleExcitation(weight=ang, wires1=[qa, qb], wires2=[pa, pb])

    def _apply_corr_hop(self, kappa, half: bool) -> None:
        # Correlated-hopping per distance bin using parity-controlled iSWAP-like blocks
        scale = 0.5 if half else 1.0
        for i, d in enumerate(self.distance_bins):
            kap = kappa[i] * scale
            pairs = self.bin_pairs.get(d, [])
            for (p, q) in pairs:
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                # Alpha channel controlled by beta-parity Z_{pβ}Z_{qβ}
                qml.CNOT(wires=[pb, pa])
                qml.CNOT(wires=[qb, pa])
                qml.IsingXX(phi=kap, wires=[pa, qa])
                qml.IsingYY(phi=kap, wires=[pa, qa])
                qml.CNOT(wires=[qb, pa])
                qml.CNOT(wires=[pb, pa])
                # Beta channel controlled by alpha-parity Z_{pα}Z_{qα}
                qml.CNOT(wires=[pa, pb])
                qml.CNOT(wires=[qa, pb])
                qml.IsingXX(phi=kap, wires=[pb, qb])
                qml.IsingYY(phi=kap, wires=[pb, qb])
                qml.CNOT(wires=[qa, pb])
                qml.CNOT(wires=[pa, pb])
