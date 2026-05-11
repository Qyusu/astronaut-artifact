from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMS_SU2d2_DualPost_FM_kTgt(BaseVQEAnsatz):
    """ASMS‑SU2d2‑DualPost‑FM‑κTgt (resource‑hardened v3)

    Distance-aware ansatz with dual-post XY modulation, density couplings, an
    SU(2) exchange block on distance-2 pairs, plus targeted pair-transfer and
    OO/VV/OV mixers. The construction is independent of the number of qubits.

    Defaults are chosen for strong accuracy under moderate resources.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_blocks (int, optional): number of blocks B. Defaults to 2.
        enable_d2 (bool, optional): include distance-2 layers. Defaults to True.
        c_pair_cap (int, optional): number of targeted d=2/d=3 spatial pairs. Defaults to 2.
        use_d3 (bool, optional): enable targeted distance-3 layer. Defaults to True.
        ov_pairs_count (int | None, optional): number of OV exchange pairs. Defaults to 3 (auto-capped).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        enable_d2: bool = True,
        c_pair_cap: int = 2,
        use_d3: bool = True,
        ov_pairs_count: int | None = 3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (only via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()

        # Defensive caps
        self.n_blocks: int = max(1, int(n_blocks))
        self.enable_d2: bool = bool(enable_d2)
        self.c_pair_cap: int = max(0, int(c_pair_cap))
        self.use_d3: bool = bool(use_d3)

        # Resolve underlying PennyLane device wires and align logical wires
        # with the device to avoid WireError on execution.
        dev_wires = None
        try:
            # Common attribute names across wrappers
            cand = getattr(self.device, "dev", None)
            if cand is None:
                cand = getattr(self.device, "device", None)
            if cand is None:
                getter = getattr(self.device, "get_device", None)
                if callable(getter):
                    cand = getter()
            if cand is None:
                cand = getattr(self.device, "pl_device", None)
            if cand is None:
                cand = getattr(self.device, "qml_device", None)
            if cand is not None and hasattr(cand, "wires"):
                dev_wires = list(cand.wires)
        except Exception:
            dev_wires = None
        if dev_wires is None:
            dev_wires = list(range(self.n_qubits))
        self._device_wires: List = list(dev_wires)
        self._num_device_wires: int = len(self._device_wires)

        # Align qubit-related counts with the actual device wires
        if self._num_device_wires < self.n_qubits:
            self.n_qubits = self._num_device_wires
        # Ensure spin-orbital count does not exceed available qubits
        self.n_spin_orb = min(self.n_spin_orb, self.n_qubits)

        # Spatial-orbital count and basic mapping (alpha=2s, beta=2s+1)
        self.n_spatial: int = max(0, self.n_spin_orb // 2)

        # Prepare HF reference state (fill lowest spin orbitals)
        occ_so = min(self.n_elec, self.n_qubits)
        self.hf_state = qml.numpy.zeros(self.n_qubits, dtype=int)
        if occ_so > 0:
            self.hf_state[:occ_so] = 1

        # Distance edge sets over spatial orbitals
        self.edges_d: Dict[int, List[Tuple[int, int]]] = {
            1: [(s, s + 1) for s in range(max(0, self.n_spatial - 1))]
        }
        if self.enable_d2 and self.n_spatial >= 3:
            self.edges_d[2] = [(s, s + 2) for s in range(self.n_spatial - 2)]
        else:
            self.edges_d[2] = []

        # Targeted sets for d=2 and d=3 (central pairs)
        self.S_tgt_d2: List[Tuple[int, int]] = []
        if len(self.edges_d[2]) > 0 and self.c_pair_cap > 0:
            d2_edges = self.edges_d[2]
            mid = len(d2_edges) // 2
            take = min(self.c_pair_cap, len(d2_edges))
            picked: List[int] = []
            for k in range(take):
                idx = mid + ((-1) ** k) * ((k + 1) // 2)
                idx = max(0, min(len(d2_edges) - 1, idx))
                if idx not in picked:
                    picked.append(idx)
            self.S_tgt_d2 = [d2_edges[i] for i in picked]
        self.S_tgt_d3: List[Tuple[int, int]] = []
        if self.use_d3 and self.n_spatial >= 4 and self.c_pair_cap > 0:
            d3_edges = [(s, s + 3) for s in range(self.n_spatial - 3)]
            mid3 = len(d3_edges) // 2
            take3 = min(self.c_pair_cap, len(d3_edges))
            picked3: List[int] = []
            for k in range(take3):
                idx = mid3 + ((-1) ** k) * ((k + 1) // 2)
                idx = max(0, min(len(d3_edges) - 1, idx))
                if idx not in picked3:
                    picked3.append(idx)
            self.S_tgt_d3 = [d3_edges[i] for i in picked3]

        # Occupied/Virtual spatial indices (closed-shell assumption for default ordering)
        occ_sp = min(self.n_spatial, max(0, self.n_elec // 2))
        self.occ_idx: List[int] = list(range(occ_sp))
        self.virt_idx: List[int] = list(range(occ_sp, self.n_spatial))

        # OV matched pairs near frontier
        if ov_pairs_count is None:
            ov_pairs_count = 3
        ov_pairs_count = max(0, int(ov_pairs_count))
        self.ov_pairs: List[Tuple[int, int]] = []
        if self.occ_idx and self.virt_idx and ov_pairs_count > 0:
            kmax = min(ov_pairs_count, len(self.occ_idx), len(self.virt_idx))
            for k in range(kmax):
                o = self.occ_idx[max(0, len(self.occ_idx) - 1 - k)]
                v = self.virt_idx[min(k, len(self.virt_idx) - 1)]
                self.ov_pairs.append((o, v))

        # Parameter counting
        # Distances used: d=1 always; d=2 if enabled and exists
        used_ds = [1] + ([2] if len(self.edges_d[2]) > 0 else [])
        # Per distance: theta_pre (1) + gamma (1) + theta_post (1) + a (1) + b (1) = 5
        per_dist = 5 * len(used_ds)
        # Per block extras: beta2 (1) + alpha1 (1) + alpha2 (1) + kappa (1) + theta_OO (1) + theta_VV (1) = 6
        per_block_extras = 6
        # OV pairs: each has (theta, phi) = 2 params
        per_block_ov = 2 * len(self.ov_pairs)
        self.n_params = self.n_blocks * (per_dist + per_block_extras + per_block_ov)

    # -------------------- Utility mapping --------------------
    @staticmethod
    def _so_alpha(s: int) -> int:
        return 2 * s

    @staticmethod
    def _so_beta(s: int) -> int:
        return 2 * s + 1

    def _w(self, so: int):
        # Map logical spin-orbital index to actual device wire label
        return self._device_wires[so]

    # -------------------- Primitive generators --------------------
    @staticmethod
    def _xy_mixer(theta: float, wires: Tuple[int, int]) -> None:
        # exp(-i theta/2 (XX + YY))
        qml.IsingXX(phi=theta, wires=wires)
        qml.IsingYY(phi=theta, wires=wires)

    def _density_pair(self, gamma: float, p: int, q: int) -> None:
        # Implements exp(-i gamma n_p n_q) using local phases and ZZ
        pw, qw = self._w(p), self._w(q)
        qml.RZ(phi=-gamma / 2.0, wires=pw)
        qml.RZ(phi=-gamma / 2.0, wires=qw)
        qml.IsingZZ(phi=gamma / 2.0, wires=(pw, qw))

    def _density_coupling_ni_nj(self, gamma: float, s_i: int, s_j: int) -> None:
        # n_i n_j = sum_{σ,τ} n_{iσ} n_{jτ}; apply for four spin combinations
        ia, ib = self._so_alpha(s_i), self._so_beta(s_i)
        ja, jb = self._so_alpha(s_j), self._so_beta(s_j)
        self._density_pair(gamma=gamma, p=ia, q=ja)
        self._density_pair(gamma=gamma, p=ia, q=jb)
        self._density_pair(gamma=gamma, p=ib, q=ja)
        self._density_pair(gamma=gamma, p=ib, q=jb)

    def _post_angle(self, base: float, a1: float, b1: float, i_sp: int, delta: float) -> float:
        N = max(1, self.n_spatial)
        arg = 2.0 * qml.numpy.pi * (i_sp + delta) / float(N)
        return float(base + a1 * qml.numpy.cos(arg) + b1 * qml.numpy.sin(arg))

    def _su2_d2_channel(self, beta2: float, s_i: int, s_j: int) -> None:
        # Heisenberg-like channel per spin (XX+YY+ZZ) for alpha and beta
        ia, ib = self._so_alpha(s_i), self._so_beta(s_i)
        ja, jb = self._so_alpha(s_j), self._so_beta(s_j)
        for w in ((self._w(ia), self._w(ja)), (self._w(ib), self._w(jb))):
            qml.IsingXX(phi=beta2, wires=w)
            qml.IsingYY(phi=beta2, wires=w)
            qml.IsingZZ(phi=beta2, wires=w)
        # Add Sz_i Sz_j = 1/4 (Z_b - Z_a)(Z_d - Z_c) via ZZ terms (phi = ± beta2/2)
        # a=ia, b=ib, c=ja, d=jb
        qml.IsingZZ(phi=+beta2 / 2.0, wires=(self._w(ib), self._w(jb)))
        qml.IsingZZ(phi=-beta2 / 2.0, wires=(self._w(ib), self._w(ja)))
        qml.IsingZZ(phi=-beta2 / 2.0, wires=(self._w(ia), self._w(jb)))
        qml.IsingZZ(phi=+beta2 / 2.0, wires=(self._w(ia), self._w(ja)))

    def _givens_rotation(self, theta: float, phi: float, wires: Tuple[int, int]) -> None:
        # Implement a two-mode Givens rotation using supported PennyLane ops
        i, j = wires
        iw, jw = self._w(i), self._w(j)
        qml.PhaseShift(phi, wires=jw)
        qml.SingleExcitation(phi=theta, wires=(iw, jw))
        qml.PhaseShift(-phi, wires=jw)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS‑SU2d2‑DualPost‑FM‑κTgt ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # Prepare Hartree-Fock reference
        if self.n_qubits > 0:
            qml.BasisState(state=self.hf_state, wires=[self._w(i) for i in range(self.n_qubits)])

        p = 0  # parameter cursor

        for _ in range(self.n_blocks):
            # Distance-dependent sandwiched layers
            for d in (1, 2):
                edges = self.edges_d.get(d, [])
                if len(edges) == 0:
                    continue
                # Params for distance d
                theta_pre = params[p]; p += 1
                gamma = params[p]; p += 1
                theta_post = params[p]; p += 1
                a1 = params[p]; b1 = params[p + 1]; p += 2

                for (si, sj) in edges:
                    ia, ib = self._so_alpha(si), self._so_beta(si)
                    ja, jb = self._so_alpha(sj), self._so_beta(sj)

                    # Pre XY on both spins
                    self._xy_mixer(theta=theta_pre, wires=(self._w(ia), self._w(ja)))
                    self._xy_mixer(theta=theta_pre, wires=(self._w(ib), self._w(jb)))

                    # Density-density
                    self._density_coupling_ni_nj(gamma=gamma, s_i=si, s_j=sj)

                    # Dual-post XY with phase offsets delta=0 and delta=1/2
                    th0 = self._post_angle(base=theta_post, a1=a1, b1=b1, i_sp=si, delta=0.0)
                    th1 = self._post_angle(base=theta_post, a1=a1, b1=b1, i_sp=si, delta=0.5)
                    self._xy_mixer(theta=th0, wires=(self._w(ia), self._w(ja)))
                    self._xy_mixer(theta=th0, wires=(self._w(ib), self._w(jb)))
                    self._xy_mixer(theta=th1, wires=(self._w(ia), self._w(ja)))
                    self._xy_mixer(theta=th1, wires=(self._w(ib), self._w(jb)))

            # SU(2) on distance-2 spatial pairs
            beta2 = params[p]; p += 1
            for (si, sj) in self.edges_d.get(2, []):
                self._su2_d2_channel(beta2=beta2, s_i=si, s_j=sj)

            # Nearest-neighbor pair transfer (d=1) using spin-resolved single-excitation
            alpha1 = params[p]; p += 1
            for (si, sj) in self.edges_d.get(1, []):
                qml.SingleExcitation(phi=alpha1, wires=(self._w(self._so_alpha(si)), self._w(self._so_alpha(sj))))
                qml.SingleExcitation(phi=alpha1, wires=(self._w(self._so_beta(si)), self._w(self._so_beta(sj))))

            # Targeted d=2 and d=3 pair transfer
            alpha2 = params[p]; p += 1
            kappa = params[p]; p += 1
            for (si, sj) in self.S_tgt_d2:
                qml.SingleExcitation(phi=alpha2, wires=(self._w(self._so_alpha(si)), self._w(self._so_alpha(sj))))
                qml.SingleExcitation(phi=alpha2, wires=(self._w(self._so_beta(si)), self._w(self._so_beta(sj))))
            if self.use_d3:
                for (si, sj) in self.S_tgt_d3:
                    qml.SingleExcitation(phi=(kappa * alpha2), wires=(self._w(self._so_alpha(si)), self._w(self._so_alpha(sj))))
                    qml.SingleExcitation(phi=(kappa * alpha2), wires=(self._w(self._so_beta(si)), self._w(self._so_beta(sj))))

            # OO / VV mixers along their chains (XY on both spins)
            theta_OO = params[p]; p += 1
            theta_VV = params[p]; p += 1
            for idx in range(max(0, len(self.occ_idx) - 1)):
                si, sj = self.occ_idx[idx], self.occ_idx[idx + 1]
                self._xy_mixer(theta=theta_OO, wires=(self._w(self._so_alpha(si)), self._w(self._so_alpha(sj))))
                self._xy_mixer(theta=theta_OO, wires=(self._w(self._so_beta(si)), self._w(self._so_beta(sj))))
            for idx in range(max(0, len(self.virt_idx) - 1)):
                si, sj = self.virt_idx[idx], self.virt_idx[idx + 1]
                self._xy_mixer(theta=theta_VV, wires=(self._w(self._so_alpha(si)), self._w(self._so_alpha(sj))))
                self._xy_mixer(theta=theta_VV, wires=(self._w(self._so_beta(si)), self._w(self._so_beta(sj))))

            # OV frontier exchanges: two-spin Givens on alpha and beta
            for (o, v) in self.ov_pairs:
                theta_ov = params[p]; phi_ov = params[p + 1]; p += 2
                self._givens_rotation(theta=theta_ov, phi=phi_ov, wires=(self._so_alpha(o), self._so_alpha(v)))
                self._givens_rotation(theta=theta_ov, phi=phi_ov, wires=(self._so_beta(o), self._so_beta(v)))

        return
