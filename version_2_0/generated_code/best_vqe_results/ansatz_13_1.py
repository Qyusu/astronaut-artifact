from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARAJIR2K2PalUTAnsatz(BaseVQEAnsatz):
    """SAGA-RAJ-IR2-K2-Pal-UT (Adaptive Screening, Smooth Factors, Measurement-Aware).

    This ansatz implements number-conserving layer blocks with
    - per-qubit RZ phases,
    - occupied/virtual sector mixers (Givens/SingleExcitation rings),
    - matched occupied-to-virtual pair exchanges,
    - optional global stride-k entangling pairs ("pi-ring"),
    - low-rank factorized intra-block pair couplings with smooth vectors (normalized-u),
    - optional ZZ palette couplings sharing the same pair set.

    Hyperparameters are independent of the number of qubits; the circuit scales O(N) per layer.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        layers: number of ansatz layers L
        block_size: size of wire blocks for factorized intra-block couplings; if None, set adaptively
        rank: low-rank factors per block (r_ρ)
        s_pair: number of intra-block pair distances to include (1 => nearest neighbor, 2 => add next-nearest, ...)
        k2_stride: stride for global entangling ring (P_pi)
        include_pi_ring: include global stride-k entangler ring
        echo_mixer: apply forward/back echo mixers (U_vir, U_occ) symmetrically
        prepare_hf: prepare Hartree–Fock reference by populating first N_e electrons
        rz_scale: scale factor applied to RZ phase parameters (kept for tuning)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 4,
        block_size: Optional[int] = None,
        rank: int = 2,
        s_pair: int = 2,
        k2_stride: int = 2,
        include_pi_ring: bool = True,
        echo_mixer: bool = True,
        prepare_hf: bool = True,
        rz_scale: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Store hyperparameters (with safe defaults)
        self.layers = max(1, int(layers))
        self.rank = max(1, int(rank))
        self.s_pair = max(1, int(s_pair))
        self.k2_stride = max(1, int(k2_stride))
        self.include_pi_ring = bool(include_pi_ring)
        self.echo_mixer = bool(echo_mixer)
        self.prepare_hf = bool(prepare_hf)
        self.rz_scale = float(rz_scale)

        # Determine electron counts using allowed API methods only
        n_active_elec = int(self.hamiltonian.get_active_electrons())
        if n_active_elec <= 0:
            n_active_elec = int(self.hamiltonian.get_electrons())
        self.n_occ = max(0, min(n_active_elec, self.n_qubits))
        self.n_vir = max(0, self.n_qubits - self.n_occ)

        # Adaptive default block size for linear scaling (keeps per-layer params ~ O(N))
        if block_size is None:
            # Choose a moderate block size for accuracy and linear scaling
            bs = 8 if self.n_qubits >= 8 else max(4, self.n_qubits)
        else:
            bs = max(2, min(int(block_size), self.n_qubits))
        self.block_size = bs

        # Build wire partitions and pair sets (all deterministic, independent of system specifics)
        self._build_structure()

        # Precompute per-layer parameter counts (linear in N)
        self._compute_param_counts()
        self.n_params = self.layers * self._per_layer_params

    def _build_structure(self) -> None:
        """Precompute wires, blocks, and pair lists used by the circuit."""
        N = self.n_qubits
        self.wires_all = list(range(N))
        # Sector wires
        self.occ_wires = list(range(self.n_occ))
        self.vir_wires = list(range(self.n_occ, N))

        # Neighbor chains for sector mixers (SingleExcitation rings)
        def chain_pairs(ws: List[int]) -> List[Tuple[int, int]]:
            if len(ws) < 2:
                return []
            pairs = [(ws[i], ws[i + 1]) for i in range(len(ws) - 1)]
            return pairs

        self.occ_pairs = chain_pairs(self.occ_wires)
        self.vir_pairs = chain_pairs(self.vir_wires)
        self.has_occ_mixer = len(self.occ_pairs) > 0
        self.has_vir_mixer = len(self.vir_pairs) > 0

        # Matched occ→vir pairs (deterministic round-robin matching)
        self.occ_vir_pairs: List[Tuple[int, int]] = []
        if self.n_occ > 0 and self.n_vir > 0:
            for i in range(self.n_occ):
                j = self.n_occ + (i % self.n_vir)
                self.occ_vir_pairs.append((i, j))

        # Global stride-k2 ring (non-overlapping set): pairs (w, w+k2) with step-2 start to avoid collisions
        self.pi_pairs: List[Tuple[int, int]] = []
        if self.include_pi_ring and N >= self.k2_stride + 1:
            for start in [0, 1]:
                w = start
                used = set()
                while w + self.k2_stride < N:
                    u, v = w, w + self.k2_stride
                    if (u not in used) and (v not in used):
                        self.pi_pairs.append((u, v))
                        used.add(u)
                        used.add(v)
                    w += 2
                if len(self.pi_pairs) > 0:
                    break  # take the first non-empty tiling
        # ZZ palette uses same set for simplicity
        self.zz_pairs = list(self.pi_pairs)

        # Blocks: consecutive groups of size block_size (last may be smaller)
        self.blocks: List[List[int]] = []
        b = 0
        while b < N:
            self.blocks.append(list(range(b, min(b + self.block_size, N))))
            b += self.block_size

        # Intra-block screened pairs up to s_pair separations (relative indices)
        self.block_rel_pairs: List[List[Tuple[int, int]]] = []
        for blk in self.blocks:
            m = len(blk)
            rel_pairs: List[Tuple[int, int]] = []
            for d in range(1, min(self.s_pair, m - 1) + 1):
                for i in range(0, m - d):
                    rel_pairs.append((i, i + d))
            self.block_rel_pairs.append(rel_pairs)

    def _compute_param_counts(self) -> None:
        """Compute and cache the parameter layout per layer."""
        N = self.n_qubits
        # RZ on every qubit
        self._n_phi = N
        # Sector mixers (scalars only if mixer has any pairs)
        self._n_gamma_occ = 1 if self.has_occ_mixer else 0
        self._n_gamma_vir = 1 if self.has_vir_mixer else 0
        # Matched occ→vir angles (one per matched pair)
        self._n_theta_ov = len(self.occ_vir_pairs)
        # Global pi-ring scalar
        self._n_gamma_pi = 1 if len(self.pi_pairs) > 0 else 0
        # ZZ palette scalar
        self._n_zeta = 1 if len(self.zz_pairs) > 0 else 0
        # Low-rank factorized block parameters
        self._n_block_gamma = self.rank * len(self.blocks)
        # u-vectors (one vector of length |block| per rank per block) → totals to rank * N
        self._n_block_u = self.rank * sum(len(blk) for blk in self.blocks)

        self._per_layer_params = (
            self._n_phi
            + self._n_gamma_occ
            + self._n_gamma_vir
            + self._n_theta_ov
            + self._n_gamma_pi
            + self._n_zeta
            + self._n_block_gamma
            + self._n_block_u
        )

    def _apply_sector_mixer(self, gamma: float, pairs: List[Tuple[int, int]]) -> None:
        """Apply a simple chain mixer via SingleExcitation on given pairs."""
        if len(pairs) == 0:
            return
        for (i, j) in pairs:
            qml.SingleExcitation(phi=gamma, wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-RAJ-IR2-K2-Pal-UT ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
                Do not reassign or modify 'params'; only read by index.
        """
        N = self.n_qubits
        # Optional Hartree–Fock (Jordan–Wigner) initialization
        if self.prepare_hf and N > 0:
            occ_bits = qml.numpy.zeros(shape=(N,), dtype=int)
            if self.n_occ > 0:
                occ_bits[: self.n_occ] = 1
            qml.BasisState(state=occ_bits, wires=self.wires_all)

        idx = 0
        eps = 1e-12

        for _layer in range(self.layers):
            # 1) Per-qubit RZ phases
            phi = params[idx : idx + self._n_phi]
            idx += self._n_phi
            if self._n_phi > 0:
                for w in range(N):
                    qml.RZ(phi=self.rz_scale * phi[w], wires=w)

            # 2) Half mixers on sectors
            if self._n_gamma_occ:
                gamma_occ = params[idx]
                idx += 1
                self._apply_sector_mixer(gamma=0.5 * gamma_occ, pairs=self.occ_pairs)
            if self._n_gamma_vir:
                gamma_vir = params[idx]
                idx += 1
                self._apply_sector_mixer(gamma=0.5 * gamma_vir, pairs=self.vir_pairs)

            # 3) Matched occ→vir exchanges
            if self._n_theta_ov:
                theta_ov = params[idx : idx + self._n_theta_ov]
                idx += self._n_theta_ov
                for t, (i, j) in enumerate(self.occ_vir_pairs):
                    qml.SingleExcitation(phi=theta_ov[t], wires=[i, j])

            # 4) Global stride-k entangler ring
            if self._n_gamma_pi:
                gamma_pi = params[idx]
                idx += 1
                for (u, v) in self.pi_pairs:
                    qml.SingleExcitation(phi=gamma_pi, wires=[u, v])

            # 5) Low-rank factorized intra-block pair couplings
            #    Read block gammas then u-vectors; normalize u to s = u/||u||
            #    Layout: [gammas for all blocks] then [u-vectors for all blocks & ranks]
            # Gammas per block
            block_gammas: List[List[float]] = []
            for _b, blk in enumerate(self.blocks):
                gam_b = []
                for _k in range(self.rank):
                    gam_b.append(params[idx])
                    idx += 1
                block_gammas.append(gam_b)
            # U-vectors → normalized s-vectors per block and rank
            block_svecs: List[List[qml.numpy.ndarray]] = []
            for _b, blk in enumerate(self.blocks):
                m = len(blk)
                s_list = []
                for _k in range(self.rank):
                    u = params[idx : idx + m]
                    idx += m
                    nrm = qml.numpy.sqrt(qml.numpy.sum(u * u))
                    nrm = qml.numpy.where(nrm < eps, 1.0, nrm)
                    s = u / nrm
                    s_list.append(s)
                block_svecs.append(s_list)
            # Apply factorized couplings within each block for screened pairs
            for b_idx, blk in enumerate(self.blocks):
                rel_pairs = self.block_rel_pairs[b_idx]
                if not rel_pairs:
                    continue
                s_list = block_svecs[b_idx]
                gam_list = block_gammas[b_idx]
                for (ri, rj) in rel_pairs:
                    angle = 0.0
                    for k in range(self.rank):
                        angle = angle + gam_list[k] * s_list[k][ri] * s_list[k][rj]
                    qml.SingleExcitation(phi=angle, wires=[blk[ri], blk[rj]])

            # 6) ZZ palette couplings (optional)
            if self._n_zeta:
                zeta = params[idx]
                idx += 1
                for (u, v) in self.zz_pairs:
                    qml.IsingZZ(phi=zeta, wires=[u, v])

            # 7) Echo mixers (symmetric close)
            if self.echo_mixer:
                if self._n_gamma_vir:
                    self._apply_sector_mixer(gamma=0.5 * 0.0, pairs=self.vir_pairs)
                if self._n_gamma_occ:
                    self._apply_sector_mixer(gamma=0.5 * 0.0, pairs=self.occ_pairs)

        # Sanity check: all parameters consumed
        # (No runtime assert; relying on consistent n_params computed in __init__)
        return
