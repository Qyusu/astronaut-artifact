from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARAJGGHYBIR2K2PalUTAnsatz(BaseVQEAnsatz):
    """SAGA-RAJ-GG-HYB-IR2-K2-Pal-UT ansatz (Hybrid Grouped Rank-Adapt + Global Residual).

    Number-conserving, O(N) per-layer. Implements:
      - per-qubit RZ phases
      - sector mixers U_occ and U_vir (chain of SingleExcitation), palindromic echo
      - backbone matched occ→vir SingleExcitation (per-occupied parameter)
      - global stride-k entangler ring (pi-ring), split half/half across palindrome
      - grouped low-rank factorized intra-block pair couplings with learned per-orbital scales alpha
      - global rank-`residual_rank` residual vector(s) with scalar gain(s) eta per layer
      - optional ZZ palette on pi-ring pairs, split half/half

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        layers: number of layers L (default 6 for higher accuracy)
        block_size: size of linear blocks for intra-block pairs; if None, set adaptively
        rank: low-rank factors per block (default 3 for accuracy)
        residual_rank: number of global residual vectors (1–2 recommended)
        s_pair: intra-block pair distance cap (1=nearest,2=next-nearest, ...)
        k2_stride: stride for global entangler ring pairs
        include_pi_ring: whether to include the pi-ring entangler
        include_zz_palette: whether to include ZZ palette on the same ring pairs
        echo_mixer: apply symmetric echo for sector mixers
        prepare_hf: prepare Hartree–Fock reference (first Ne wires occupied)
        rz_scale: scale factor for RZ phases
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 6,
        block_size: Optional[int] = None,
        rank: int = 3,
        residual_rank: int = 1,
        s_pair: int = 2,
        k2_stride: int = 2,
        include_pi_ring: bool = True,
        include_zz_palette: bool = True,
        echo_mixer: bool = True,
        prepare_hf: bool = True,
        rz_scale: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Store hyperparameters
        self.layers = max(1, int(layers))
        self.rank = max(1, int(rank))
        self.residual_rank = max(1, min(2, int(residual_rank)))  # keep small as per design
        self.s_pair = max(1, int(s_pair))
        self.k2_stride = max(1, int(k2_stride))
        self.include_pi_ring = bool(include_pi_ring)
        self.include_zz_palette = bool(include_zz_palette)
        self.echo_mixer = bool(echo_mixer)
        self.prepare_hf = bool(prepare_hf)
        self.rz_scale = float(rz_scale)

        # Determine counts using allowed API only
        n_active_elec = int(self.hamiltonian.get_active_electrons())
        if n_active_elec <= 0:
            n_active_elec = int(self.hamiltonian.get_electrons())
        self.n_occ = max(0, min(n_active_elec, self.n_qubits))
        self.n_vir = max(0, self.n_qubits - self.n_occ)

        # Default block size (accuracy-leaning while keeping O(N))
        if block_size is None:
            bs = 12 if self.n_qubits >= 12 else max(4, self.n_qubits)
        else:
            bs = max(2, min(int(block_size), self.n_qubits))
        self.block_size = bs

        # Build circuit structure
        self._build_structure()
        self._compute_param_counts()
        self.n_params = self.layers * self._per_layer_params

    def _build_structure(self) -> None:
        N = self.n_qubits
        self.wires_all = list(range(N))

        # Sector wires
        self.occ_wires = list(range(self.n_occ))
        self.vir_wires = list(range(self.n_occ, N))

        def chain_pairs(ws: List[int]) -> List[Tuple[int, int]]:
            if len(ws) < 2:
                return []
            return [(ws[i], ws[i + 1]) for i in range(len(ws) - 1)]

        # Sector chain mixers
        self.occ_pairs = chain_pairs(self.occ_wires)
        self.vir_pairs = chain_pairs(self.vir_wires)
        self.has_occ_mixer = len(self.occ_pairs) > 0
        self.has_vir_mixer = len(self.vir_pairs) > 0

        # Backbone matched occ→vir pairs (round-robin)
        self.occ_vir_pairs: List[Tuple[int, int]] = []
        if self.n_occ > 0 and self.n_vir > 0:
            for i in range(self.n_occ):
                j = self.n_occ + (i % self.n_vir)
                self.occ_vir_pairs.append((i, j))

        # Global stride-k2 ring (non-overlapping)
        self.pi_pairs: List[Tuple[int, int]] = []
        if self.include_pi_ring and N >= self.k2_stride + 1:
            for start in [0, 1]:
                used = set()
                w = start
                while w + self.k2_stride < N:
                    u, v = w, w + self.k2_stride
                    if (u not in used) and (v not in used):
                        self.pi_pairs.append((u, v))
                        used.add(u)
                        used.add(v)
                    w += 2
                if len(self.pi_pairs) > 0:
                    break
        # ZZ palette uses same ring pairs by default
        self.zz_pairs = list(self.pi_pairs) if self.include_zz_palette else []

        # Blocks of consecutive wires for grouped pairs
        self.blocks: List[List[int]] = []
        b = 0
        while b < N:
            self.blocks.append(list(range(b, min(b + self.block_size, N))))
            b += self.block_size

        # Intra-block relative pairs up to s_pair distance
        self.block_rel_pairs: List[List[Tuple[int, int]]] = []
        for blk in self.blocks:
            m = len(blk)
            rel_pairs: List[Tuple[int, int]] = []
            for d in range(1, min(self.s_pair, m - 1) + 1):
                for i in range(0, m - d):
                    rel_pairs.append((i, i + d))
            self.block_rel_pairs.append(rel_pairs)

    def _compute_param_counts(self) -> None:
        N = self.n_qubits
        # RZ phases
        self._n_phi = N
        # Sector mixers (scalar each if present)
        self._n_gamma_occ = 1 if self.has_occ_mixer else 0
        self._n_gamma_vir = 1 if self.has_vir_mixer else 0
        # Backbone matched pairs (one angle per occ)
        self._n_theta_ov = len(self.occ_vir_pairs)
        # Global pi-ring scalar
        self._n_gamma_pi = 1 if len(self.pi_pairs) > 0 else 0
        # ZZ palette scalar
        self._n_zeta = 1 if len(self.zz_pairs) > 0 else 0
        # Low-rank block gammas and u-vectors
        self._n_block_gamma = self.rank * len(self.blocks)
        self._n_block_u = self.rank * sum(len(blk) for blk in self.blocks)  # equals rank*N
        # Per-orbital scales alpha
        self._n_alpha = N
        # Residual vectors r and scalar etas
        self._n_r = self.residual_rank * N
        self._n_eta = self.residual_rank

        self._per_layer_params = (
            self._n_phi
            + self._n_gamma_occ
            + self._n_gamma_vir
            + self._n_theta_ov
            + self._n_gamma_pi
            + self._n_zeta
            + self._n_block_gamma
            + self._n_block_u
            + self._n_alpha
            + self._n_r
            + self._n_eta
        )

    def _apply_sector_mixer(self, gamma: float, pairs: List[Tuple[int, int]]) -> None:
        for (i, j) in pairs:
            qml.SingleExcitation(phi=gamma, wires=[i, j])

    def _apply_backbone(self, thetas: qml.numpy.ndarray) -> None:
        for t, (i, j) in enumerate(self.occ_vir_pairs):
            qml.SingleExcitation(phi=thetas[t], wires=[i, j])

    def _apply_pi_ring(self, gamma_pi_half: float) -> None:
        for (u, v) in self.pi_pairs:
            qml.SingleExcitation(phi=gamma_pi_half, wires=[u, v])

    def _apply_zz_palette(self, zeta_half: float) -> None:
        for (u, v) in self.zz_pairs:
            qml.IsingZZ(phi=zeta_half, wires=[u, v])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-RAJ-GG-HYB-IR2-K2-Pal-UT circuit.

        Args:
            params (qml.numpy.ndarray): parameters of shape (n_params,).
        """
        N = self.n_qubits
        if self.prepare_hf and N > 0:
            occ_bits = qml.numpy.zeros(shape=(N,), dtype=int)
            if self.n_occ > 0:
                occ_bits[: self.n_occ] = 1
            qml.BasisState(state=occ_bits, wires=self.wires_all)

        idx = 0
        eps = 1e-12

        for _ in range(self.layers):
            # 1) Per-qubit RZ phases
            phi = params[idx : idx + self._n_phi]
            idx += self._n_phi
            for w in range(N):
                qml.RZ(phi=self.rz_scale * phi[w], wires=w)

            # 2) Sector mixers (half angles)
            gamma_occ = 0.0
            gamma_vir = 0.0
            if self._n_gamma_occ:
                gamma_occ = 0.5 * params[idx]
                idx += 1
                self._apply_sector_mixer(gamma=gamma_occ, pairs=self.occ_pairs)
            if self._n_gamma_vir:
                gamma_vir = 0.5 * params[idx]
                idx += 1
                self._apply_sector_mixer(gamma=gamma_vir, pairs=self.vir_pairs)

            # 3) Backbone matched occ→vir SingleExcitation (full angles)
            if self._n_theta_ov:
                theta_ov = params[idx : idx + self._n_theta_ov]
                idx += self._n_theta_ov
                self._apply_backbone(thetas=theta_ov)

            # 4) Global pi-ring (half) and ZZ palette (half)
            gamma_pi_half = 0.0
            if self._n_gamma_pi:
                gamma_pi_half = 0.5 * params[idx]
                idx += 1
                self._apply_pi_ring(gamma_pi_half=gamma_pi_half)
            zeta_half = 0.0
            if self._n_zeta:
                zeta_half = 0.5 * params[idx]
                idx += 1
                self._apply_zz_palette(zeta_half=zeta_half)

            # 5) Low-rank grouped intra-block pairs + global residual(s) with per-orbital scales
            #    Read block gammas
            block_gammas: List[List[float]] = []
            for _b, _blk in enumerate(self.blocks):
                gam_b = []
                for _k in range(self.rank):
                    gam_b.append(params[idx])
                    idx += 1
                block_gammas.append(gam_b)
            #    Read u-vectors and normalize to s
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
            #    Per-orbital scales alpha
            alpha = params[idx : idx + self._n_alpha]
            idx += self._n_alpha
            #    Residual vectors and gains
            r_list: List[qml.numpy.ndarray] = []
            for _rr in range(self.residual_rank):
                r = params[idx : idx + N]
                idx += N
                r_list.append(r)
            eta_list: List[float] = []
            for _rr in range(self.residual_rank):
                eta_list.append(params[idx])
                idx += 1

            def apply_grouped_pairs() -> None:
                # Apply grouped factorized couplings in a fixed order
                for b_idx, blk in enumerate(self.blocks):
                    rel_pairs = self.block_rel_pairs[b_idx]
                    if not rel_pairs:
                        continue
                    s_list = block_svecs[b_idx]
                    gam_list = block_gammas[b_idx]
                    for (ri, rj) in rel_pairs:
                        p = blk[ri]
                        q = blk[rj]
                        # Low-rank component
                        angle = 0.0
                        for k in range(self.rank):
                            angle = angle + gam_list[k] * s_list[k][ri] * s_list[k][rj]
                        # Global residual(s)
                        if self.residual_rank > 0:
                            for rr in range(self.residual_rank):
                                angle = angle + eta_list[rr] * r_list[rr][p] * r_list[rr][q]
                        # Per-orbital scales
                        angle = angle * alpha[p] * alpha[q]
                        qml.SingleExcitation(phi=angle, wires=[p, q])

            apply_grouped_pairs()

            # 6) Close palindrome: echo grouped pairs, then second halves for pi, ZZ, mixers
            qml.adjoint(fn=apply_grouped_pairs)()

            if self._n_zeta:
                self._apply_zz_palette(zeta_half=zeta_half)
            if self._n_gamma_pi:
                self._apply_pi_ring(gamma_pi_half=gamma_pi_half)
            if self.echo_mixer:
                if self._n_gamma_vir:
                    self._apply_sector_mixer(gamma=gamma_vir, pairs=self.vir_pairs)
                if self._n_gamma_occ:
                    self._apply_sector_mixer(gamma=gamma_occ, pairs=self.occ_pairs)

        return
