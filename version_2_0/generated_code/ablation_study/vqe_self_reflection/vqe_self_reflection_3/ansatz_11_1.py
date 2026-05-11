from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
import numpy as np
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFStrictEchoNNUntiedPairRingLateOVDyadGsaDgKwRefined(BaseVQEAnsatz):
    """HF-Strict EchoNN + Untied PairRing + Late OV-Dyad (Sparse Diagonals, Screened Tail) — GSA/DG/KW-refined

    This ansatz prepares the HF reference and applies, in order:
      - Layer-1 strict echoed NN spin-adapted orbital rotations (XY) with untied angles per NN edge
      - Untied NN pair-ring (double-excitation) per NN edge
      - Block-tied on-site diagonal U_on
      - Layer-1 sparse block-aware Jastrow U_JLap with tied bin parameters
      - OV dyadic spin-adapted rotations with parameters tied by dyad rank and (intra/inter)-block bin
      - Optional screened Layer-2: extra XY edges, extra pair-ring edges, and a second Jastrow layer

    The construction adapts automatically to the number of qubits and the active-electron/orbital counts
    provided by the MolecularHamiltonian. No measurements are performed here.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian

        mapping (str, optional): logical mapping hint ('parity' default, 'JW' optional). Informational only.
        L (int, optional): number of layers (1 or 2). If None, chosen automatically (default 2 if system size allows).
        tau (float, optional): screening threshold for selecting Layer-2 candidates (default 0.8)
        tau_tail (float, optional): tail-mass threshold used for enabling L=2 if not explicitly given (default 0.85)
        delta_xy_cap (int, optional): per-node degree cap for extra XY edges in Layer-2 (default 3)
        delta_pair_cap (int, optional): per-node degree cap for extra pair-ring edges in Layer-2 (default 2)
        n_max_block (int, optional): max block size in automatic partition (default 6)
        D_max (int, optional): max number of log-spaced inter-block chords (default min(3, ceil(log2 N_spatial)))
        m_min (int, optional): minimum population threshold to keep a Jastrow bin (default 3)
        alpha1 (float, optional): echo ZZ sandwich phase in Layer-1 XY (default 0.15)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "parity",
        L: Optional[int] = None,
        tau: float = 0.8,
        tau_tail: float = 0.85,
        delta_xy_cap: int = 3,
        delta_pair_cap: int = 2,
        n_max_block: int = 6,
        D_max: Optional[int] = None,
        m_min: int = 3,
        alpha1: float = 0.15,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Basic electron/orbital counts (active if available)
        spin_act = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(spin_act, int) or spin_act <= 0:
            spin_act = self.hamiltonian.get_spin_orbitals()
            if not isinstance(spin_act, int) or spin_act <= 0:
                spin_act = self.n_qubits
        spin_act = min(spin_act, self.n_qubits)
        self.n_spatial: int = max(1, spin_act // 2)  # number of spatial orbitals represented

        nelec = self.hamiltonian.get_active_electrons()
        if not isinstance(nelec, int) or nelec <= 0:
            nelec = self.hamiltonian.get_electrons()
            if not isinstance(nelec, int) or nelec <= 0:
                # heuristic fallback: half-filling closed-shell if unknown
                nelec = min(self.n_qubits, 2 * (self.n_spatial // 2))
        self.n_elec: int = max(0, min(nelec, self.n_qubits))

        # Hyperparameters
        self.mapping: str = mapping
        self.tau: float = float(tau)
        self.tau_tail: float = float(tau_tail)
        self.delta_xy_cap: int = int(delta_xy_cap)
        self.delta_pair_cap: int = int(delta_pair_cap)
        self.n_max_block: int = int(n_max_block) if n_max_block > 0 else 6
        self.alpha1: float = float(alpha1)

        # Default D_max if None
        if D_max is None:
            D_default = int(np.ceil(np.log2(max(2, self.n_spatial))))
            D_default = max(1, min(3, D_default))
            self.D_max: int = D_default
        else:
            self.D_max = int(D_max)
        self.m_min: int = int(m_min)

        # Derived system structure
        self.blocks: List[List[int]] = self._auto_blocks(self.n_spatial, self.n_max_block)
        self.block_index_of: List[int] = self._invert_blocks(self.blocks, self.n_spatial)
        self.block_rep: List[int] = [b[0] for b in self.blocks]  # representative orbital per block

        # NN backbone over spatial orbitals
        self.nn_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(self.n_spatial - 1)]
        self.nn_color0: List[Tuple[int, int]] = [(i, j) for (i, j) in self.nn_edges if (i % 2) == 0]
        self.nn_color1: List[Tuple[int, int]] = [(i, j) for (i, j) in self.nn_edges if (i % 2) == 1]

        # Decide L automatically if not provided
        if L is None:
            enable_L2 = self.n_spatial >= 4 and (self.n_spatial > 2 or self.tau_tail >= 0.5)
            self.L: int = 2 if enable_L2 else 1
        else:
            self.L = int(L)
            if self.L not in (1, 2):
                self.L = 2 if self.n_spatial >= 4 else 1

        # Screened Layer-2 candidates (distance-based proxy in lieu of integrals)
        self.extra_xy_edges_L2: List[Tuple[int, int]] = []
        self.extra_pair_edges_L2: List[Tuple[int, int]] = []
        if self.L >= 2 and self.n_spatial >= 4:
            self.extra_xy_edges_L2 = self._screen_edges_L2(
                degree_cap=self.delta_xy_cap, tau=self.tau, prefer_type="xy"
            )
            self.extra_pair_edges_L2 = self._screen_edges_L2(
                degree_cap=self.delta_pair_cap, tau=self.tau, prefer_type="pair"
            )

        # Jastrow bins (sparse, block-aware): layer 1
        self.jastrow_bins_L1: List[Dict] = self._build_jastrow_bins()
        # Optionally layer 2 uses same bin structure but different parameters
        self.jastrow_bins_L2: List[Dict] = self._build_jastrow_bins() if self.L >= 2 else []

        # OV dyadic partners and parameter tying bins
        self.ov_pairs: List[Tuple[int, int, int, int]] = []  # (occ, virt, d_idx, bin_idx)
        self.ov_d_vals: List[int] = []  # present dyadic ranks (1-based)
        self.ov_bin_labels: List[str] = []  # present bin labels in order ('intra','inter')
        self.ov_param_map: Dict[Tuple[int, str], int] = {}
        self._build_ov_dyad()

        # Count parameters deterministically
        self.n_params = 0
        # Layer-1: XY (NN) + pair-ring (NN)
        self.n_xy_L1 = len(self.nn_edges)
        self.n_pair_L1 = len(self.nn_edges)
        self.n_params += self.n_xy_L1 + self.n_pair_L1
        # U_on tied per block
        self.n_on = len(self.blocks)
        self.n_params += self.n_on
        # Jastrow L1
        self.n_jastrow_L1 = len(self.jastrow_bins_L1)
        self.n_params += self.n_jastrow_L1
        # OV dyad tied by (d, bin)
        self.n_ov = len(self.ov_param_map)
        self.n_params += self.n_ov
        # Layer-2 extras
        self.n_xy_L2 = len(self.extra_xy_edges_L2)
        self.n_pair_L2 = len(self.extra_pair_edges_L2)
        self.n_params += self.n_xy_L2 + self.n_pair_L2
        # Jastrow L2
        self.n_jastrow_L2 = len(self.jastrow_bins_L2)
        self.n_params += self.n_jastrow_L2

    # ---------------------------
    # Helper builders and utilities
    # ---------------------------
    def _auto_blocks(self, n_spatial: int, n_max: int) -> List[List[int]]:
        """Automatic contiguous blocks capped by n_max size (fallback for DG localization)."""
        blocks: List[List[int]] = []
        start = 0
        while start < n_spatial:
            end = min(n_spatial, start + n_max)
            blocks.append(list(range(start, end)))
            start = end
        return blocks

    def _invert_blocks(self, blocks: List[List[int]], n_spatial: int) -> List[int]:
        idx = [-1] * n_spatial
        for b_id, blk in enumerate(blocks):
            for p in blk:
                idx[p] = b_id
        return idx

    def _distance_weight(self, i: int, j: int) -> float:
        d = abs(i - j)
        return 0.0 if d <= 1 else 1.0 / float(d * d)

    def _screen_edges_L2(self, degree_cap: int, tau: float, prefer_type: str) -> List[Tuple[int, int]]:
        """Select extra non-NN edges using a simple distance-based proxy and degree caps.
        prefer_type is informational only here; both XY and pair use the same geometric proxy.
        """
        candidates: List[Tuple[int, int, float]] = []
        for i in range(self.n_spatial):
            for j in range(i + 2, self.n_spatial):  # exclude NN and identity
                w = self._distance_weight(i, j)
                if w > 0.0:
                    candidates.append((i, j, w))
        if not candidates:
            return []
        # sort by score descending
        candidates.sort(key=lambda x: x[2], reverse=True)
        total_mass = sum(w for _, _, w in candidates)
        if total_mass <= 0:
            return []
        # Greedy pick until mass >= tau subject to degree caps
        picked: List[Tuple[int, int]] = []
        deg: Dict[int, int] = {i: 0 for i in range(self.n_spatial)}
        mass = 0.0
        for i, j, w in candidates:
            if deg[i] >= degree_cap or deg[j] >= degree_cap:
                continue
            picked.append((i, j))
            deg[i] += 1
            deg[j] += 1
            mass += w
            if mass / total_mass >= tau:
                break
        return picked

    def _intra_block_pairs(self, blk: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if len(blk) >= 2:
            for a in range(len(blk)):
                for b in range(a + 1, len(blk)):
                    pairs.append((blk[a], blk[b]))
        return pairs

    def _build_jastrow_bins(self) -> List[Dict]:
        """Construct sparse block-aware Jastrow bins.
        Each bin dict has keys: {'label': str, 'pairs': List[(p,q)]}
        """
        bins: List[Dict] = []
        # Bin 0: intra-block all pairs
        intra_pairs: List[Tuple[int, int]] = []
        for blk in self.blocks:
            intra_pairs.extend(self._intra_block_pairs(blk))
        if len(intra_pairs) >= self.m_min:
            bins.append({"label": "intra", "pairs": intra_pairs})

        # Bin 1: near-block neighbors (boundary pairs)
        near_pairs: List[Tuple[int, int]] = []
        for b in range(len(self.blocks) - 1):
            left_block = self.blocks[b]
            right_block = self.blocks[b + 1]
            if left_block and right_block:
                near_pairs.append((left_block[-1], right_block[0]))
        if len(near_pairs) >= self.m_min:
            bins.append({"label": "near", "pairs": near_pairs})

        # Log-spaced inter-block chords: distances 2, 4, 8, ... up to D_max
        max_delta = min(self.D_max, max(1, len(self.blocks) - 1))
        deltas = []
        d = 2
        while d <= max_delta and d <= len(self.blocks) - 1:
            deltas.append(d)
            d *= 2
        # If no power-of-two delta fell in range but there are >1 block gaps, add the largest available
        if not deltas and len(self.blocks) > 2:
            deltas = [len(self.blocks) - 1]

        for delta in deltas:
            chord_pairs: List[Tuple[int, int]] = []
            for b in range(len(self.blocks) - delta):
                b2 = b + delta
                # representative pair (first of block b, first of block b2)
                p = self.blocks[b][0]
                q = self.blocks[b2][0]
                chord_pairs.append((p, q))
            if len(chord_pairs) >= self.m_min:
                bins.append({"label": f"delta{delta}", "pairs": chord_pairs})

        return bins

    def _build_ov_dyad(self) -> None:
        """Select OV dyadic partners and build parameter tying map.
        - Prefer intra-block partners; otherwise nearest higher-index virtuals.
        - Up to dyadic ranks d in {1, 2} if available.
        - Parameters tied by (d, bin_label) with bin_label in {'intra','inter'} as present.
        """
        n_occ_spatial = min(self.n_spatial, self.n_elec // 2)
        n_virt_spatial = max(0, self.n_spatial - n_occ_spatial)
        if n_occ_spatial <= 0 or n_virt_spatial <= 0:
            self.ov_pairs = []
            self.ov_d_vals = []
            self.ov_bin_labels = []
            self.ov_param_map = {}
            return

        virtuals = list(range(n_occ_spatial, self.n_spatial))

        pairs: List[Tuple[int, int, int, int]] = []
        present_d: List[int] = []
        present_bins: List[str] = []

        def find_virtuals_for_occ(i: int) -> List[int]:
            bi = self.block_index_of[i]
            # intra-block virtuals first
            intra_vs = [v for v in virtuals if self.block_index_of[v] == bi]
            # then nearest remaining by index order
            rest_vs = [v for v in virtuals if self.block_index_of[v] != bi]
            cand = intra_vs + rest_vs
            return cand

        for i in range(n_occ_spatial):
            cand_vs = find_virtuals_for_occ(i)
            # d=1 partner
            if len(cand_vs) >= 1:
                a1 = cand_vs[0]
                bin_label1 = "intra" if self.block_index_of[i] == self.block_index_of[a1] else "inter"
                pairs.append((i, a1, 0, 0))  # d_idx=0, bin_idx placeholder
                if 1 not in present_d:
                    present_d.append(1)
                if bin_label1 not in present_bins:
                    present_bins.append(bin_label1)
            # d=2 partner
            if len(cand_vs) >= 2:
                a2 = cand_vs[1]
                bin_label2 = "intra" if self.block_index_of[i] == self.block_index_of[a2] else "inter"
                pairs.append((i, a2, 1, 0))
                if 2 not in present_d:
                    present_d.append(2)
                if bin_label2 not in present_bins:
                    present_bins.append(bin_label2)

        present_d.sort()
        # fix bin label order: intra first if present, then inter
        bin_order: List[str] = []
        if "intra" in present_bins:
            bin_order.append("intra")
        if "inter" in present_bins:
            bin_order.append("inter")

        # Build (d, bin) -> local index map
        ov_param_map: Dict[Tuple[int, str], int] = {}
        running = 0
        for d in present_d:
            for bl in bin_order:
                ov_param_map[(d, bl)] = running
                running += 1

        # annotate bin indices for pairs
        annotated_pairs: List[Tuple[int, int, int, int]] = []
        for (i, a, d_idx, _bin_idx) in pairs:
            d_val = d_idx + 1
            blab = "intra" if self.block_index_of[i] == self.block_index_of[a] else "inter"
            bin_local_idx = ov_param_map[(d_val, blab)]
            annotated_pairs.append((i, a, d_idx, bin_local_idx))

        self.ov_pairs = annotated_pairs
        self.ov_d_vals = present_d
        self.ov_bin_labels = bin_order
        self.ov_param_map = ov_param_map

    # ---------------------------
    # Wire helpers
    # ---------------------------
    def _alpha_wire(self, spatial: int) -> int:
        return 2 * spatial

    def _beta_wire(self, spatial: int) -> int:
        return 2 * spatial + 1

    def _orbital_wires(self, p: int, q: int) -> List[int]:
        # Return wires for spin-adapted orbital rotation between spatial orbitals p and q
        return [self._alpha_wire(p), self._alpha_wire(q), self._beta_wire(p), self._beta_wire(q)]

    def _zz_echo(self, p: int, q: int, alpha: float) -> None:
        # exp(-i alpha Z_p Z_q) on both alpha and beta spins -> use IsingZZ with phi=2*alpha
        pa, qa = self._alpha_wire(p), self._alpha_wire(q)
        pb, qb = self._beta_wire(p), self._beta_wire(q)
        qml.IsingZZ(phi=2.0 * alpha, wires=[pa, qa])
        qml.IsingZZ(phi=2.0 * alpha, wires=[pb, qb])

    def _zz_echo_dag(self, p: int, q: int, alpha: float) -> None:
        pa, qa = self._alpha_wire(p), self._alpha_wire(q)
        pb, qb = self._beta_wire(p), self._beta_wire(q)
        qml.IsingZZ(phi=-2.0 * alpha, wires=[pa, qa])
        qml.IsingZZ(phi=-2.0 * alpha, wires=[pb, qb])

    def _apply_jastrow_bin(self, phi: float, bin_def: Dict) -> None:
        # Approximate (n_p-1)(n_q-1) with same-spin ZZ terms on alpha and beta
        for (p, q) in bin_def["pairs"]:
            pa, qa = self._alpha_wire(p), self._alpha_wire(q)
            pb, qb = self._beta_wire(p), self._beta_wire(q)
            qml.IsingZZ(phi=2.0 * phi, wires=[pa, qa])
            qml.IsingZZ(phi=2.0 * phi, wires=[pb, qb])

    def _apply_on_site_block(self, eta: float, block: List[int]) -> None:
        # U_on per orbital: exp(-i eta n_{pα} n_{pβ}) = ControlledPhaseShift(-eta)
        for p in block:
            pa, pb = self._alpha_wire(p), self._beta_wire(p)
            qml.ControlledPhaseShift(phi=-eta, wires=[pa, pb])

    def _hf_prep(self) -> None:
        # Prepare Hartree-Fock Slater determinant in spin-orbital occupation basis (interleaved spins)
        occ = np.zeros(self.n_qubits, dtype=int)
        for w in range(min(self.n_elec, self.n_qubits)):
            occ[w] = 1
        qml.BasisStatePreparation(basis_state=occ, wires=list(range(self.n_qubits)))

    # ---------------------------
    # Circuit definition
    # ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit. The 'params' vector is consumed in a fixed order:
        [ XY_L1(nn_edges), Pair_L1(nn_edges), U_on(blocks), Jastrow_L1(bins),
          OV_dyad(tied (d,bin)), XY_L2(extra), Pair_L2(extra), Jastrow_L2(bins) ]
        """
        # HF reference
        self._hf_prep()

        idx = 0
        # Layer-1: Strict echoed NN spin-adapted XY rotations (untied per edge)
        # two-color schedule (color0 then color1)
        for (p, q) in self.nn_color0:
            theta = params[idx]
            idx += 1
            self._zz_echo(p, q, self.alpha1)
            qml.OrbitalRotation(phi=theta, wires=self._orbital_wires(p, q))
            self._zz_echo_dag(p, q, self.alpha1)
        for (p, q) in self.nn_color1:
            theta = params[idx]
            idx += 1
            self._zz_echo(p, q, self.alpha1)
            qml.OrbitalRotation(phi=theta, wires=self._orbital_wires(p, q))
            self._zz_echo_dag(p, q, self.alpha1)

        # Layer-1: Untied NN pair-ring (double-excitation) per edge
        for (p, q) in self.nn_edges:
            varphi = params[idx]
            idx += 1
            # spin-adapted pair transfer between spatial orbitals p and q
            qml.FermionicDoubleExcitation(weight=varphi, wires1=[self._alpha_wire(p), self._beta_wire(p)], wires2=[self._alpha_wire(q), self._beta_wire(q)])

        # U_on: on-site interaction, tied per block
        for blk in self.blocks:
            eta = params[idx]
            idx += 1
            self._apply_on_site_block(eta=eta, block=blk)

        # Jastrow Layer-1: sparse block-aware bins
        for b in range(self.n_jastrow_L1):
            phi = params[idx]
            idx += 1
            self._apply_jastrow_bin(phi=phi, bin_def=self.jastrow_bins_L1[b])

        # OV dyad: spin-adapted orbital rotations tied by (d, bin)
        # Build quick access for OV parameters ordered by (d ascending, bin_order)
        # ov_param_map stores local index; offset into global params is current idx base
        ov_offset = idx
        for (i, a, d_idx, bin_local) in self.ov_pairs:
            # local param position for this (d, bin)
            local_pos = bin_local + d_idx * max(1, len(self.ov_bin_labels))
            theta_ov = params[ov_offset + local_pos]
            qml.OrbitalRotation(phi=theta_ov, wires=self._orbital_wires(i, a))
        idx += self.n_ov

        # Layer-2: screened extra XY edges
        for (p, q) in self.extra_xy_edges_L2:
            theta2 = params[idx]
            idx += 1
            self._zz_echo(p, q, self.alpha1)
            qml.OrbitalRotation(phi=theta2, wires=self._orbital_wires(p, q))
            self._zz_echo_dag(p, q, self.alpha1)

        # Layer-2: screened extra pair-ring edges
        for (p, q) in self.extra_pair_edges_L2:
            varphi2 = params[idx]
            idx += 1
            qml.FermionicDoubleExcitation(weight=varphi2, wires1=[self._alpha_wire(p), self._beta_wire(p)], wires2=[self._alpha_wire(q), self._beta_wire(q)])

        # Jastrow Layer-2 (if any)
        for b in range(self.n_jastrow_L2):
            phi2 = params[idx]
            idx += 1
            self._apply_jastrow_bin(phi=phi2, bin_def=self.jastrow_bins_L2[b])

        # No measurements here
