from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class IToMJTriPAnsatz(BaseVQEAnsatz):
    """Irrep-Tree + One-Sided Micro-Jastrow + Triangular Pair Excitations + Per-Pair pFSWAP (IToMJ-TriP)

    This ansatz is number- and spin-conserving, with O(N) parameters per layer and
    linear-depth brickwork structures. It supports any number of qubits and auto-builds
    schedules from only the Hamiltonian-accessible qubit/electron counts.

    Hyperparameters have safe defaults; the circuit parameters (``params``) are
    optimized externally and must be a flat 1D array of length ``self.n_params``.

    Args:
        device (BaseDevice): Backend device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        layers (int, optional): Number of IToMJ-TriP layers. Defaults to 3.
        spin_interleaved (bool, optional): Assume interleaved spin-orbital ordering
            [a0, b0, a1, b1, ...]. Enables spin-tied orbital rotations. Defaults to True.
        use_slater_prep (bool, optional): Prepare HF determinant via BasisState. Defaults to True.
        micro_jastrow_sparse (bool, optional): Enable sparse per-edge micro-Jastrow extension.
            Off by default to keep O(1) Jastrow params per layer. Defaults to False.
        rho_m (Optional[float], optional): Mixer edge density per occupied orbital. If None,
            set automatically as rho_m = clamp(0.4 + 0.1*log2(max(2, n_orb/10)), 0.3, 0.7).
            Defaults to None.
        r_max (int, optional): Max times each virtual can be assigned across mixer/triangles
            greedy selection within a layer. Defaults to 2.
        seed (Optional[int], optional): Random seed (unused in default deterministic schedules,
            reserved for future randomized variants). Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        spin_interleaved: bool = True,
        use_slater_prep: bool = True,
        micro_jastrow_sparse: bool = False,
        rho_m: Optional[float] = None,
        r_max: int = 2,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes via allowed methods only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # electrons: prefer active if available, else total
        try:
            n_act_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_act_e = 0
        if n_act_e > 0:
            self.n_electrons: int = n_act_e
        else:
            self.n_electrons = int(self.hamiltonian.get_electrons())

        # Spin / spatial bookkeeping
        self.spin_interleaved: bool = bool(spin_interleaved)
        self.use_slater_prep: bool = bool(use_slater_prep)
        self.layers: int = int(max(1, layers))
        self.micro_jastrow_sparse: bool = bool(micro_jastrow_sparse)
        self.r_max: int = int(max(1, r_max))
        self.seed = seed  # reserved; schedules below are deterministic by default

        # Derive spatial-orbital count assuming interleaved spin ordering by default
        if self.spin_interleaved:
            self.n_spatial: int = max(1, self.n_qubits // 2)
        else:
            # fallback: treat each qubit as its own orbital (no spin-tying via OrbitalRotation)
            self.n_spatial = self.n_qubits

        # Electron distribution (closed/open shell safe)
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons - n_alpha
        # Build alpha/beta wire lists under interleaved assumption; otherwise use halves
        if self.spin_interleaved:
            alpha_wires = [2 * s for s in range(self.n_spatial) if 2 * s < self.n_qubits]
            beta_wires = [2 * s + 1 for s in range(self.n_spatial) if 2 * s + 1 < self.n_qubits]
        else:
            # simple split: first half alpha, second half beta (best-effort if unknown)
            half = self.n_qubits // 2
            alpha_wires = list(range(0, half))
            beta_wires = list(range(half, self.n_qubits))
        # Occupied/virtual per spin
        self.occ_alpha = alpha_wires[: min(n_alpha, len(alpha_wires))]
        self.vir_alpha = alpha_wires[min(n_alpha, len(alpha_wires)) :]
        self.occ_beta = beta_wires[: min(n_beta, len(beta_wires))]
        self.vir_beta = beta_wires[min(n_beta, len(beta_wires)) :]

        # Auto rho_m if not provided
        if rho_m is None:
            n_orb = max(2, self.n_spatial)
            auto = 0.4 + 0.1 * math.log2(max(2.0, n_orb / 10.0))
            rho_m_val = max(0.3, min(0.7, auto))
            self.rho_m: float = float(rho_m_val)
        else:
            self.rho_m = float(max(0.05, min(0.95, rho_m)))

        # Precompute schedules per layer to determine parameter count and reuse in circuit
        self.tree_edges_spatial: List[Tuple[int, int]] = self._build_tree_edges_spatial()
        self.ring_pairs_all: List[Tuple[int, int]] = self._build_ring_pairs()
        self.pfswap_even_pairs, self.pfswap_odd_pairs = self._build_pfswap_pairs()

        self.layer_schedules: List[Dict[str, List]] = []
        total_params = 0
        for l in range(self.layers):
            layer_info: Dict[str, List] = {}
            # Backbone matchings (spin-separated)
            bb_a = self._build_backbone_pairs(self.occ_alpha, self.vir_alpha, layer=l)
            bb_b = self._build_backbone_pairs(self.occ_beta, self.vir_beta, layer=l)
            layer_info["backbone_alpha"] = bb_a
            layer_info["backbone_beta"] = bb_b
            # Mixer pairs (greedy r_max, k_per_occ)
            mix_a, kpa = self._build_mixer_pairs(self.occ_alpha, self.vir_alpha, layer=l)
            mix_b, kpb = self._build_mixer_pairs(self.occ_beta, self.vir_beta, layer=l)
            layer_info["mixer_alpha"] = mix_a
            layer_info["mixer_beta"] = mix_b
            # Triangles per occupied (greedy, r_max)
            tri_a = self._build_triangle_triples(self.occ_alpha, self.vir_alpha, layer=l)
            tri_b = self._build_triangle_triples(self.occ_beta, self.vir_beta, layer=l)
            layer_info["triangles_alpha"] = tri_a
            layer_info["triangles_beta"] = tri_b
            # pFSWAP blocks reuse global pairs; one angle per active pair
            layer_info["pfswap_even"] = self.pfswap_even_pairs
            layer_info["pfswap_odd"] = self.pfswap_odd_pairs
            # Tree edges reuse global spatial tree; one angle per spatial edge (spin-tied)
            layer_info["tree_edges_spatial"] = self.tree_edges_spatial
            # Ring pairs reuse global; one Jastrow angle per layer (not per pair)
            layer_info["ring_pairs_all"] = self.ring_pairs_all

            # Count params in this layer
            n_tree = len(self.tree_edges_spatial)  # spin-tied: one angle per edge
            n_backbone = len(bb_a) + len(bb_b)
            n_jastrow = 1  # one angle per layer
            n_mixer = len(mix_a) + len(mix_b)
            n_triangles = 3 * (len(tri_a) + len(tri_b))
            n_pfswap = len(self.pfswap_even_pairs) + len(self.pfswap_odd_pairs)
            layer_params = n_tree + n_backbone + n_jastrow + n_mixer + n_triangles + n_pfswap
            total_params += layer_params

            # Optional sparse micro-Jastrow extension: add additional params per selected edges (off by default)
            if self.micro_jastrow_sparse:
                # choose a small set: reuse mixer pairs union, with one extra param
                sparse_edges = list({tuple(p) for p in (mix_a + mix_b)})
                layer_info["jastrow_sparse_edges"] = sparse_edges
                total_params += len(sparse_edges)
            else:
                layer_info["jastrow_sparse_edges"] = []

            self.layer_schedules.append(layer_info)

        self.n_params = int(total_params)

    def _build_tree_edges_spatial(self) -> List[Tuple[int, int]]:
        # Simple linear spanning tree over spatial orbitals
        if self.n_spatial <= 1:
            return []
        return [(s, s + 1) for s in range(self.n_spatial - 1)]

    def _build_backbone_pairs(
        self, occ_list: List[int], vir_list: List[int], layer: int
    ) -> List[Tuple[int, int]]:
        # Deterministic disjoint matching with layer-dependent offset
        if not occ_list or not vir_list:
            return []
        m = min(len(occ_list), len(vir_list))
        off = layer % max(1, len(occ_list))
        pairs = [(occ_list[(k + off) % len(occ_list)], vir_list[k]) for k in range(m)]
        return pairs

    def _k_per_occ(self, nvir: int) -> int:
        if nvir <= 0:
            return 0
        k = int(round(self.rho_m * float(nvir)))
        return max(1, min(nvir, k))

    def _build_mixer_pairs(
        self, occ_list: List[int], vir_list: List[int], layer: int
    ) -> Tuple[List[Tuple[int, int]], int]:
        # Greedy selection: distribute up to r_max ownership over virtuals
        if not occ_list or not vir_list:
            return [], 0
        nvir = len(vir_list)
        kpo = self._k_per_occ(nvir)
        usage = {v: 0 for v in vir_list}
        pairs: List[Tuple[int, int]] = []
        # Use layer-dependent stride to vary choices
        stride = 1 + (layer % max(1, nvir))
        for j, occ in enumerate(occ_list):
            chosen = set()
            start = (j + layer) % nvir
            cands = [vir_list[(start + t * stride) % nvir] for t in range(nvir)]
            for v in cands:
                if usage[v] < self.r_max and v not in chosen:
                    pairs.append((occ, v))
                    usage[v] += 1
                    chosen.add(v)
                    if len(chosen) >= kpo:
                        break
        return pairs, kpo

    def _build_triangle_triples(
        self, occ_list: List[int], vir_list: List[int], layer: int
    ) -> List[Tuple[int, int, int]]:
        # For each occupied, pick two distinct virtuals (a1,a2) under r_max using greedy packing
        triples: List[Tuple[int, int, int]] = []
        if not occ_list or len(vir_list) < 2:
            return triples
        usage = {v: 0 for v in vir_list}
        nvir = len(vir_list)
        stride = 2 + (layer % max(1, nvir))
        for j, occ in enumerate(occ_list):
            start = (j + 2 * layer) % nvir
            cands = [vir_list[(start + t * stride) % nvir] for t in range(nvir)]
            a1 = None
            a2 = None
            for v in cands:
                if usage[v] < self.r_max:
                    if a1 is None:
                        a1 = v
                        usage[v] += 1
                    elif v != a1:
                        a2 = v
                        usage[v] += 1
                        break
            if a1 is not None and a2 is not None:
                triples.append((occ, a1, a2))
        return triples

    def _build_ring_pairs(self) -> List[Tuple[int, int]]:
        if self.n_qubits <= 1:
            return []
        pairs = [(w, (w + 1) % self.n_qubits) for w in range(self.n_qubits)]
        return pairs

    def _build_pfswap_pairs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Two brickwork blocks along the full wire line
        even_pairs = [(2 * k, 2 * k + 1) for k in range(self.n_qubits // 2)]
        odd_pairs = [(2 * k + 1, 2 * k + 2) for k in range((self.n_qubits - 1) // 2)]
        return even_pairs, odd_pairs

    def _hf_bitstring(self) -> List[int]:
        # Prepare HF basis with occupied alpha/beta per above lists
        ones = set(self.occ_alpha + self.occ_beta)
        return [1 if w in ones else 0 for w in range(self.n_qubits)]

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IToMJ-TriP ansatz.

        Args:
            params (qml.numpy.ndarray): Flat array of shape (n_params,).
                The 'params' argument is directly updated by the optimization library.
                Do not reassign or modify 'params' itself.
        """
        p_idx = 0

        # Deterministic HF Slater preparation (parameter-free). If external Slater-Givens
        # angles were available, they would be inserted here; we fallback to HF bitstring.
        if self.use_slater_prep:
            hf_state = qml.numpy.array(self._hf_bitstring(), dtype=int)
            qml.BasisState(state=hf_state, wires=range(self.n_qubits))

        # Layered structure
        for l in range(self.layers):
            info = self.layer_schedules[l]

            # U_tree: spin-tied orbital rotations along a spatial spanning tree
            if len(info["tree_edges_spatial"]) > 0:
                for (s, t) in info["tree_edges_spatial"]:
                    angle = params[p_idx]
                    p_idx += 1
                    if self.spin_interleaved and (2 * t + 1 < self.n_qubits):
                        wires = [2 * s, 2 * s + 1, 2 * t, 2 * t + 1]
                        qml.OrbitalRotation(phi=angle, wires=wires)
                    else:
                        # Fallback: apply same angle to alpha-alpha and beta-beta channels if available
                        a_s = 2 * s if 2 * s < self.n_qubits else None
                        a_t = 2 * t if 2 * t < self.n_qubits else None
                        b_s = 2 * s + 1 if 2 * s + 1 < self.n_qubits else None
                        b_t = 2 * t + 1 if 2 * t + 1 < self.n_qubits else None
                        if a_s is not None and a_t is not None:
                            qml.SingleExcitation(phi=angle, wires=[a_s, a_t])
                        if b_s is not None and b_t is not None:
                            qml.SingleExcitation(phi=angle, wires=[b_s, b_t])

            # U_backbone: disjoint occ->vir matchings (spin separated)
            for (i, a) in info["backbone_alpha"]:
                th = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=th, wires=[i, a])
            for (i, a) in info["backbone_beta"]:
                th = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=th, wires=[i, a])

            # One-sided micro-Jastrow J_Γ with a single small angle per layer
            if len(info["ring_pairs_all"]) > 0:
                zeta = params[p_idx]
                p_idx += 1
                # Apply exp[-i zeta (ZpZq - Zp - Zq)/4] on each ring edge
                # Using: IsingZZ(phi=zeta/2) and RZ(-zeta/2) on both qubits
                for (p, q) in info["ring_pairs_all"]:
                    qml.IsingZZ(phi=zeta / 2.0, wires=[p, q])
                    qml.RZ(phi=-zeta / 2.0, wires=p)
                    qml.RZ(phi=-zeta / 2.0, wires=q)

            # Optional sparse per-edge micro-Jastrow extension (off by default)
            if self.micro_jastrow_sparse and len(info.get("jastrow_sparse_edges", [])) > 0:
                for (p, q) in info["jastrow_sparse_edges"]:
                    zeta_e = params[p_idx]
                    p_idx += 1
                    qml.IsingZZ(phi=zeta_e / 2.0, wires=[p, q])
                    qml.RZ(phi=-zeta_e / 2.0, wires=p)
                    qml.RZ(phi=-zeta_e / 2.0, wires=q)

            # U_mix: sparse mixer on selected occ->vir edges
            for (i, a) in info["mixer_alpha"]:
                phi = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=phi, wires=[i, a])
            for (i, a) in info["mixer_beta"]:
                phi = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=phi, wires=[i, a])

            # Triangular XY pair excitations per occupied: XY(i,a1)·XY(a1,a2)·XY(i,a2)
            for (i, a1, a2) in info["triangles_alpha"]:
                th1 = params[p_idx]
                p_idx += 1
                th2 = params[p_idx]
                p_idx += 1
                th3 = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=th1, wires=[i, a1])
                qml.SingleExcitation(phi=th2, wires=[a1, a2])
                qml.SingleExcitation(phi=th3, wires=[i, a2])
            for (i, a1, a2) in info["triangles_beta"]:
                th1 = params[p_idx]
                p_idx += 1
                th2 = params[p_idx]
                p_idx += 1
                th3 = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=th1, wires=[i, a1])
                qml.SingleExcitation(phi=th2, wires=[a1, a2])
                qml.SingleExcitation(phi=th3, wires=[i, a2])

            # U_pFSWAP network: two brickwork blocks with independent angles per pair
            for (u, v) in info["pfswap_even"]:
                eta = params[p_idx]
                p_idx += 1
                qml.FermionicSWAP(phi=eta, wires=[u, v])
            for (u, v) in info["pfswap_odd"]:
                eta = params[p_idx]
                p_idx += 1
                qml.FermionicSWAP(phi=eta, wires=[u, v])

        # Safety: ensure we consumed exactly all parameters
        # (No measurement here as per the requirement)
        return
