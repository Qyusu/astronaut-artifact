from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class ITSMJSiTripFAnsatz(BaseVQEAnsatz):
    """Irrep-Tree + Staggered Micro-Jastrow Ring + Split Sparse Mixer with Interleaved Triangles + Per-Pair pFSWAP (Refined v2).

    Number- and spin-conserving ansatz with O(N) parameters per layer and linear-depth brickwork.

    Args:
        device (BaseDevice): Device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        layers (int): Number of layers L. Default 3.
        spin_interleaved (bool): Assume interleaved spin-orbital ordering [a0,b0,a1,b1,...]. Default True.
        rho_m (Optional[float]): Mixer density per occupied (fraction of virtuals). If None, auto.
        r_max (int): Max ownership count per virtual in greedy selections. Default 2.
        use_hf_basis_state (bool): Prepare HF determinant via BasisState. Default True.
        use_tree (bool): Enable orbital-relaxation tree (spin-tied orbital rotations). Default True.
        include_dephaser (bool): Include per-layer small RZ commutation breaker (trainable). Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        spin_interleaved: bool = True,
        rho_m: Optional[float] = None,
        r_max: int = 2,
        use_hf_basis_state: bool = True,
        use_tree: bool = True,
        include_dephaser: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed methods only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            n_act_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_act_e = 0
        if n_act_e > 0:
            self.n_electrons: int = n_act_e
        else:
            self.n_electrons = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.spin_interleaved: bool = bool(spin_interleaved)
        self.r_max: int = max(1, int(r_max))
        self.use_hf_basis_state: bool = bool(use_hf_basis_state)
        self.use_tree: bool = bool(use_tree)
        self.include_dephaser: bool = bool(include_dephaser)

        # Spatial orbitals if interleaved spin ordering
        if self.spin_interleaved:
            self.n_spatial: int = max(1, self.n_qubits // 2)
        else:
            self.n_spatial = self.n_qubits

        # Default mixer density
        if rho_m is None:
            n_orb = max(2, self.n_spatial)
            auto = 0.4 + 0.1 * math.log2(max(2.0, n_orb / 10.0))
            self.rho_m: float = float(max(0.25, min(0.75, auto)))
        else:
            self.rho_m = float(max(0.05, min(0.95, rho_m)))

        # Spin-resolved wire lists
        if self.spin_interleaved:
            alpha_wires = [2 * s for s in range(self.n_spatial) if 2 * s < self.n_qubits]
            beta_wires = [2 * s + 1 for s in range(self.n_spatial) if 2 * s + 1 < self.n_qubits]
        else:
            half = self.n_qubits // 2
            alpha_wires = list(range(0, half))
            beta_wires = list(range(half, self.n_qubits))

        # Electron counts per spin (closed/open shell safe best-effort)
        n_alpha = (self.n_electrons + 1) // 2
        n_beta = self.n_electrons - n_alpha
        self.occ_alpha = alpha_wires[: min(n_alpha, len(alpha_wires))]
        self.vir_alpha = alpha_wires[min(n_alpha, len(alpha_wires)) :]
        self.occ_beta = beta_wires[: min(n_beta, len(beta_wires))]
        self.vir_beta = beta_wires[min(n_beta, len(beta_wires)) :]

        # Global schedules/patterns
        self.tree_edges_spatial: List[Tuple[int, int]] = (
            self._build_tree_edges_spatial() if self.use_tree else []
        )
        self.ring_pairs_all: List[Tuple[int, int]] = self._build_ring_pairs()
        self.pfswap_even_pairs, self.pfswap_odd_pairs = self._build_pfswap_pairs()
        self.dephaser_pattern: List[int] = [1 if (w % 2 == 0) else -1 for w in range(self.n_qubits)]

        # Per-layer schedules and parameter counting
        self.layer_schedules: List[Dict[str, List]] = []
        total_params = 0
        for l in range(self.layers):
            info: Dict[str, List] = {}

            # Tree (one angle per spatial edge)
            info["tree_edges_spatial"] = self.tree_edges_spatial
            n_tree = len(self.tree_edges_spatial)

            # Backbone disjoint matching per spin (layer-shifted)
            bb_a = self._build_backbone_pairs(self.occ_alpha, self.vir_alpha, layer=l)
            bb_b = self._build_backbone_pairs(self.occ_beta, self.vir_beta, layer=l)
            info["backbone_alpha"] = bb_a
            info["backbone_beta"] = bb_b
            n_backbone = len(bb_a) + len(bb_b)

            # Jastrow ring (staggered): per-edge parameter
            info["ring_pairs_all"] = self.ring_pairs_all
            n_jastrow = len(self.ring_pairs_all)

            # Split sparse mixer (A then B): per selected edge parameter
            mix_a, _ = self._build_mixer_pairs(self.occ_alpha, self.vir_alpha, layer=l)
            mix_b, _ = self._build_mixer_pairs(self.occ_beta, self.vir_beta, layer=l)
            all_mix = mix_a + mix_b
            # Split into two colors by index parity
            mix_A = [p for k, p in enumerate(all_mix) if (k % 2 == 0)]
            mix_B = [p for k, p in enumerate(all_mix) if (k % 2 == 1)]
            info["mixer_A"] = mix_A
            info["mixer_B"] = mix_B
            n_mixer = len(mix_A) + len(mix_B)

            # Interleaved triangles: per occupied choose 2 virtuals; 3 angles per triangle
            tri_a = self._build_triangle_triples(self.occ_alpha, self.vir_alpha, layer=l)
            tri_b = self._build_triangle_triples(self.occ_beta, self.vir_beta, layer=l)
            info["triangles_alpha"] = tri_a
            info["triangles_beta"] = tri_b
            n_tri = 3 * (len(tri_a) + len(tri_b))

            # pFSWAP two brickwork blocks: independent angles per pair
            info["pfswap_even"] = self.pfswap_even_pairs
            info["pfswap_odd"] = self.pfswap_odd_pairs
            n_pfs = len(self.pfswap_even_pairs) + len(self.pfswap_odd_pairs)

            # Per-layer dephaser (one scalar, applied staggered across wires)
            info["use_dephaser"] = self.include_dephaser
            n_deph = 1 if self.include_dephaser and self.n_qubits > 0 else 0

            layer_params = n_tree + n_backbone + n_jastrow + n_mixer + n_tri + n_pfs + n_deph
            total_params += layer_params
            self.layer_schedules.append(info)

        self.n_params = int(total_params)

    def _build_tree_edges_spatial(self) -> List[Tuple[int, int]]:
        if self.n_spatial <= 1:
            return []
        # Linear chain spanning tree over spatial orbitals
        return [(s, s + 1) for s in range(self.n_spatial - 1)]

    def _build_backbone_pairs(
        self, occ_list: List[int], vir_list: List[int], layer: int
    ) -> List[Tuple[int, int]]:
        if not occ_list or not vir_list:
            return []
        m = min(len(occ_list), len(vir_list))
        # Layer-dependent offset to generate disjoint-like schedules
        off = layer % max(1, len(occ_list))
        return [(occ_list[(k + off) % len(occ_list)], vir_list[k]) for k in range(m)]

    def _k_per_occ(self, nvir: int) -> int:
        if nvir <= 0:
            return 0
        k = int(round(self.rho_m * float(nvir)))
        return max(1, min(nvir, k))

    def _build_mixer_pairs(
        self, occ_list: List[int], vir_list: List[int], layer: int
    ) -> Tuple[List[Tuple[int, int]], int]:
        if not occ_list or not vir_list:
            return [], 0
        nvir = len(vir_list)
        kpo = self._k_per_occ(nvir)
        usage = {v: 0 for v in vir_list}
        pairs: List[Tuple[int, int]] = []
        stride = 1 + (layer % max(1, nvir))
        for j, occ in enumerate(occ_list):
            start = (j + layer) % nvir
            chosen = 0
            for t in range(nvir):
                v = vir_list[(start + t * stride) % nvir]
                if usage[v] < self.r_max:
                    pairs.append((occ, v))
                    usage[v] += 1
                    chosen += 1
                    if chosen >= kpo:
                        break
        return pairs, kpo

    def _build_triangle_triples(
        self, occ_list: List[int], vir_list: List[int], layer: int
    ) -> List[Tuple[int, int, int]]:
        triples: List[Tuple[int, int, int]] = []
        if not occ_list or len(vir_list) < 2:
            return triples
        usage = {v: 0 for v in vir_list}
        nvir = len(vir_list)
        stride = 2 + (layer % max(1, nvir))
        for j, occ in enumerate(occ_list):
            start = (j + 2 * layer) % nvir
            a1 = None
            a2 = None
            for t in range(nvir):
                v = vir_list[(start + t * stride) % nvir]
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
        return [(w, (w + 1) % self.n_qubits) for w in range(self.n_qubits)]

    def _build_pfswap_pairs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even_pairs = [(2 * k, 2 * k + 1) for k in range(self.n_qubits // 2)]
        odd_pairs = [(2 * k + 1, 2 * k + 2) for k in range((self.n_qubits - 1) // 2)]
        return even_pairs, odd_pairs

    def _hf_bitstring(self) -> List[int]:
        ones = set(self.occ_alpha + self.occ_beta)
        return [1 if w in ones else 0 for w in range(self.n_qubits)]

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IT-SMJ-SiTri-pF ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note: Do not reassign or modify 'params'. Access by index only.
        """
        p_idx = 0

        # Prepare HF determinant (parameter-free)
        if self.use_hf_basis_state and self.n_qubits > 0:
            hf_state = qml.numpy.array(self._hf_bitstring(), dtype=int)
            qml.BasisState(state=hf_state, wires=range(self.n_qubits))

        # Layers
        for l in range(self.layers):
            info = self.layer_schedules[l]

            # U_tree: spin-tied orbital rotations on spatial tree
            for (s, t) in info["tree_edges_spatial"]:
                ang = params[p_idx]
                p_idx += 1
                if self.spin_interleaved and (2 * t + 1 < self.n_qubits):
                    qml.OrbitalRotation(phi=ang, wires=[2 * s, 2 * s + 1, 2 * t, 2 * t + 1])
                else:
                    a_s = 2 * s if 2 * s < self.n_qubits else None
                    a_t = 2 * t if 2 * t < self.n_qubits else None
                    b_s = 2 * s + 1 if 2 * s + 1 < self.n_qubits else None
                    b_t = 2 * t + 1 if 2 * t + 1 < self.n_qubits else None
                    if a_s is not None and a_t is not None:
                        qml.SingleExcitation(phi=ang, wires=[a_s, a_t])
                    if b_s is not None and b_t is not None:
                        qml.SingleExcitation(phi=ang, wires=[b_s, b_t])

            # Backbone singles (spin-separated)
            for (i, a) in info["backbone_alpha"]:
                th = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=th, wires=[i, a])
            for (i, a) in info["backbone_beta"]:
                th = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=th, wires=[i, a])

            # Staggered Micro-Jastrow ring: per-edge parameter; implement exp[-i ζ/4 (ZpZq - Zp - Zq)]
            for e_idx, (p, q) in enumerate(info["ring_pairs_all"]):
                zeta = params[p_idx]
                p_idx += 1
                sign = 1.0 if (e_idx % 2 == 0) else -1.0
                z_eff = sign * zeta
                qml.IsingZZ(phi=z_eff / 2.0, wires=[p, q])
                qml.RZ(phi=-z_eff / 2.0, wires=p)
                qml.RZ(phi=-z_eff / 2.0, wires=q)

            # Optional tiny dephaser (trainable): one scalar per layer, applied staggered across wires
            if info.get("use_dephaser", False) and self.n_qubits > 0:
                phi_d = params[p_idx]
                p_idx += 1
                for w, sgn in enumerate(self.dephaser_pattern):
                    qml.RZ(phi=sgn * phi_d, wires=w)

            # Split sparse mixer A
            for (i, a) in info["mixer_A"]:
                phi = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=phi, wires=[i, a])

            # Interleaved triangles (per occupied, 3 XY-like edges)
            for (i, a1, a2) in info["triangles_alpha"]:
                a = params[p_idx]
                b = params[p_idx + 1]
                c = params[p_idx + 2]
                p_idx += 3
                qml.SingleExcitation(phi=a, wires=[i, a1])
                qml.SingleExcitation(phi=b, wires=[a1, a2])
                qml.SingleExcitation(phi=c, wires=[i, a2])
            for (i, a1, a2) in info["triangles_beta"]:
                a = params[p_idx]
                b = params[p_idx + 1]
                c = params[p_idx + 2]
                p_idx += 3
                qml.SingleExcitation(phi=a, wires=[i, a1])
                qml.SingleExcitation(phi=b, wires=[a1, a2])
                qml.SingleExcitation(phi=c, wires=[i, a2])

            # Split sparse mixer B
            for (i, a) in info["mixer_B"]:
                phi = params[p_idx]
                p_idx += 1
                qml.SingleExcitation(phi=phi, wires=[i, a])

            # pFSWAP two brickwork blocks
            for (u, v) in info["pfswap_even"]:
                eta = params[p_idx]
                p_idx += 1
                qml.FermionicSWAP(phi=eta, wires=[u, v])
            for (u, v) in info["pfswap_odd"]:
                eta = params[p_idx]
                p_idx += 1
                qml.FermionicSWAP(phi=eta, wires=[u, v])

        return
