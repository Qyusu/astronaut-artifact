from typing import Dict, List, Optional, Tuple, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class IWJAGEAnsatz(BaseVQEAnsatz):
    """Integral-Weighted Jastrow–Givens Exchange (IW-JAGE) Ansatz.

    This ansatz prepares an HF reference and applies L layers of:
      - Particle-conserving SingleExcitation (Givens/XY) rotations within each spin sector
      - Jastrow-type IsingZZ pair phases
      - Local RZ phases (parameter tying optional)

    Hyperparameters include sparsity/degree control and parameter tying. By default, edges
    are selected via a distance-based heuristic to emulate integral-weighting when integrals
    are unavailable. The construction preserves particle number and S_z.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        L (int, optional): Number of layers. Defaults to 2.
        avg_degree (int, optional): Target average degree for pair selections. Defaults to 10.
        tie_mode_xy (str, optional): Parameter tying for XY: {'none','by-distance','bins'}. Defaults to 'bins'.
        tie_mode_zz (str, optional): Parameter tying for ZZ: {'none','by-distance','bins'}. Defaults to 'bins'.
        n_bins_xy (int, optional): Number of bins for XY if tie_mode_xy='bins'. Defaults to 3.
        n_bins_zz (int, optional): Number of bins for ZZ if tie_mode_zz='bins'. Defaults to 4.
        tie_phi_mode (str, optional): Local RZ tying: {'none','by-spin'}. Defaults to 'by-spin'.
        include_local_rz (bool, optional): Include local RZ phases. Defaults to True.
        spin_order (str, optional): Spin-wire ordering: {'interleaved','block'}. Defaults to 'interleaved'.
        tau_xy (float, optional): Relative threshold [0,1] to prune XY edges by weight. Defaults to 0.0.
        tau_zz (float, optional): Relative threshold [0,1] to prune ZZ edges by weight. Defaults to 0.0.
        xy_top_k (Optional[int], optional): Max virtual partners per occupied (per spin). If None, set
            from avg_degree as max(1, avg_degree//2). Defaults to None.
        zz_range (Optional[int], optional): Max distance for ZZ pairs. If None, set from avg_degree as
            max(1, ceil(avg_degree/2)). Defaults to None.
        edge_weights_xy (Optional[Dict[Tuple[int,int,str], float]], optional): Optional external weights for
            XY edges keyed by (occ_wire, virt_wire, spin in {'alpha','beta'}). Defaults to None.
        edge_weights_zz (Optional[Dict[Tuple[int,int], float]], optional): Optional external weights for
            ZZ pairs keyed by (p,q) with p<q. Defaults to None.

    Example:
        ansatz = IWJAGEAnsatz(device, hamiltonian)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        avg_degree: int = 10,
        tie_mode_xy: str = "bins",
        tie_mode_zz: str = "bins",
        n_bins_xy: int = 3,
        n_bins_zz: int = 4,
        tie_phi_mode: str = "by-spin",
        include_local_rz: bool = True,
        spin_order: str = "interleaved",
        tau_xy: float = 0.0,
        tau_zz: float = 0.0,
        xy_top_k: Optional[int] = None,
        zz_range: Optional[int] = None,
        edge_weights_xy: Optional[Dict[Tuple[int, int, str], float]] = None,
        edge_weights_zz: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Store hyperparameters
        self.L = max(1, int(L))
        self.avg_degree = max(1, int(avg_degree))
        self.tie_mode_xy = tie_mode_xy if tie_mode_xy in {"none", "by-distance", "bins"} else "bins"
        self.tie_mode_zz = tie_mode_zz if tie_mode_zz in {"none", "by-distance", "bins"} else "bins"
        self.n_bins_xy = max(1, int(n_bins_xy))
        self.n_bins_zz = max(1, int(n_bins_zz))
        self.tie_phi_mode = tie_phi_mode if tie_phi_mode in {"none", "by-spin"} else "by-spin"
        self.include_local_rz = bool(include_local_rz)
        self.spin_order = spin_order if spin_order in {"interleaved", "block"} else "interleaved"
        self.tau_xy = max(0.0, min(1.0, float(tau_xy)))
        self.tau_zz = max(0.0, min(1.0, float(tau_zz)))
        self.xy_top_k = xy_top_k  # may be None
        self.zz_range = zz_range  # may be None
        self.edge_weights_xy = edge_weights_xy
        self.edge_weights_zz = edge_weights_zz

        # Determine electron count and spin partition (closed-shell by default; robust to odd electrons)
        ne_active = self._safe_int(self.hamiltonian.get_active_electrons())
        ne_total = self._safe_int(self.hamiltonian.get_electrons())
        ne = ne_active if ne_active > 0 else ne_total
        self.n_alpha = math.ceil(ne / 2)
        self.n_beta = math.floor(ne / 2)

        # Build spin wire lists based on ordering
        self.alpha_wires, self.beta_wires = self._build_spin_wires(self.n_qubits, self.spin_order)
        # Clamp to available wires in each spin sector
        self.n_alpha = min(self.n_alpha, len(self.alpha_wires))
        self.n_beta = min(self.n_beta, len(self.beta_wires))

        # HF reference occupancy (first n_alpha/beta in each spin sector)
        self.occ_alpha = self.alpha_wires[: self.n_alpha]
        self.virt_alpha = self.alpha_wires[self.n_alpha :]
        self.occ_beta = self.beta_wires[: self.n_beta]
        self.virt_beta = self.beta_wires[self.n_beta :]

        # Precompute XY edges and ZZ pairs
        self.xy_edges: List[Tuple[int, int, str]] = self._build_xy_edges()
        self.zz_pairs: List[Tuple[int, int]] = self._build_zz_pairs()

        # Build parameter groupings and index maps for each layer
        self.xy_edge_to_param_idx_per_layer: List[Dict[Tuple[int, int, str], int]] = []
        self.zz_pair_to_param_idx_per_layer: List[Dict[Tuple[int, int], int]] = []
        self.phi_wire_to_param_idx_per_layer: List[List[int]] = []

        param_counter = 0
        # Precompute distance lists for binning
        xy_dists = self._edge_distances_xy(self.xy_edges)
        zz_dists = self._pair_distances(self.zz_pairs)

        # Prepare bin edges if needed
        xy_bins = self._make_bins(xy_dists, self.n_bins_xy) if self.tie_mode_xy == "bins" and len(xy_dists) > 0 else None
        zz_bins = self._make_bins(zz_dists, self.n_bins_zz) if self.tie_mode_zz == "bins" and len(zz_dists) > 0 else None

        for _ in range(self.L):
            # XY parameter tying/grouping
            xy_group_map: Dict[Tuple, int] = {}
            edge_to_param: Dict[Tuple[int, int, str], int] = {}
            for e in self.xy_edges:
                d = self._xy_distance(e)
                key: Tuple
                if self.tie_mode_xy == "none":
                    key = ("edge", e[2], e[0], e[1])
                elif self.tie_mode_xy == "by-distance":
                    key = ("d", e[2], int(d))
                else:  # bins
                    b = self._assign_bin(d, xy_bins) if xy_bins is not None else 0
                    key = ("bin", e[2], int(b))
                if key not in xy_group_map:
                    xy_group_map[key] = param_counter
                    param_counter += 1
                edge_to_param[e] = xy_group_map[key]
            self.xy_edge_to_param_idx_per_layer.append(edge_to_param)

            # ZZ parameter tying/grouping
            zz_group_map: Dict[Tuple, int] = {}
            pair_to_param: Dict[Tuple[int, int], int] = {}
            for p, q in self.zz_pairs:
                d = abs(q - p)
                key: Tuple
                if self.tie_mode_zz == "none":
                    key = ("pair", p, q)
                elif self.tie_mode_zz == "by-distance":
                    key = ("d", int(d))
                else:  # bins
                    b = self._assign_bin(d, zz_bins) if zz_bins is not None else 0
                    key = ("bin", int(b))
                if key not in zz_group_map:
                    zz_group_map[key] = param_counter
                    param_counter += 1
                pair_to_param[(p, q)] = zz_group_map[key]
            self.zz_pair_to_param_idx_per_layer.append(pair_to_param)

            # Local RZ parameter mapping per wire
            wire_to_param: List[int] = [0] * self.n_qubits
            if self.include_local_rz:
                if self.tie_phi_mode == "by-spin":
                    phi_alpha_idx = param_counter
                    param_counter += 1
                    phi_beta_idx = param_counter
                    param_counter += 1
                    for w in self.alpha_wires:
                        wire_to_param[w] = phi_alpha_idx
                    for w in self.beta_wires:
                        wire_to_param[w] = phi_beta_idx
                else:  # none => per-wire
                    for w in range(self.n_qubits):
                        wire_to_param[w] = param_counter
                        param_counter += 1
            self.phi_wire_to_param_idx_per_layer.append(wire_to_param)

        self.n_params = param_counter

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IW-JAGE ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare Hartree–Fock reference state in JW mapping
        for w in self.occ_alpha:
            qml.PauliX(wires=w)
        for w in self.occ_beta:
            qml.PauliX(wires=w)

        # Apply layers
        for layer in range(self.L):
            # XY/Givens (particle-conserving) within spin sectors
            edge_to_param = self.xy_edge_to_param_idx_per_layer[layer]
            for (i, a, _s) in self.xy_edges:
                idx = edge_to_param[(i, a, _s)]
                qml.SingleExcitation(phi=params[idx], wires=[i, a])

            # Jastrow ZZ correlators
            pair_to_param = self.zz_pair_to_param_idx_per_layer[layer]
            for (p, q) in self.zz_pairs:
                idx = pair_to_param[(p, q)]
                qml.IsingZZ(phi=params[idx], wires=[p, q])

            # Local RZ phases (optional)
            if self.include_local_rz:
                wire_to_param = self.phi_wire_to_param_idx_per_layer[layer]
                for w in range(self.n_qubits):
                    idx = wire_to_param[w]
                    if idx != 0 or self.tie_phi_mode == "none":
                        qml.RZ(phi=params[idx], wires=w)
                    else:
                        # tie_phi_mode == 'by-spin' with potential index 0 for uninitialized mapping
                        qml.RZ(phi=params[idx], wires=w)

    # ---------------------- Helpers ----------------------
    @staticmethod
    def _safe_int(x: Optional[int]) -> int:
        try:
            return int(x) if x is not None else 0
        except Exception:
            return 0

    @staticmethod
    def _build_spin_wires(n_qubits: int, spin_order: str) -> Tuple[List[int], List[int]]:
        if spin_order == "block":
            half = n_qubits // 2
            alpha = list(range(0, half))
            beta = list(range(half, n_qubits))
        else:  # interleaved: even -> alpha, odd -> beta
            alpha = [w for w in range(n_qubits) if w % 2 == 0]
            beta = [w for w in range(n_qubits) if w % 2 == 1]
        return alpha, beta

    def _pos_maps(self) -> Tuple[Dict[int, int], Dict[int, int]]:
        pos_alpha = {w: i for i, w in enumerate(self.alpha_wires)}
        pos_beta = {w: i for i, w in enumerate(self.beta_wires)}
        return pos_alpha, pos_beta

    def _xy_weight(self, i: int, a: int, spin: str) -> float:
        # External weight override (if provided)
        if self.edge_weights_xy is not None:
            val = self.edge_weights_xy.get((i, a, spin))
            if val is not None:
                return float(val)
        pos_alpha, pos_beta = self._pos_maps()
        if spin == "alpha":
            d = abs(pos_alpha[a] - pos_alpha[i])
        else:
            d = abs(pos_beta[a] - pos_beta[i])
        # Distance-based heuristic (larger => stronger). Favor near excitations
        return 1.0 / (1.0 + float(d))

    def _xy_distance(self, e: Tuple[int, int, str]) -> int:
        i, a, s = e
        pos_alpha, pos_beta = self._pos_maps()
        if s == "alpha":
            return abs(pos_alpha[a] - pos_alpha[i])
        return abs(pos_beta[a] - pos_beta[i])

    def _build_xy_edges(self) -> List[Tuple[int, int, str]]:
        edges: List[Tuple[int, int, str]] = []
        # Default selection sizes
        top_k = self.xy_top_k
        if top_k is None:
            top_k = max(1, self.avg_degree // 2)
        # Alpha sector
        if len(self.virt_alpha) > 0:
            for i in self.occ_alpha:
                cands = [(self._xy_weight(i, a, "alpha"), (i, a, "alpha")) for a in self.virt_alpha]
                if len(cands) == 0:
                    continue
                maxw = max(w for w, _ in cands)
                # Threshold by relative weight
                cands = [(w, e) for (w, e) in cands if w >= self.tau_xy * maxw]
                # Select top-k by weight
                cands.sort(key=lambda t: t[0], reverse=True)
                for _w, e in cands[: min(top_k, len(cands))]:
                    edges.append(e)
        # Beta sector
        if len(self.virt_beta) > 0:
            for i in self.occ_beta:
                cands = [(self._xy_weight(i, a, "beta"), (i, a, "beta")) for a in self.virt_beta]
                if len(cands) == 0:
                    continue
                maxw = max(w for w, _ in cands)
                cands = [(w, e) for (w, e) in cands if w >= self.tau_xy * maxw]
                cands.sort(key=lambda t: t[0], reverse=True)
                for _w, e in cands[: min(top_k, len(cands))]:
                    edges.append(e)
        return edges

    def _zz_weight(self, p: int, q: int) -> float:
        if self.edge_weights_zz is not None:
            key = (min(p, q), max(p, q))
            val = self.edge_weights_zz.get(key)
            if val is not None:
                return float(val)
        d = abs(q - p)
        return 1.0 / (1.0 + float(d))

    def _build_zz_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_qubits < 2:
            return pairs
        r = self.zz_range
        if r is None:
            r = max(1, math.ceil(self.avg_degree / 2))
        cands: List[Tuple[float, Tuple[int, int]]] = []
        for p in range(self.n_qubits):
            for d in range(1, r + 1):
                q = p + d
                if q < self.n_qubits:
                    w = self._zz_weight(p, q)
                    cands.append((w, (p, q)))
        if len(cands) == 0:
            return pairs
        maxw = max(w for w, _ in cands)
        thr = self.tau_zz * maxw
        for w, pair in cands:
            if w >= thr:
                pairs.append(pair)
        # Deduplicate if any (should be unique already)
        pairs = sorted(set((min(p, q), max(p, q)) for (p, q) in pairs))
        return pairs

    @staticmethod
    def _make_bins(values: List[int], n_bins: int) -> List[float]:
        if len(values) == 0:
            return []
        uniq = sorted(set(values))
        if len(uniq) <= n_bins:
            # Use unique values themselves as split points (inclusive upper bounds)
            return [float(u) for u in uniq]
        qs = np.linspace(0.0, 1.0, num=n_bins + 1)[1:]  # exclude 0.0
        bins = list(np.quantile(values, qs))
        # Ensure monotonic and unique bin edges
        cleaned: List[float] = []
        last = None
        for b in bins:
            fb = float(b)
            if last is None or fb > last:
                cleaned.append(fb)
                last = fb
        if len(cleaned) == 0:
            cleaned = [float(max(values))]
        return cleaned

    @staticmethod
    def _assign_bin(val: int, bins: Optional[List[float]]) -> int:
        if bins is None or len(bins) == 0:
            return 0
        for k, edge in enumerate(bins):
            if float(val) <= float(edge):
                return k
        return len(bins) - 1

    def _edge_distances_xy(self, edges: List[Tuple[int, int, str]]) -> List[int]:
        return [self._xy_distance(e) for e in edges]

    @staticmethod
    def _pair_distances(pairs: List[Tuple[int, int]]) -> List[int]:
        return [abs(q - p) for (p, q) in pairs]
