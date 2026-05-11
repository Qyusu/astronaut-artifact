from typing import cast, List, Tuple, Optional, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAFLR22TIGXPEDlite(BaseVQEAnsatz):
    """SA-FLR2-2T-IGX-PEDlite (statistically-calibrated, probe-powered & hardware-aware).

    Structure (independent of qubit count; interleaved JW mapping α/β by default):
      |HF> -> U_orb -> U_CS -> U_F(in) -> [SA-FLR2 tone1, EXJX tone1, IGX geminal G1]
             -> U_F(out)^dag -> [SA-FLR2 tone2, EXJX tone2, IGX geminal G2]
             -> U_PED(lite) -> U_pair_loc^pruned -> U_XJX(late)

    Default mode targets high accuracy.

    Args:
        device: wrapped device
        hamiltonian: molecular Hamiltonian
        mode: one of {"hardware", "balanced", "high_accuracy"}
        prune_fraction: fraction of channels/primitives pruned (0..1). If None, inferred from mode.
        two_tone: enable second tone; if None, inferred from mode.
        exjx: enable echo XJX on channel pairs; if None, inferred from mode.
        pedlite: enable small plaquette ZZ layer; if None, inferred from mode.
        u_cs: enable on-site cross-spin mixer; if None, inferred from mode.
        d_orb: number of local orbital brickwork layers.
        max_channels_per_tone: optional hard cap on selected channel count.
        jw_ordering: JW ordering label ("interleaved" implemented).
        seed: optional integer for deterministic selection.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mode: str = "high_accuracy",
        prune_fraction: Optional[float] = None,
        two_tone: Optional[bool] = None,
        exjx: Optional[bool] = None,
        pedlite: Optional[bool] = None,
        u_cs: Optional[bool] = None,
        d_orb: Optional[int] = None,
        max_channels_per_tone: Optional[int] = None,
        jw_ordering: str = "interleaved",
        seed: Optional[int] = 11,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            self.n_electrons: int = int(self.hamiltonian.get_active_electrons())
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            self.n_electrons = int(self.hamiltonian.get_electrons())
            n_so = int(self.hamiltonian.get_spin_orbitals())
        if self.n_qubits != n_so:
            self.n_qubits = n_so
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Wire helpers for interleaved spin ordering
        self._alpha = lambda s: 2 * s
        self._beta = lambda s: 2 * s + 1
        self.jw_ordering = jw_ordering
        self.seed = None if seed is None else int(seed)

        # Mode defaults
        m = (mode or "high_accuracy").lower()
        if m not in {"hardware", "balanced", "high_accuracy"}:
            m = "high_accuracy"
        self.mode = m

        if prune_fraction is None:
            prune_fraction = 0.60 if m == "hardware" else (0.50 if m == "balanced" else 0.25)
        self.prune_fraction: float = float(max(0.0, min(1.0, prune_fraction)))
        keep_fraction = 1.0 - self.prune_fraction

        if two_tone is None:
            two_tone = True
        if exjx is None:
            exjx = m in {"balanced", "high_accuracy"}
        if pedlite is None:
            pedlite = m in {"balanced", "high_accuracy"}
        if u_cs is None:
            u_cs = m == "high_accuracy"
        if d_orb is None:
            d_orb = 2 if m != "hardware" else 1

        self.two_tone: bool = bool(two_tone)
        self.exjx: bool = bool(exjx)
        self.pedlite: bool = bool(pedlite)
        self.u_cs: bool = bool(u_cs)
        self.d_orb: int = int(max(0, d_orb))
        self.max_channels_per_tone: Optional[int] = (
            int(max_channels_per_tone) if max_channels_per_tone is not None else None
        )

        # Topology and selections
        self._edges_spatial: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(max(0, self.n_spatial - 1))
        ]
        self._fourier_pairs_stages: List[List[Tuple[int, int]]] = self._build_fourier_pairs(self.n_spatial)
        all_pairs = [(i, j) for i in range(self.n_spatial) for j in range(i + 1, self.n_spatial)]
        self._channel_pairs_sel: List[Tuple[int, int]] = self._select_channel_pairs(
            all_pairs, keep_fraction, self.max_channels_per_tone
        )
        # Even/odd partition by distance parity
        self._ch_even_idx: List[int] = [k for k, (i, j) in enumerate(self._channel_pairs_sel) if ((j - i) % 2) == 0]
        self._ch_odd_idx: List[int] = [k for k, (i, j) in enumerate(self._channel_pairs_sel) if ((j - i) % 2) == 1]

        # Pruned local pair edges (subset of nearest neighbors)
        n_edges = len(self._edges_spatial)
        k_keep = max(0, min(n_edges, int(round(keep_fraction * n_edges))))
        if k_keep == 0 and n_edges > 0:
            k_keep = 1
        self._edges_keep_loc: List[int] = list(range(k_keep))

        # Build parameter layout and count
        self._layout: Dict[str, object] = {}
        self.n_params: int = self._build_param_layout()

    # ---------------- internal helpers ----------------

    def _build_fourier_pairs(self, n: int) -> List[List[Tuple[int, int]]]:
        stages: List[List[Tuple[int, int]]] = []
        stride = 1
        while stride < n:
            pairs: List[Tuple[int, int]] = []
            step = 2 * stride
            for k in range(0, n - stride, step):
                for r in range(stride):
                    i = k + r
                    j = k + r + stride
                    if j < n:
                        pairs.append((i, j))
            stages.append(pairs)
            stride *= 2
        return stages

    def _select_channel_pairs(
        self,
        pairs: List[Tuple[int, int]],
        keep_fraction: float,
        max_channels: Optional[int],
    ) -> List[Tuple[int, int]]:
        if not pairs:
            return []
        pairs_sorted = sorted(pairs, key=lambda t: (t[1] - t[0], t[0], t[1]))
        k = int(round(keep_fraction * len(pairs_sorted)))
        k = max(0, min(len(pairs_sorted), k))
        if k == 0 and len(pairs_sorted) > 0:
            k = 1
        if max_channels is not None:
            k = min(k, int(max_channels))
        return pairs_sorted[:k]

    def _add_slice(self, name: str, length: int, start: int) -> int:
        s = slice(start, start + max(0, length))
        self._layout[name] = s
        return s.stop

    def _build_param_layout(self) -> int:
        start = 0
        n_edges = len(self._edges_spatial)
        n_fourier = sum(len(st) for st in self._fourier_pairs_stages)
        n_ch = len(self._channel_pairs_sel)
        n_even = len(self._ch_even_idx)
        n_odd = len(self._ch_odd_idx)

        # U_orb: d_orb layers, each n_edges params
        self._layout["orb_layers"] = []
        for l in range(self.d_orb):
            nm = f"orb_l{l}"
            start = self._add_slice(nm, n_edges, start)
            self._layout["orb_layers"].append(nm)

        # U_CS: one per spatial orbital
        start = self._add_slice("ucs", self.n_spatial if self.u_cs else 0, start)

        # U_F(in)
        start = self._add_slice("fourier_in", n_fourier, start)

        # Tone 1: SA-FLR2 (even/odd), EXJX, Geminal G1
        start = self._add_slice("sa_flr2_t1_even", n_even, start)
        start = self._add_slice("sa_flr2_t1_odd", n_odd, start)
        if self.exjx and n_ch > 0:
            start = self._add_slice("exjx_t1_theta", n_ch, start)
            start = self._add_slice("exjx_t1_gamma", n_ch, start)
        else:
            self._layout["exjx_t1_theta"] = slice(start, start)
            self._layout["exjx_t1_gamma"] = slice(start, start)
        start = self._add_slice("gem_t1", n_edges, start)

        # U_F(out)^dagger
        start = self._add_slice("fourier_out", n_fourier, start)

        # Tone 2
        if self.two_tone:
            start = self._add_slice("sa_flr2_t2_even", n_even, start)
            start = self._add_slice("sa_flr2_t2_odd", n_odd, start)
            if self.exjx and n_ch > 0:
                start = self._add_slice("exjx_t2_theta", n_ch, start)
                start = self._add_slice("exjx_t2_gamma", n_ch, start)
            else:
                self._layout["exjx_t2_theta"] = slice(start, start)
                self._layout["exjx_t2_gamma"] = slice(start, start)
            start = self._add_slice("gem_t2", n_edges, start)
        else:
            self._layout["sa_flr2_t2_even"] = slice(start, start)
            self._layout["sa_flr2_t2_odd"] = slice(start, start)
            self._layout["exjx_t2_theta"] = slice(start, start)
            self._layout["exjx_t2_gamma"] = slice(start, start)
            self._layout["gem_t2"] = slice(start, start)

        # U_PED(lite): cross-spin ZZ only per neighbor
        if self.pedlite:
            start = self._add_slice("ped_ab_forward", n_edges, start)
            start = self._add_slice("ped_ba_backward", n_edges, start)
        else:
            self._layout["ped_ab_forward"] = slice(start, start)
            self._layout["ped_ba_backward"] = slice(start, start)

        # U_pair_loc^pruned
        start = self._add_slice("pair_loc_pruned", len(self._edges_keep_loc), start)

        # U_XJX(late) on nearest neighbors
        start = self._add_slice("xjx_late_theta", n_edges, start)
        start = self._add_slice("xjx_late_gamma", n_edges, start)

        return start

    # ---------------- application helpers ----------------

    def _apply_single_excitation_nn(self, angle: float, i: int) -> None:
        qml.SingleExcitation(phi=angle, wires=[self._alpha(i), self._alpha(i + 1)])
        qml.SingleExcitation(phi=angle, wires=[self._beta(i), self._beta(i + 1)])

    def _apply_fourier(self, flat_params: List[float], dagger: bool = False) -> None:
        idx = 0
        stages = self._fourier_pairs_stages
        if dagger:
            stages = list(reversed(stages))
        for pairs in stages:
            prs = list(pairs)
            if dagger:
                prs = list(reversed(prs))
            for (i, j) in prs:
                phi = flat_params[idx]
                ang = -phi if dagger else phi
                qml.SingleExcitation(phi=ang, wires=[self._alpha(i), self._alpha(j)])
                qml.SingleExcitation(phi=ang, wires=[self._beta(i), self._beta(j)])
                idx += 1

    def _apply_exjx_pair(self, theta: float, gamma: float, i: int, j: int) -> None:
        qml.SingleExcitation(phi=theta, wires=[self._alpha(i), self._alpha(j)])
        qml.IsingZZ(phi=gamma, wires=[self._alpha(i), self._alpha(j)])
        qml.SingleExcitation(phi=-theta, wires=[self._alpha(i), self._alpha(j)])
        qml.SingleExcitation(phi=theta, wires=[self._beta(i), self._beta(j)])
        qml.IsingZZ(phi=gamma, wires=[self._beta(i), self._beta(j)])
        qml.SingleExcitation(phi=-theta, wires=[self._beta(i), self._beta(j)])

    def _apply_exjx_channels(self, thetas: List[float], gammas: List[float]) -> None:
        for k, (i, j) in enumerate(self._channel_pairs_sel):
            self._apply_exjx_pair(theta=thetas[k], gamma=gammas[k], i=i, j=j)

    def _apply_sa_flr2_evenodd(self, angles_even: List[float], angles_odd: List[float]) -> None:
        ie = 0
        io = 0
        for (i, j) in self._channel_pairs_sel:
            if ((j - i) % 2) == 0:
                ang = angles_even[ie]
                ie += 1
            else:
                ang = angles_odd[io]
                io += 1
            qml.SingleExcitation(phi=ang, wires=[self._alpha(i), self._alpha(j)])
            qml.SingleExcitation(phi=ang, wires=[self._beta(i), self._beta(j)])

    def _apply_geminal_igx(self, angles: List[float]) -> None:
        for k, (i, j) in enumerate(self._edges_spatial):
            xi = angles[k]
            qml.DoubleExcitation(phi=xi, wires=[self._alpha(i), self._beta(i), self._alpha(j), self._beta(j)])
            qml.IsingXX(phi=0.5 * xi, wires=[self._alpha(i), self._beta(i)])
            qml.IsingXX(phi=0.5 * xi, wires=[self._alpha(j), self._beta(j)])

    def _apply_ped_lite(self, ab_fwd: List[float], ba_bwd: List[float]) -> None:
        for k, (i, j) in enumerate(self._edges_spatial):
            qml.IsingZZ(phi=ab_fwd[k], wires=[self._alpha(i), self._beta(j)])
            qml.IsingZZ(phi=ba_bwd[k], wires=[self._beta(i), self._alpha(j)])

    def _apply_pair_loc_pruned(self, angles: List[float]) -> None:
        for idx, e in enumerate(self._edges_keep_loc):
            i, j = self._edges_spatial[e]
            ang = angles[idx]
            qml.SingleExcitation(phi=ang, wires=[self._alpha(i), self._alpha(j)])
            qml.SingleExcitation(phi=ang, wires=[self._beta(i), self._beta(j)])

    def _apply_xjx_late(self, thetas: List[float], gammas: List[float]) -> None:
        for k, (i, j) in enumerate(self._edges_spatial):
            self._apply_exjx_pair(theta=thetas[k], gamma=gammas[k], i=i, j=j)

    # ---------------- circuit ----------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Prepare HF reference
        for w in range(min(self.n_electrons, self.n_qubits)):
            qml.PauliX(wires=w)

        # Slice helper
        def sl(name: str):
            s = self._layout[name]
            return params[s]

        # U_orb brickwork layers
        for nm in self._layout.get("orb_layers", []):
            layer = sl(nm)
            idx = 0
            # even edges
            for e, (i, j) in enumerate(self._edges_spatial):
                if (i % 2) == 0:
                    self._apply_single_excitation_nn(angle=layer[idx], i=i)
                    idx += 1
            # odd edges
            for e, (i, j) in enumerate(self._edges_spatial):
                if (i % 2) == 1:
                    self._apply_single_excitation_nn(angle=layer[idx], i=i)
                    idx += 1

        # U_CS (on-site cross-spin mixer)
        if self.u_cs:
            ucs = sl("ucs")
            for i in range(self.n_spatial):
                eta = ucs[i]
                qml.IsingXX(phi=eta, wires=[self._alpha(i), self._beta(i)])
                qml.IsingYY(phi=eta, wires=[self._alpha(i), self._beta(i)])

        # U_F(in)
        fin = sl("fourier_in")
        if len(fin) > 0:
            self._apply_fourier(fin, dagger=False)

        # Tone 1
        e1 = sl("sa_flr2_t1_even")
        o1 = sl("sa_flr2_t1_odd")
        if len(e1) + len(o1) > 0:
            self._apply_sa_flr2_evenodd(e1, o1)
        th1 = sl("exjx_t1_theta")
        gm1 = sl("exjx_t1_gamma")
        if len(th1) > 0 and len(gm1) > 0:
            self._apply_exjx_channels(th1, gm1)
        g1 = sl("gem_t1")
        if len(g1) > 0:
            self._apply_geminal_igx(g1)

        # U_F(out)^dagger
        fout = sl("fourier_out")
        if len(fout) > 0:
            self._apply_fourier(fout, dagger=True)

        # Tone 2
        if self.two_tone:
            e2 = sl("sa_flr2_t2_even")
            o2 = sl("sa_flr2_t2_odd")
            if len(e2) + len(o2) > 0:
                self._apply_sa_flr2_evenodd(e2, o2)
            th2 = sl("exjx_t2_theta")
            gm2 = sl("exjx_t2_gamma")
            if len(th2) > 0 and len(gm2) > 0:
                self._apply_exjx_channels(th2, gm2)
            g2 = sl("gem_t2")
            if len(g2) > 0:
                self._apply_geminal_igx(g2)

        # U_PED(lite)
        if self.pedlite:
            abf = sl("ped_ab_forward")
            bab = sl("ped_ba_backward")
            self._apply_ped_lite(abf, bab)

        # U_pair_loc^pruned
        pl = sl("pair_loc_pruned")
        if len(pl) > 0:
            self._apply_pair_loc_pruned(pl)

        # U_XJX(late)
        thl = sl("xjx_late_theta")
        gml = sl("xjx_late_gamma")
        if len(thl) > 0 and len(gml) > 0:
            self._apply_xjx_late(thl, gml)
