from typing import cast, List, Tuple, Optional, Dict

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DFLR2TonePEDEXJXResourceAwareV2(BaseVQEAnsatz):
    r"""DF-LR-2Tone-PED-EXJX (resource-aware v2) ansatz.

    This ansatz follows the v2 resource-aware design with explicit JW ordering
    assumptions (interleaved spin by default) and feature toggles by mode.

    Layers (high level order):
        U_pair_loc^pruned; optional U_CS; U_F,out^\dagger; [Tone2]; U_PED; [Tone1];
        U_F,in; U_XJX^(early); U_orb; HF reference initialization.

    The ansatz scales to any number of qubits; all counts and parameters are
    computed from the Hamiltonian active space size.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian (active space supported)
        mode: one of {"low_cost", "balanced", "high_accuracy"}
        prune_fraction: fraction of long-range channels pruned (0..1). If None, inferred from mode.
        two_tone: enable two-tone channels (SA-FLR2 blocks). If None, inferred from mode.
        exjx: enable EXJX echoes for selected channels. If None, inferred from mode.
        ped: enable diagonal plaquette Jastrow (ZZ). If None, inferred from mode.
        u_cs: enable optional local cross-spin singlet mixers. If None, inferred from mode.
        r_local_layers: number of local orbital brickwork layers (U_orb). If None, inferred from mode.
        share_fourier_frames: share Fourier parameters across spins (always true) and control
            whether we keep separate in/out frames (if False, in/out independent). If None, inferred by mode.
        unshare_fourier: if True, do not correlate Fourier in/out frames (equivalent to share_fourier_frames=False).
        c_core: core two-qubit cost constant in the CNOT accounting model (exposed for documentation).
        jw_ordering: JW ordering label (only "interleaved" is implemented here).
        max_channels_per_tone: optional cap on selected long-range channel count per tone.
        seed: rng seed for deterministic channel ordering tie-breaks.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mode: str = "balanced",
        prune_fraction: Optional[float] = None,
        two_tone: Optional[bool] = None,
        exjx: Optional[bool] = None,
        ped: Optional[bool] = None,
        u_cs: Optional[bool] = None,
        r_local_layers: Optional[int] = None,
        share_fourier_frames: Optional[bool] = None,
        unshare_fourier: Optional[bool] = None,
        c_core: int = 2,
        jw_ordering: str = "interleaved",
        max_channels_per_tone: Optional[int] = None,
        seed: Optional[int] = 7,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Basic derived sizes (interleaved spin mapping: 0:alpha1,1:beta1,2:alpha2,3:beta2,...)
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self._alpha = lambda i: 2 * i
        self._beta = lambda i: 2 * i + 1

        # Electrons for HF-like reference
        try:
            n_el = self.hamiltonian.get_active_electrons()
            n_so = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            n_el = self.hamiltonian.get_electrons()
            n_so = self.hamiltonian.get_spin_orbitals()
        self.n_electrons: int = int(n_el)
        self.n_spin_orbitals: int = int(n_so)

        # Mode defaults
        m = mode.lower()
        if m not in {"low_cost", "balanced", "high_accuracy"}:
            m = "balanced"
        self.mode = m

        if prune_fraction is None:
            prune_fraction = 0.50 if m == "low_cost" else 0.75
        self.prune_fraction: float = float(max(0.0, min(1.0, prune_fraction)))
        self.keep_fraction: float = 1.0 - self.prune_fraction

        if two_tone is None:
            two_tone = m in {"balanced", "high_accuracy"}
        if exjx is None:
            exjx = m in {"balanced", "high_accuracy"}
        if ped is None:
            ped = m in {"balanced", "high_accuracy"}
        if u_cs is None:
            u_cs = m == "high_accuracy"
        if r_local_layers is None:
            r_local_layers = 1 if m == "low_cost" else 2
        if share_fourier_frames is None:
            share_fourier_frames = True if m != "high_accuracy" else False
        if unshare_fourier is None:
            unshare_fourier = not share_fourier_frames

        self.two_tone: bool = bool(two_tone)
        self.exjx: bool = bool(exjx)
        self.ped: bool = bool(ped)
        self.u_cs: bool = bool(u_cs)
        self.r_local_layers: int = int(max(0, r_local_layers))
        self.share_fourier_frames: bool = bool(share_fourier_frames)
        self.unshare_fourier: bool = bool(unshare_fourier)
        self.c_core: int = int(max(0, c_core))
        self.jw_ordering: str = jw_ordering
        self.max_channels_per_tone: Optional[int] = (
            int(max_channels_per_tone) if max_channels_per_tone is not None else None
        )
        self.seed: Optional[int] = int(seed) if seed is not None else None

        # Precompute topology lists
        self._edges_spatial: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(max(0, self.n_spatial - 1))
        ]
        self._fourier_pairs_stages: List[List[Tuple[int, int]]] = self._build_fourier_pairs(self.n_spatial)
        self._channel_pairs_all: List[Tuple[int, int]] = [
            (i, j) for i in range(self.n_spatial) for j in range(i + 1, self.n_spatial)
        ]
        self._channel_pairs_sel: List[Tuple[int, int]] = self._select_channel_pairs(
            self._channel_pairs_all, self.keep_fraction, self.max_channels_per_tone
        )
        self._edges_keep_loc: List[int] = self._select_local_edges_indices(
            len(self._edges_spatial), self.keep_fraction
        )

        # Build parameter layout (slices over the flat params vector)
        self._layout: Dict[str, object] = {}
        self.n_params: int = self._build_param_layout()

    # ----------------------------- internal helpers -----------------------------

    def _build_fourier_pairs(self, n: int) -> List[List[Tuple[int, int]]]:
        # Standard butterfly stages on a line of length n
        stages: List[List[Tuple[int, int]]] = []
        stride = 1
        while stride < n:
            pairs: List[Tuple[int, int]] = []
            step = 2 * stride
            for k in range(0, n - stride, step):
                for r in range(stride):
                    p = k + r
                    q = k + r + stride
                    if q < n:
                        pairs.append((p, q))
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
        # Sort by JW distance (short-to-long), tie-break by i then j
        pairs_sorted = sorted(pairs, key=lambda t: (t[1] - t[0], t[0], t[1]))
        k_keep = max(0, min(len(pairs_sorted), int(round(keep_fraction * len(pairs_sorted)))))
        if max_channels is not None:
            k_keep = min(k_keep, max_channels)
        if k_keep == 0 and len(pairs_sorted) > 0:
            k_keep = 1
        return pairs_sorted[:k_keep]

    def _select_local_edges_indices(self, n_edges: int, keep_fraction: float) -> List[int]:
        if n_edges <= 0:
            return []
        k_keep = max(0, min(n_edges, int(round(keep_fraction * n_edges))))
        if k_keep == 0 and n_edges > 0:
            k_keep = 1
        # keep the most local edges uniformly from left to right
        return list(range(k_keep))

    def _add_slice(self, name: str, length: int, start: int) -> int:
        if length <= 0:
            self._layout[name] = slice(start, start)
            return start
        s = slice(start, start + length)
        self._layout[name] = s
        return s.stop

    def _build_param_layout(self) -> int:
        start = 0
        n_edges = len(self._edges_spatial)
        n_fourier = sum(len(stage) for stage in self._fourier_pairs_stages)
        n_channels = len(self._channel_pairs_sel)

        # U_orb: r_local_layers * (n_spatial-1) [shared α/β]
        self._layout["orb_slices"] = []
        for l in range(self.r_local_layers):
            s_name = f"orb_l{l}"
            start = self._add_slice(s_name, n_edges, start)
            self._layout["orb_slices"].append(s_name)

        # U_XJX^(early): per nearest-neighbor spatial edge: theta + gamma
        start = self._add_slice("xjx_early_theta", n_edges, start)
        start = self._add_slice("xjx_early_gamma", n_edges, start)

        # U_F,in: Fourier butterflies (shared α/β)
        start = self._add_slice("fourier_in", n_fourier, start)

        # Tone 1 block
        start = self._add_slice("gem_t1", n_edges, start)
        start = self._add_slice("sa_flr2_t1", n_channels, start)
        if self.exjx and n_channels > 0:
            start = self._add_slice("exjx_t1_theta", n_channels, start)
            start = self._add_slice("exjx_t1_gamma", n_channels, start)
        else:
            self._layout["exjx_t1_theta"] = slice(start, start)
            self._layout["exjx_t1_gamma"] = slice(start, start)

        # U_PED (plaquette ZZ)
        if self.ped:
            # 4 ZZ edges per nearest-neighbor spatial edge
            start = self._add_slice("ped_alpha_alpha", n_edges, start)
            start = self._add_slice("ped_beta_beta", n_edges, start)
            start = self._add_slice("ped_alpha_beta_forward", n_edges, start)
            start = self._add_slice("ped_beta_alpha_backward", n_edges, start)
        else:
            self._layout["ped_alpha_alpha"] = slice(start, start)
            self._layout["ped_beta_beta"] = slice(start, start)
            self._layout["ped_alpha_beta_forward"] = slice(start, start)
            self._layout["ped_beta_alpha_backward"] = slice(start, start)

        # Tone 2 block (if enabled)
        if self.two_tone:
            start = self._add_slice("gem_t2", n_edges, start)
            start = self._add_slice("sa_flr2_t2", n_channels, start)
            if self.exjx and n_channels > 0:
                start = self._add_slice("exjx_t2_theta", n_channels, start)
                start = self._add_slice("exjx_t2_gamma", n_channels, start)
            else:
                self._layout["exjx_t2_theta"] = slice(start, start)
                self._layout["exjx_t2_gamma"] = slice(start, start)
        else:
            self._layout["gem_t2"] = slice(start, start)
            self._layout["sa_flr2_t2"] = slice(start, start)
            self._layout["exjx_t2_theta"] = slice(start, start)
            self._layout["exjx_t2_gamma"] = slice(start, start)

        # U_F,out^dagger
        start = self._add_slice("fourier_out", n_fourier, start)

        # Optional U_CS (cross-spin singlet mixers)
        if self.u_cs:
            start = self._add_slice("ucs", self.n_spatial, start)
        else:
            self._layout["ucs"] = slice(start, start)

        # U_pair_loc^pruned (local NN subset)
        n_edges_keep = len(self._edges_keep_loc)
        start = self._add_slice("pair_loc_pruned", n_edges_keep, start)

        return start

    # ----------------------------- circuit application helpers -----------------------------

    def _apply_single_excitation_chain(self, angle: float, i: int) -> None:
        # Apply tied α/β same-spin excitation between spatial orbitals i and i+1
        aw = self._alpha(i)
        bw = self._alpha(i + 1)
        qml.SingleExcitation(phi=angle, wires=[aw, bw])
        aw = self._beta(i)
        bw = self._beta(i + 1)
        qml.SingleExcitation(phi=angle, wires=[aw, bw])

    def _apply_xjx_pair(self, theta: float, gamma: float, i: int, j: int) -> None:
        # EX-JZ-EX (diagonal ZZ) on tied α/β pairs
        # α
        qml.SingleExcitation(phi=theta, wires=[self._alpha(i), self._alpha(j)])
        qml.IsingZZ(phi=gamma, wires=[self._alpha(i), self._alpha(j)])
        qml.SingleExcitation(phi=-theta, wires=[self._alpha(i), self._alpha(j)])
        # β
        qml.SingleExcitation(phi=theta, wires=[self._beta(i), self._beta(j)])
        qml.IsingZZ(phi=gamma, wires=[self._beta(i), self._beta(j)])
        qml.SingleExcitation(phi=-theta, wires=[self._beta(i), self._beta(j)])

    def _apply_fourier(self, params_flat: List[float], dagger: bool = False) -> None:
        stages = self._fourier_pairs_stages
        if dagger:
            stages = list(reversed(stages))
        idx = 0
        for pairs in stages:
            pairs_iter = list(pairs)
            if dagger:
                pairs_iter = list(reversed(pairs_iter))
            for (i, j) in pairs_iter:
                phi = params_flat[idx]
                phi_apply = -phi if dagger else phi
                # α/β tied
                qml.SingleExcitation(phi=phi_apply, wires=[self._alpha(i), self._alpha(j)])
                qml.SingleExcitation(phi=phi_apply, wires=[self._beta(i), self._beta(j)])
                idx += 1

    def _apply_geminal(self, angles: List[float]) -> None:
        # DoubleExcitation across neighboring spatial orbitals (i, i+1)
        for k, (i, j) in enumerate(self._edges_spatial):
            xi = angles[k]
            wires4 = [self._alpha(i), self._beta(i), self._alpha(j), self._beta(j)]
            qml.DoubleExcitation(phi=xi, wires=wires4)

    def _apply_sa_flr2(self, angles: List[float]) -> None:
        # SA-FLR2 channels: same-spin long-range excitations on selected pairs, α then β (tied index)
        for k, (i, j) in enumerate(self._channel_pairs_sel):
            phi = angles[k]
            qml.SingleExcitation(phi=phi, wires=[self._alpha(i), self._alpha(j)])
            qml.SingleExcitation(phi=phi, wires=[self._beta(i), self._beta(j)])

    def _apply_exjx_channels(self, thetas: List[float], gammas: List[float]) -> None:
        for k, (i, j) in enumerate(self._channel_pairs_sel):
            th = thetas[k]
            gm = gammas[k]
            self._apply_xjx_pair(th, gm, i, j)

    def _apply_ped(self, aa: List[float], bb: List[float], ab_f: List[float], ba_b: List[float]) -> None:
        # Plaquette ZZ for neighbor spatial pairs
        for k, (i, j) in enumerate(self._edges_spatial):
            # α-α
            qml.IsingZZ(phi=aa[k], wires=[self._alpha(i), self._alpha(j)])
            # β-β
            qml.IsingZZ(phi=bb[k], wires=[self._beta(i), self._beta(j)])
            # α(i)-β(j)
            qml.IsingZZ(phi=ab_f[k], wires=[self._alpha(i), self._beta(j)])
            # β(i)-α(j)
            qml.IsingZZ(phi=ba_b[k], wires=[self._beta(i), self._alpha(j)])

    def _apply_pair_loc_pruned(self, angles: List[float]) -> None:
        # Local nearest-neighbor subset with brickwork (tied α/β)
        # Even-odd pattern to avoid conflicts
        # Map kept indices back to spatial edge indices
        kept = self._edges_keep_loc
        # Even subset
        for idx, e in enumerate(kept):
            # apply in two sub-steps based on e parity
            pass
        # Implemented as single pass per kept index (already sparse enough)
        for idx, e in enumerate(kept):
            i, j = self._edges_spatial[e]
            ang = angles[idx]
            qml.SingleExcitation(phi=ang, wires=[self._alpha(i), self._alpha(j)])
            qml.SingleExcitation(phi=ang, wires=[self._beta(i), self._beta(j)])

    # ----------------------------- circuit -----------------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DF-LR-2Tone-PED-EXJX (resource-aware v2) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of trainable parameters with length n_params.
                Do not reassign or modify 'params' itself.
        """
        # HF-like reference: occupy first n_electrons spin-orbitals
        for w in range(min(self.n_electrons, self.n_qubits)):
            qml.PauliX(wires=w)

        # Convenience access to slices
        def sl(name: str):
            s = self._layout[name]
            return params[s]

        # U_orb brickwork layers
        for l_name in self._layout.get("orb_slices", []):
            layer_params = sl(l_name)
            # brickwork over nearest-neighbor spatial edges
            # even subset (i % 2 == 0), then odd subset (i % 2 == 1)
            idx = 0
            for parity in (0, 1):
                for e, (i, j) in enumerate(self._edges_spatial):
                    if i % 2 == parity:
                        phi = layer_params[idx]
                        self._apply_single_excitation_chain(angle=phi, i=i)
                        idx += 1

        # U_XJX^(early) over nearest-neighbor spatial edges
        th_early = sl("xjx_early_theta")
        gm_early = sl("xjx_early_gamma")
        for k, (i, j) in enumerate(self._edges_spatial):
            self._apply_xjx_pair(theta=th_early[k], gamma=gm_early[k], i=i, j=j)

        # U_F,in
        fin = sl("fourier_in")
        self._apply_fourier(params_flat=list(fin), dagger=False)

        # [Tone 1]
        g1 = sl("gem_t1")
        if len(g1) > 0:
            self._apply_geminal(list(g1))
        sa1 = sl("sa_flr2_t1")
        if len(sa1) > 0:
            self._apply_sa_flr2(list(sa1))
        t1_th = sl("exjx_t1_theta")
        t1_gm = sl("exjx_t1_gamma")
        if len(t1_th) > 0 and len(t1_gm) > 0:
            self._apply_exjx_channels(list(t1_th), list(t1_gm))

        # U_PED (plaquette ZZ)
        if self.ped:
            aa = sl("ped_alpha_alpha")
            bb = sl("ped_beta_beta")
            abf = sl("ped_alpha_beta_forward")
            bab = sl("ped_beta_alpha_backward")
            self._apply_ped(
                list(aa),
                list(bb),
                list(abf),
                list(bab),
            )

        # [Tone 2]
        if self.two_tone:
            g2 = sl("gem_t2")
            if len(g2) > 0:
                self._apply_geminal(list(g2))
            sa2 = sl("sa_flr2_t2")
            if len(sa2) > 0:
                self._apply_sa_flr2(list(sa2))
            t2_th = sl("exjx_t2_theta")
            t2_gm = sl("exjx_t2_gamma")
            if len(t2_th) > 0 and len(t2_gm) > 0:
                self._apply_exjx_channels(list(t2_th), list(t2_gm))

        # U_F,out^dagger
        fout = sl("fourier_out")
        self._apply_fourier(params_flat=list(fout), dagger=True)

        # Optional local cross-spin singlet mixers U_CS
        if self.u_cs:
            ucs = sl("ucs")
            for i in range(self.n_spatial):
                eta = ucs[i]
                # Local SU(2)-invariant-like mixer using XX + YY
                qml.IsingXX(phi=eta, wires=[self._alpha(i), self._beta(i)])
                qml.IsingYY(phi=eta, wires=[self._alpha(i), self._beta(i)])

        # U_pair_loc^pruned
        pl = sl("pair_loc_pruned")
        if len(pl) > 0:
            self._apply_pair_loc_pruned(list(pl))
