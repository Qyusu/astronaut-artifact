import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalClusterEncodingWithDualEntanglementLayers(BaseFeatureMap):
    """
    Hierarchical Cluster Encoding with Dual-Entanglement Layers feature map.

    This feature map first analyzes the 80-dimensional input (assumed normalized) and, via a PCA step
    (or provided clustering), partitions the features into clusters. Each cluster is assigned a subset of qubits.
    Within each cluster, paired features are encoded using R_z and R_y rotations with angles set to 2π times
    the feature value. A local entanglement layer (ring entanglement) is then applied within each cluster to
    capture intra-cluster correlations. Finally, a global entanglement layer interconnects representative qubits
    from each cluster, consolidating information across clusters. The entire process is repeated over L layers,
    with L = 80 / (2 * n_qubits) by default (which may be adaptively calibrated based on noise levels).

    The overall circuit for a given layer l is structured as:
      U_global^(l) \bigotimes_{c=1}^{C} \Big[ U_{ring,c}^{(l)} \; \bigotimes_{q=1}^{n_c} (
          R_z(2π\, x_{π_c(2q-1 + (l-1)2n_c)}) \; R_y(2π\, x_{π_c(2q + (l-1)2n_c)})
      ) \Big]
    where \( \sum_{c=1}^C n_c = n_qubits \).
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 reps: int = None, 
                 cluster_sizes: list = None, 
                 reordering_functions: list = None, 
                 adaptive: bool = False,
                 global_entanglement: bool = True) -> None:
        """
        Initialize the Hierarchical Cluster Encoding with Dual-Entanglement Layers feature map.

        Args:
            n_qubits (int): Total number of qubits used in the circuit. Default is 10.
            reps (int, optional): Number of layers to apply. Each layer encodes 2*n_qubits features.
                                  If None, it is set to ceil(80 / (2*n_qubits)).
            cluster_sizes (list, optional): A list of integers indicating how many qubits are assigned to each cluster.
                                            The sum must equal n_qubits. If None, defaults to two clusters of equal size
                                            (or nearly equal if n_qubits is odd).
            reordering_functions (list, optional): A list of callables, one per cluster, which take a numpy array
                                                   (of length 2*n_c for that cluster) and return a permutation
                                                   (numpy array of indices) for dynamic reordering.
                                                   If None, identity ordering is used for all clusters.
            adaptive (bool): If True, enables adaptive calibration of entanglement depth based on noise levels.
                             (Currently stored but not dynamically adjusted.) Default is False.
            global_entanglement (bool): If True, a global entanglement layer interconnecting clusters is applied.
                                        Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Compute number of layers L = 80 / (2*n_qubits) if not provided
        if reps is None:
            self.reps = int(np.ceil(80 / (2 * n_qubits)))
        else:
            self.reps = reps

        self.adaptive = adaptive
        self.global_entanglement = global_entanglement

        # Set up cluster sizes
        if cluster_sizes is None:
            # Default: split qubits into two clusters of nearly equal size
            clusters = 2
            base_size = n_qubits // clusters
            remainder = n_qubits - (base_size * clusters)
            self.cluster_sizes = [base_size] * clusters
            if remainder > 0:
                self.cluster_sizes[-1] += remainder
        else:
            if sum(cluster_sizes) != n_qubits:
                raise ValueError("The sum of cluster_sizes must equal the total number of qubits (n_qubits).")
            self.cluster_sizes = cluster_sizes

        self.num_clusters = len(self.cluster_sizes)

        # Set up reordering functions for each cluster
        if reordering_functions is None:
            # Default: use identity reordering for each cluster
            self.reordering_functions = [lambda block: np.arange(len(block)) for _ in range(self.num_clusters)]
        else:
            if len(reordering_functions) != self.num_clusters:
                raise ValueError("The number of reordering functions must match the number of clusters.")
            self.reordering_functions = reordering_functions

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hierarchical Cluster Encoding with Dual-Entanglement Layers feature map.

        The 80-dimensional input vector x is first normalized using min-max normalization. It is then divided into layers,
        each containing 2*n_qubits features. Within each layer, the features are partitioned among clusters according to
        self.cluster_sizes. For each cluster, a sub-block (of length 2*n_c) is dynamically reordered using the corresponding
        reordering function, and dual-axis encoding is applied via R_z and R_y rotations on the qubits assigned to that cluster.
        Afterwards, a local ring entanglement layer (cyclic CNOT connectivity) is applied within each cluster.
        Finally, if global_entanglement is enabled, a global entanglement layer is applied that interconnects a representative
        qubit from each cluster using fully connected CNOT operations.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]

        # Normalize the input using min-max normalization (assuming x should lie in [0, 1])
        x_min: float = np.min(x)
        x_max: float = np.max(x)
        if x_max - x_min > 0:
            x_normalized = (x - x_min) / (x_max - x_min)
        else:
            x_normalized = x

        # Each layer requires 2 * n_qubits features
        features_per_layer: int = 2 * self.n_qubits

        # Process each layer
        for layer in range(self.reps):
            start_index: int = layer * features_per_layer
            end_index: int = start_index + features_per_layer
            
            # If there are not enough features, pad with zeros
            if end_index > total_features:
                layer_block = np.zeros(features_per_layer)
                available: int = total_features - start_index
                if available > 0:
                    layer_block[:available] = x_normalized[start_index:total_features]
            else:
                layer_block = x_normalized[start_index:end_index]
            
            # Partition the layer block among clusters
            local_offset = 0
            global_offset = 0  # to track qubit index across clusters
            cluster_wire_mapping = []  # store wires for each cluster for later global entanglement
            
            for idx, size in enumerate(self.cluster_sizes):
                block_length = 2 * size
                cluster_block = layer_block[local_offset:local_offset + block_length]
                local_offset += block_length
                
                # Apply dynamic reordering using the provided reordering function for this cluster
                reorder_fn = self.reordering_functions[idx]
                permutation = reorder_fn(cluster_block)
                # Ensure permutation is an array of indices
                reordered_block = cluster_block[permutation]
                
                # Dual-axis encoding for qubits in this cluster
                for q in range(size):
                    index_rz = 2 * q
                    index_ry = index_rz + 1
                    angle_rz = 2 * np.pi * reordered_block[index_rz]
                    angle_ry = 2 * np.pi * reordered_block[index_ry]
                    qml.RZ(phi=angle_rz, wires=[global_offset + q])
                    qml.RY(phi=angle_ry, wires=[global_offset + q])
                
                # Record the wires for this cluster
                wires_cluster = list(range(global_offset, global_offset + size))
                cluster_wire_mapping.append(wires_cluster)
                
                # Apply local (intra-cluster) ring entanglement
                if size > 1:
                    for i in range(len(wires_cluster) - 1):
                        qml.CNOT(wires=[wires_cluster[i], wires_cluster[i + 1]])
                    # Close the ring
                    qml.CNOT(wires=[wires_cluster[-1], wires_cluster[0]])
                
                # Update global offset for next cluster
                global_offset += size
            
            # Apply global entanglement across clusters if enabled
            if self.global_entanglement and self.num_clusters > 1:
                # Choose representative qubits (e.g., the first qubit of each cluster)
                rep_wires = [wires[0] for wires in cluster_wire_mapping]
                for i in range(len(rep_wires) - 1):
                    for j in range(i + 1, len(rep_wires)):
                        qml.CNOT(wires=[rep_wires[i], rep_wires[j]])
