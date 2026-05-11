This folder contains the artifacts associated with the *Astronaut v2.0* paper.

Paper: 

Source Code: https://github.com/Qyusu/astronaut/tree/v2-paper-system


### Contents
#### `generated_code/`
- `best_quantum_kernel_result/`: Generated code corresponding to the best results of the quantum kernel experiment described in the main text.
- `best_vqe_result/`: Generated code corresponding to the best results of the VQE experiment described in the main text.
- `ablation_study/`:
    - `qk_full/`: Generated code for the full system used in the quantum kernel experiments. (`best_quantum_kernel_result/` and `default_1/` identical)
    - `qk_no_exploration/`: Generated code for the quantum kernel experiments without the ``Exploration'' component.
    - `qk_no_reflection/`: Generated code for the quantum kernel experiments without the ``Discussion'' component.
    - `qk_self_reflection/`: Generaated code for the quantum kernel experiments with a ``Self-Reflection'' component instead of the ``Discussion'' component.
    - `vqe_full/`: Generated code for the full system used in the VQE experiments. (`best_vqe_result/` and `default_1/` identical)
    - `vqe_no_exploration/`: Generated code for the VQE experiments without the ``Exploration'' component.
    - `vqe_no_reflection/`: Generated code for the VQE experiments without the ``Discussion'' component.
    - `vqe_self_reflection/`: Generaated code for the VQE experiments with a ``Self-Reflection'' component instead of the ``Discussion'' component.


#### `settings/`
- `quantum_kernel/`
    - quantum_kernel_experiment.yaml: Base configuration file for quantum kernel experiments, located in `configs/`.
    - astronaut.yaml: Base configuration file for trials, located in `configs/base/quantum_kernel`.
    - dry_run.yaml: Base configuration file for dry runs, located in `configs/base/quantum_kernel`.
- `vqe/`
    - vqe_experiment.yaml: Base configuration file for VQE experiments, located in `configs/`.
    - astronaut.yaml: Base configuration file for trials, located in `configs/base/quantum_kernel`.
    - dry_run.yaml: Base configuration file for dry runs, located in `configs/base/quantum_kernel`.
- env.openai: `.env` file for experiments using the OpenAI LLM. This configuration was used in all experiments reported in the main text.
