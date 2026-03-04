This folder contains the artifacts associated with the *Astronaut v1.0* paper.

Paper: [Automating quantum feature map design via large language models](https://arxiv.org/abs/2504.07396v1)

Source Code: https://github.com/Qyusu/astronaut/tree/f3e1dc56b990099e8a8d738d55556f1efd8130f0 (The paper version tag is "first-paper-20250409")

### Contents
#### `generated_code/`
- `best_result/`: Generated code corresponding to the best results described in the main text.
- `suboptimal_result/`: Generated code corresponding to the suboptimal results described in the main text.
- `google_result/`: Generated code produced using the Google LLM, as described in Appendix F.
- `anthropic_result/`: Generated code produced using the Anthropic LLM, as described in Appendix F.
- `ablation_study/`:
    - `default/`: Generated code for the default system.
    - `no_storage_component/`: Generated code with the ``Storage'' component removed.
    - `no_review_direction/`: Generated code with the review direction mechanism removed.
    - `no_review_component/`: Generaated code with the ``Review'' component removed.
    - `change_suggestion_num/`: Generated code varying the number of suggestions from one to three (three corresponds to the default system).
    - `change_idea_num/`: Generated code varying the number of ideas from one to three (two corresponds to the default system).

NOTE: `no_review_direction`, `no_review_component`, and `change_suggestion_num` are not affected by the first trial. Therefore, to ensure consistent conditions, the results from the first trial were those from the default system.

#### `settings/`
- astronaut.yaml: Base configuration file for experiments, located in `configs/base/quantum_kernel`.
- dry_run.yaml: Base configuration file for dry runs, located in `configs/base/quantum_kernel`.
- env.openai: `.env` file for experiments using the OpenAI LLM. This configuration was used in all experiments reported in the main text.
- env.google: `.env` file for experiments using the Google LLM. This configuration was used in Appendix F.
- env.anthropic: `.env` file for experiments using the Anthropic LLM. This configuration was used in Appendix F.
