<div align="center">

# OPT-Zero: Data-Free Fine-Tuning of Language Models for Optimization Modeling

**Xia Jiang<sup>1</sup>, Yaoxin Wu<sup>1</sup>, Chenyu Zhou<sup>2</sup>, Mengzhu Xu<sup>1</sup>, Wim P.M. Nuijten<sup>1</sup>, Yingqian Zhang<sup>1</sup>**

<sup>1</sup>Eindhoven University of Technology &nbsp;&nbsp; <sup>2</sup>Shanghai Jiaotong University

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](#citation)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab.svg?logo=python&logoColor=white)](requirements.txt)
[![Solver: Gurobi](https://img.shields.io/badge/Solver-Gurobi-ee3524.svg)](https://www.gurobi.com/)

</div>

OPT-Zero trains an LLM for optimization modeling **without any external
training data**. One model plays two roles in a closed self-play loop:

- **Proposer**: writes a new LP/IP/MILP problem: a natural-language story, a
  mathematical model, and solver code that reproduces the optimal objective.
- **Solver**: receives only the story and must write its own mathematical model
  and solver code.

Both roles are trained with GRPO (DAPO-style clip-higher, dynamic sampling and
token-level loss) on rewards from an external optimization solver. As the
Proposer learns to write harder valid problems, the Solver is trained on them,
so the two roles form an automatic curriculum.

<p align="center">
  <img src="assets/overview.png" alt="OPT-Zero overview: a shared LLM acts as Proposer and Solver; problems are verified by an optimization solver, scored by difficulty and stored in a reference buffer; both roles are trained with reinforcement learning." width="100%">
</p>

## Highlights

- **Zero external data.** No human-annotated problems and no teacher model:
  every training problem is written by the model and checked by the solver.
- **Solver-grounded rewards.** The Proposer is rewarded for valid,
  solver-verified and structurally harder problems
  (`R_P = R_valid × R_correct × R_struct`); the Solver is rewarded for a correct
  model and for code that reaches the optimal objective
  (`R_S = w_m · r_model + w_c · r_code`).
- **Strong results at 8B.** Starting from Qwen3-8B-Base, OPT-Zero reaches
  90.3% micro-averaged Pass@1 over six benchmarks, on par with StepORLM
  (90.4%), which is fine-tuned on curated data, and the best results among
  fine-tuned models on IndustryOR and ReSocratic.

## Main results

Pass@1 accuracy (%) on six benchmarks (selected rows from Table 1 of the paper;
see the paper for all baselines).

| Model | Training data | NL4Opt | EasyLP | ComplexLP | NLP4LP | IndOR | ReSocratic | Macro | Micro |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (zero-shot) | – | 70.0 | 86.8 | 21.6 | 68.5 | 42.9 | 69.5 | 59.9 | 71.5 |
| DeepSeek-R1 (zero-shot) | – | 78.9 | 89.5 | 59.5 | 87.6 | 59.5 | 84.6 | 76.6 | 83.4 |
| GLM-5 (zero-shot) | – | 85.0 | 91.4 | 70.3 | 89.9 | 69.1 | 83.1 | 81.5 | 85.9 |
| ORLM | curated | 73.8 | 90.4 | 59.5 | 76.4 | 42.9 | 61.8 | 67.5 | 75.0 |
| SIRL | curated | 91.5 | 97.8 | 45.9 | 92.7 | 45.2 | 83.4 | 76.1 | 87.1 |
| StepORLM | curated | 96.7 | 97.6 | 77.5 | 97.2 | 52.4 | 81.9 | 83.9 | 90.4 |
| **OPT-Zero (8B)** | **none** | 93.0 | 96.7 | 58.6 | 96.6 | 54.8 | 89.8 | 81.6 | 90.3 |

This repository contains the data-free OPT-Zero pipeline. The OPT-Zero-D
variant in the paper, which mixes 30% problems from an existing training set
into Solver training, is not part of this release.

## Contents

- [Method in code](#method-in-code)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Output format](#output-format)
- [Benchmark data](#benchmark-data)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Method in code

| Component | Where |
|---|---|
| Self-play loop (Proposer training → generation and pre-scoring → buffer update → Solver training) | `scripts/train_selfplay_grpo.py` (`OptimizationSelfPlay.run`) |
| Proposer reward `R_P = R_valid × R_correct × R_struct`, adaptive structural targets | `scripts/grpo_plugin.py` (`ProposerORM`, `AdaptiveTargets`) |
| Solver reward `R_S = w_m · r_model + w_c · r_code` | `scripts/grpo_plugin.py` (`SolverORM`) |
| Difficulty-aware Solver sampling (80% new / 20% replay, weights 0.2/0.3/0.5) | `scripts/paper_curriculum.py` |
| vLLM problem generation and Solver pre-scoring (H rollouts) | `scripts/batch_generate.py`, `scripts/batch_score.py`, `scripts/vllm_generator.py` |
| Canonical model builder/solver and code execution in a separate process | `src/env/` |
| Proposer and Solver prompts | `src/agent_loop/prompts/` |
| Benchmark evaluation | `scripts/eval_checkpoint.py` |

## Repository layout

```
scripts/
  train_selfplay_grpo.py   self-play training entry point and configuration
  grpo_plugin.py           Proposer and Solver reward functions (ms-swift ORM plugin)
  paper_curriculum.py      difficulty-aware Solver training-set sampling
  batch_generate.py        vLLM worker: Proposer problem generation
  batch_score.py           vLLM worker: Solver pre-scoring of new problems
  vllm_generator.py        vLLM generation helpers
  eval_checkpoint.py       Pass@1 evaluation on the benchmarks
  run_selfplay.sh          launcher for the main run
  run_eval.sh              launcher for evaluation
src/
  env/                     parsing, canonical solving, verification, code execution
  agent_loop/prompts/      prompt templates
eval/data/testset/         NL4Opt, MAMO-EasyLP, MAMO-ComplexLP, NLP4LP, IndustryOR, ReSocratic
assets/                    figures for this README
```

## Setup

```bash
git clone https://github.com/Summer142857/OPT-Zero.git
cd OPT-Zero
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The tested stack is Python 3.12, CUDA 12.8, PyTorch 2.8, ms-swift 4.1.3 and
vLLM 0.11.0. Gurobi is the solver used for both the canonical verifier and the
generated code. The size-limited license bundled with `gurobipy` is enough for a
quick test; full runs need a regular Gurobi license (`GRB_LICENSE_FILE`).

Models are downloaded from the Hugging Face Hub by default. Set
`SELFPLAY_USE_HF=0` to download through ModelScope instead.

> [!WARNING]
> Training and evaluation execute Python code written by the model. The code
> runs in a separate process with a time limit, but it is not sandboxed and has
> the same permissions as your user. Run the pipeline inside a container or
> another isolated environment.

## Training

The main run uses Qwen3-8B-Base, 15 self-play iterations, 64 Proposer prompts
and 64 Solver prompts per iteration, and 8 rollouts per prompt. It needs about
73 hours on 4× H100 80GB.

```bash
bash scripts/run_selfplay.sh
```

Settings can be changed through `SelfPlayConfig` in
`scripts/train_selfplay_grpo.py` or with these environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `SELFPLAY_BASE_MODEL` | `Qwen/Qwen3-8B-Base` | starting model (HF id or local path) |
| `SELFPLAY_MODEL_TYPE`, `SELFPLAY_TEMPLATE_TYPE` | `qwen3` | ms-swift model type and chat template |
| `SELFPLAY_NUM_ITERATIONS` | `15` | self-play iterations |
| `SELFPLAY_OUTPUT_DIR`, `SELFPLAY_LOG_DIR` | `output/selfplay`, `logs/selfplay` | checkpoints and logs |
| `SELFPLAY_PROPOSER_BETA`, `SELFPLAY_SOLVER_BETA` | `0.05` | KL coefficient per role |
| `SELFPLAY_USE_HF` | `1` | download models from the Hugging Face Hub (`0`: ModelScope) |
| `SELFPLAY_RESUME_LATEST` | `1` | resume from the latest checkpoint and reference buffer in the output and log directories; `0` starts a fresh run |
| `SELFPLAY_RESUME_MODEL` | unset | resume from this checkpoint path |

Checkpoints are written to `output/selfplay/iter_<t>_{proposer,solver}/`, and
the reference buffer is saved under `logs/selfplay/`. Re-running the same
command continues an interrupted run. For a new run, use new output and log
directories or set `SELFPLAY_RESUME_LATEST=0`.

## Evaluation

```bash
bash scripts/run_eval.sh /path/to/checkpoint
```

The evaluation generates one program per problem (temperature 0.1, top-p 0.95,
up to 8192 new tokens) and runs it with a 60 s limit. A problem counts as
correct when the printed objective is within 5% relative error of the
reference (1e-5 absolute for references near zero). Results are written to
`eval/results/`.

## Output format

Both roles answer in a fixed block format inside `<answer>…</answer>`:

```
###family: LP | IP | MILP
###sense: min | max
###variables: x1:C:0:None; y[0:5]:B:0:1
###objective: 3*x1 + sum(y[i] for i in range(5))
###constraints: x1 + y0 >= 2; ...
###code:
<Python using gurobipy that prints objective_value=...>
###story: <natural-language description>   (Proposer only)
###end
```

## Benchmark data

`eval/data/testset/` contains the cleaned test sets used in the paper (1,492
problems), taken from the public cleaned suite of Xiao et al. (2025), "A Survey
of Optimization Modeling Meets LLMs: Progress and Future Directions" (IJCAI
2025). The ReSocratic set is the cleaned evaluation set released with
OptiBench/ReSocratic. These files are third-party data under their original
licenses, not the Apache 2.0 license of this repository. Please cite the
original work when you use them.

| Benchmark | Problems | Source | License |
|---|---|---|---|
| NL4Opt | 213 | Ramamonjison et al. (2023), https://github.com/nl4opt/nl4opt-competition | MIT |
| MAMO-EasyLP | 545 | Huang et al. (2024), https://github.com/FreedomIntelligence/Mamo | CC BY-SA 4.0 |
| MAMO-ComplexLP | 111 | Huang et al. (2024), https://github.com/FreedomIntelligence/Mamo | CC BY-SA 4.0 |
| NLP4LP | 178 | AhmadiTeshnizi et al. (2024), https://huggingface.co/datasets/udell-lab/NLP4LP | CC BY-NC 4.0 |
| IndustryOR | 42 | Huang et al. (2025), https://huggingface.co/datasets/CardinalOperations/IndustryOR | CC BY-NC 4.0 |
| ReSocratic | 403 | Yang et al. (2025), https://github.com/yangzhch6/ReSocratic | Apache 2.0 |

## Citation

If you find OPT-Zero useful, please cite:

```bibtex
@inproceedings{jiang2027optzero,
  title     = {{OPT-Zero}: Data-Free Fine-Tuning of Language Models for Optimization Modeling},
  author    = {Jiang, Xia and Wu, Yaoxin and Zhou, Chenyu and Xu, Mengzhu and Nuijten, Wim P.M. and Zhang, Yingqian},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgments

This work used the Dutch national e-infrastructure with the support of the SURF
Cooperative using grant no. EINF-18109. Training is built on
[ms-swift](https://github.com/modelscope/ms-swift) and
[vLLM](https://github.com/vllm-project/vllm), and solver feedback comes from
[Gurobi](https://www.gurobi.com/).

## License

The code is released under the Apache License 2.0 (see [`LICENSE`](LICENSE)).
The benchmark files in `eval/data/testset/` keep their original licenses (see
[Benchmark data](#benchmark-data)).
