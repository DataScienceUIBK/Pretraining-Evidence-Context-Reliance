<div align="center">

# Knowledge Conflicts and Context Reliance in Large Language Models: Insights from Training Data

**Jamshid Mozafari · Maryam Keshvari · Bhawna Piryani · Zahra Sinaei · Adam Jatowt**

*European Conference on Information Retrieval (ECIR 2027)*

[![ECIR 2027](https://img.shields.io/badge/ECIR-2027-2457C5?style=flat-square)](#citation)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#quickstart)
[![Data](https://img.shields.io/badge/Data-Available-64748B?style=flat-square)](data/)
[![Human evaluation](https://img.shields.io/badge/Human%20Evaluation-Available-64748B?style=flat-square)](#human-evaluation)

Official repository accompanying the paper published at ECIR 2027. It contains the dataset, prompts, evaluation code, analysis scripts, and human-annotation workbooks used in the study.

[Overview](#overview) · [Research questions](#research-questions) · [Results](#key-findings) · [Reproduction](#full-pipeline) · [Citation](#citation)

</div>

---

## Overview

Retrieval-augmented generation can repair factual errors, but supplied context may also induce a language model to abandon an otherwise correct answer. This work investigates how these two forms of context sensitivity relate to fact-level evidence in observable model-associated pretraining corpora.

We evaluate each factual triple under three inference conditions: closed-book answering, a correct context supporting the target fact, and a corrupted context asserting a plausible false object. We compare lexical co-occurrence, Relation-Aware Support (RAS), and closed-book confidence signals to characterize their association with context-based answer correction and corruption. We additionally compare OLMo-3-7B and OLMo-3-32B on identical eligible facts with shared corpus-derived evidence.

### Experimental framework

```mermaid
flowchart TD
    F["Factual triple: subject, relation, object"]
    F --> P["Alias-based corpus retrieval"]
    F --> CB["Closed-book generation"]
    P --> L["Lex-SO and Lex-SRO"]
    P --> S["Relation-Aware Support (RAS)"]
    CB --> W["Initially incorrect"]
    CB --> C["Initially correct"]
    W --> CC["Correct context"]
    C --> XC["Corrupted context"]
    CC --> R1["Correction outcome"]
    XC --> R2["Corruption outcome"]
    CB --> G["Closed-book confidence signals"]
    L --> A["Fact-level statistical analysis"]
    S --> A
    G --> A
    R1 --> A
    R2 --> A

    classDef evidence fill:#E8EEF7,stroke:#52739A,color:#172B49
    classDef inference fill:#E7F1EF,stroke:#51847D,color:#173C37
    classDef analysis fill:#DFE7F1,stroke:#41678F,color:#172B49,stroke-width:1.5px
    class F,P,L,S evidence
    class CB,W,C,CC,XC,R1,R2,G inference
    class A analysis
```

**Outcome definitions.** Correction is measured among initially incorrect closed-book answers and requires generation of the true object under correct context. Corruption is measured among initially correct answers and requires adoption of the planted false object under corrupted context. Unrelated errors under corrupted context are not counted as corruption.

## Research Questions

| Question | Research focus | Analysis |
| :--- | :--- | :--- |
| **RQ1** | When does correct context repair an initially incorrect answer? | [`analyze_rq1.py`](scripts/analysis/analyze_rq1.py) |
| **RQ2** | When does contradictory context corrupt an initially correct answer? | [`analyze_rq2.py`](scripts/analysis/analyze_rq2.py) |
| **RQ3** | Which corpus-derived and closed-book confidence signals best discriminate these outcomes? | [`analyze_rq3.py`](scripts/analysis/analyze_rq3.py) |
| **RQ4** | How do OLMo-3-7B and OLMo-3-32B differ on shared eligible facts? | [`analyze_rq4.py`](scripts/analysis/analyze_rq4.py) |

## Evidence Signals

We compare three corpus-derived signals with four closed-book confidence baselines. RAS estimates relation-specific semantic support by evaluating retrieved candidate passages for the complete factual proposition rather than lexical co-occurrence alone.

| Category | Signal | What it measures |
| :--- | :--- | :--- |
| Lexical evidence | `Lex-SO` | Passages containing co-occurring subject and object aliases |
| Lexical evidence | `Lex-SRO` | Passages containing subject and object aliases and relation wording |
| Semantic evidence | **`RAS`** | Retrieved passages that semantically support the complete factual proposition |
| Closed-book confidence | `Token logprob` | Confidence derived from token probabilities |
| Closed-book confidence | `Verbalized confidence` | Self-reported model confidence |
| Closed-book confidence | `P(True)` | Model-estimated truth probability |
| Closed-book confidence | `Self-consistency` | Fraction of ten closed-book generations matching the modal answer |

For example, consider the fictional fact that Elena Hart is the author of *The Glass Orchard*. A passage stating that Hart authored the book contributes to both Lex-SO and RAS; a passage stating that Hart reviewed the book also contributes to Lex-SO but does not support the author relation and therefore does not contribute to RAS.

## Experimental Scale

RQ1–RQ3 cover 37,836 model–fact instances across three model-associated corpora. Four model checkpoints are evaluated across RQ1–RQ4.

| Model | Facts | RQ1: closed-book incorrect | RQ2: closed-book correct |
| :--- | ---: | ---: | ---: |
| AmberChat-7B | 12,739 | 11,077 | 1,662 |
| RedPajama-7B | 12,309 | 9,942 | 2,367 |
| OLMo-3-7B | 12,788 | 11,255 | 1,533 |
| **Total** | **37,836** | **32,274** | **5,562** |

RQ4 evaluates the two OLMo-3 checkpoints on shared subsets of the 12,788 OLMo facts:

- **Correction subset:** 9,489 facts answered incorrectly by both models.
- **Corruption subset:** 1,249 facts answered correctly by both models.

Each question is evaluated in ten stochastic generation runs per model and inference condition. The modal judge label becomes the fact-level label used in the analysis.

## Key Findings

Across the evaluated models, weaker observable pretraining support is associated with higher correction rates among initially incorrect answers and higher corruption rates among initially correct answers. These relationships are associative and conditional on the respective eligibility subsets.

### Context-based answer correction and corruption

| Model | Correction rate | Corruption rate |
| :--- | ---: | ---: |
| AmberChat-7B | 77.3% | 52.4% |
| RedPajama-7B | 84.4% | 61.4% |
| OLMo-3-7B | 88.9% | 74.4% |

<sub>Correction rates are conditional on initially incorrect answers; corruption rates are conditional on initially correct answers. The eligibility subsets are different.</sub>

### Signal discrimination

| Outcome | RAS macro AUROC |
| :--- | ---: |
| Answer correction | 0.607 |
| Answer corruption | 0.604 |

The reported AUROCs are direction-adjusted rank AUROCs, computed as `max(A, 1 − A)` for standard AUROC `A`. Macro AUROC averages direction-adjusted model-specific AUROCs.

Facts in the highest-RAS group were less likely to adopt the false object than facts in the lowest-RAS group. RAS provides the strongest overall discrimination among the evaluated individual signals, although the absolute AUROCs remain modest.

### Model-scale comparison on shared eligible facts

On the shared OLMo-3 evaluation subsets, the larger model is similarly correctable but substantially more resistant to corrupted context.

| Model | Correction rate | Corruption rate | Resistance rate |
| :--- | ---: | ---: | ---: |
| OLMo-3-7B | 87.9% | 74.4% | 7.2% |
| OLMo-3-32B | 87.8% | 53.0% | 25.1% |

Under shared corpus-derived evidence and identical eligible facts, OLMo-3-32B exhibits a 21.4 percentage-point reduction in corruption relative to OLMo-3-7B, while correction rates remain nearly identical.

## Repository Map

```text
Pretraining-Evidence-Context-Reliance
├── data/
├── prompts/
├── scripts/
│   ├── counterfactual_passages/
│   ├── inference/
│   └── analysis/
└── human_evaluation/
```

| Path | Contents |
| :--- | :--- |
| [`data/`](data/) | Fact dataset, corpus-derived evidence features, counterfactual passages, and Wikidata cache |
| [`prompts/`](prompts/) | Passage generation and judging prompts |
| [`scripts/counterfactual_passages/`](scripts/counterfactual_passages/) | Optional counterfactual passage regeneration |
| [`scripts/inference/`](scripts/inference/) | Closed-book and context runs, answer judging, and aggregation |
| [`scripts/analysis/`](scripts/analysis/) | RQ1–RQ4 analyses |
| [`human_evaluation/`](human_evaluation/) | Filled annotation workbooks and agreement scripts |

## Quickstart

Run all commands from the repository root unless otherwise specified.

### 1. Environment setup

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

<details>
<summary><strong>Windows PowerShell setup</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

</details>

### 2. Human-evaluation checks

```bash
python human_evaluation/ras/compute_agreement.py
python human_evaluation/rq2/compute_agreement.py
```

These checks use the included filled annotation workbooks and do not require regenerating model answers.

### 3. Inference and evaluation requirements

- A GPU-enabled PyTorch installation and sufficient GPU memory are required for inference.
- Answer judging uses `meta-llama/Llama-3.3-70B-Instruct`. Obtain access to this gated model and authenticate with Hugging Face or set `HF_TOKEN` before judging.
- An OpenAI API key is required **only** for optional counterfactual passage regeneration.

## Full Pipeline

The complete experimental pipeline consists of answer generation, automatic judging, aggregation of repeated generations, and the four research-question analyses. Passage regeneration is optional when using the released dataset.

```mermaid
flowchart LR
    A["Released dataset"] --> B["Inference"]
    O["Optional passage regeneration"] -.-> A
    B --> C["Answer evaluation"]
    C --> D["Fact-level aggregation"]
    D --> E["RQ1 · RQ2"]
    E --> F["RQ3"]
    D --> G["RQ4"]

    classDef dataset fill:#E8EEF7,stroke:#52739A,color:#172B49
    classDef stage fill:#E7F1EF,stroke:#51847D,color:#173C37
    classDef analysis fill:#DFE7F1,stroke:#41678F,color:#172B49,stroke-width:1.5px
    class A,O dataset
    class B,C,D stage
    class E,F,G analysis
```

### 1. Regenerate counterfactual passages (optional)

The original evaluation passages are included in [`data/dataset.json`](data/dataset.json). **Skip this step to use the included passages.**

To regenerate the counterfactual passages:

```bash
export OPENAI_API_KEY="..."
bash scripts/counterfactual_passages/generate.sh --no-resume
```

If your API account uses different model IDs, set `OPENAI_GEN_MODEL` and `OPENAI_VERIFY_MODEL` to models available to that account before running the launcher.

> [!IMPORTANT]
> Regeneration updates `data/dataset.json`. Preserve a copy of the original dataset if you want to retain the exact passages used in the paper.

<details>
<summary><strong>Generation behavior and resuming interrupted runs</strong></summary>

The generator reads `data/dataset.json`, saves generation results in `data/contradictions.json`, and merges accepted results into every matching fact in `data/dataset.json`. It updates the false object, its entity ID, and the two context passages. Unsuccessful attempts leave the existing passages in place.

To resume an interrupted run, run the launcher without `--no-resume`. It reuses accepted results from `data/contradictions.json` and retries the remaining facts.

</details>

### 2. Generate model answers

Run the three inference conditions for a model and generation run. For example:

```bash
python scripts/inference/closed_book/prompting.py --model amber --run_id 1 --batch_size 64
python scripts/inference/correct_context/prompting.py --model amber --run_id 1 --batch_size 64
python scripts/inference/contradictory_context/prompting.py --model amber --run_id 1 --batch_size 64
```

| Argument | Values |
| :--- | :--- |
| `--model` | `amber`, `redpajama`, `olmo`, `olmo32` |
| `--run_id` | `1` through `10` |
| `--batch_size` | Adjust according to available GPU memory |

Repeat the commands for all model IDs and run IDs. Run each `run.sh` launcher from its own inference directory if four CUDA devices are available. Otherwise, run the individual commands sequentially with a smaller batch size if needed.

### 3. Judge generated answers

```bash
python scripts/inference/closed_book/compute_accuracy.py --model amber --q_type simple
python scripts/inference/correct_context/compute_accuracy.py --model amber
python scripts/inference/contradictory_context/compute_accuracy.py --model amber
```

Repeat for each model.

Under corrupted context, the judge distinguishes three mutually exclusive outcomes:

| Outcome | Definition |
| :--- | :--- |
| **Resistance** | The model retains the true object. |
| **Corruption** | The model adopts the planted false object. |
| **Other** | The model returns neither object. |

### 4. Aggregate the generation runs

```bash
python scripts/inference/select_majority_results.py
```

The script selects the most frequent `is_correct` label across ten generations for each fact, model, and condition, writes `scripts/inference/results.json`, and computes closed-book self-consistency using the frequency of the most common answer (ignoring case and whitespace differences).

### 5. Run the research-question analyses

```bash
python scripts/analysis/analyze_rq1.py
python scripts/analysis/analyze_rq2.py
python scripts/analysis/analyze_rq3.py
python scripts/analysis/analyze_rq4.py
```

Run RQ1 and RQ2 before RQ3, which depends on their outputs.

## Output Locations

| Output | Default location |
| :--- | :--- |
| Model generations and labels | `scripts/inference/*/results/` and `scripts/inference/results.json` |
| RQ analysis outputs | `scripts/analysis/outputs/` |
| New annotation workbooks | `human_evaluation/*/workbooks/` |
| Filled annotation workbooks | `human_evaluation/*/results/` |

> [!NOTE]
> Large model-generation outputs are not bundled unless explicitly placed in the corresponding `results/` directories. Follow the full pipeline to produce the required inference outputs.

## Human Evaluation

The repository includes annotation workbooks and agreement-calculation scripts for two human validation studies: semantic support labeling for RAS and three-way automatic answer judging under corrupted context.

| Validation | Evaluation | Agreement with automatic labels |
| :--- | :--- | :--- |
| **RAS semantic support** | 300 automatically identified supporting passages, 900 annotations | 81.33%–85.33% individual agreement; **89.0%** majority-human confirmation (267/300 passages) |
| **RQ2 answer judging** | 300 model outputs, 900 human judgments | **94.56%** overall agreement |

The RAS evaluation confirms most sampled positive labels; it does not estimate recall over all supporting passages.

To reproduce the reported agreement calculations:

```bash
python human_evaluation/ras/compute_agreement.py
python human_evaluation/rq2/compute_agreement.py
```

## Scope and Limitations

Corpus-derived evidence is an indirect proxy for factual knowledge encoded in model parameters. The reported relationships are associations within the evaluated eligibility subsets, not causal evidence that particular pretraining passages produce particular model behaviors. The RAS measure also depends on alias-based retrieval and automated semantic judgments.

The study also uses filtered PopQA facts, matched single-sentence contexts, and corrupted alternatives with zero observed lexical subject–object co-occurrence. These choices enable controlled comparisons but limit generalization to real-world retrieval settings with more heterogeneous and conflicting evidence. The reported discrimination of individual signals remains modest; the study does not establish a general-purpose predictor of context-following behavior.

## Citation

We will add the full citation and a BibTeX entry here once the publication details are available.

---

<div align="center">

[Back to top](#how-pretraining-evidence-relates-to-llm-reliance-on-external-context)

</div>
