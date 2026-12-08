# Internal Computational Patterns of a Large Language Model Across Reasoning Prompting Strategies

## Research overview

This repository accompanies the manuscript *Internal Computational Patterns of a Large Language Model Across Reasoning Prompting Strategies*. It contains the research code and archived computational profiles, distance summaries, and figures. The study compares how three prompting strategies are associated with changes in one model's recorded residual streams and final-answer logits on Indonesian mathematics questions.

## Research questions

1. How do distances between computational profiles vary within and across prompting strategies, including when the underlying question is held constant?
2. Which pairs of prompting strategies have the closest profiles on matched questions?
3. Which residual-stream and final-answer logit feature groups contribute to the distance differences, and how sensitive are those differences to excluding selected groups?

## Experimental design

The archived input contains 200 distinct questions, with 100 labeled `Aritmetika` (arithmetic) and 100 labeled `Relasi/perbandingan` (relations or comparisons). Each question is used once under each strategy, yielding 600 responses and 600 profiles. The JSONL records contain `id`, `question`, `task`, `task_original`, `book`, and `page`.

| Strategy | Instruction |
| --- | --- |
| `direct` | Provide the final answer. |
| `cot` | Solve the question step by step to obtain the final answer. |
| `structured` | Plan the solution first, then solve the question to obtain the final answer. |

The user instructions are written in Indonesian and use the same question text under all three strategies. The system prompt is `You are a helpful assistant.` The pipeline records one greedy generation per question and strategy. The archived feature manifest reports EOS termination for all 600 responses. Reviewed final-answer spans cover all 600 responses, including 568 labeled `correct` and 32 labeled `wrong`. Both labels are included in the computational profiles.

## Model and recording configuration

The model, tokenizer, and generation configuration are loaded at revision `d1e200fcf95ef0d4326873ddf63e5562d5f1fdbb` of `Qwen/Qwen2.5-7B-Instruct`. The recorder uses `HookedTransformer.from_pretrained_no_processing` in evaluation and inference mode, with the tokenizer's chat template and generation prompt. TransformerLens BOS prepending is disabled. [Pinned Hugging Face checkpoint](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/d1e200fcf95ef0d4326873ddf63e5562d5f1fdbb)

| Setting | Recorded configuration |
| --- | --- |
| Architecture | 28 layers, hidden size 3,584, output vocabulary size 152,064 |
| Hardware and precision | `cuda:0`, NVIDIA GeForce RTX 4090, 23.52 GiB reported VRAM, PyTorch BF16 |
| Decoding | Batch size 1, greedy argmax with KV cache, up to 1,024 new tokens per strategy |
| Stop condition | EOS token IDs `151645` or `151643`, or the new-token cap |
| Determinism | Seed 0, deterministic PyTorch algorithms, TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| Thread settings | Four PyTorch intra-op threads and one inter-op thread. OpenMP and MKL are set to four threads. |
| Recorded software | `torch==2.7.1+cu126`, CUDA 12.6, `transformers==4.52.4`, `transformer-lens==2.16.1` |

The recorder saves post-block residual activations from `blocks.{layer}.hook_resid_post` and the next-token logit vector at each decoding step. For a prompt of length $N$ and a generation of length $T$, including EOS when emitted, the residual tensor is $28 \times (N+T-1) \times 3584$ and the logit tensor is $T \times 152064$. Residual storage includes the full prompt and the generated tokens fed back into the model. Decoding step $j$ (zero-based) uses the residual at position $N-1+j$. Hardware details come from the recording logs and the recorded software versions come from metadata embedded in all 600 archived feature files.

## Repository structure

| Path | Contents |
| --- | --- |
| [`scripts/`](scripts/) | Recording, extraction, annotation alignment, profile construction, and analysis scripts |
| `data/` | Question JSONL, reviewed candidates, and mapped final-answer spans kept locally for redistribution review |
| [`results/`](results/) | Raw and normalized profile CSVs, distance matrix and statistics, and tables in `results/additional_analysis/`. The text-bearing answer-token CSV is kept locally. |
| [`figures/`](figures/) | Main ECDF and supplementary figures in `figures/additional_analysis/` |
| `output/` | Local recordings under `output/final/` and extracted tensors and manifest under `output/features/` |
| `logs/` | Local experimental logs and historical answer-alignment diagnostics |
| [`requirements.txt`](requirements.txt), [`requirements-analysis.txt`](requirements-analysis.txt) | Recording and CPU analysis dependencies |

## Installation

The original requirements specify Python 3.11 for the recording environment. Create and activate a virtual environment before installing packages. The following is a Bash example. On Windows, use `py -3.11 -m venv .venv` followed by `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

For CSV-based analysis (steps 6–9), install the CPU requirements. The command below selects the renderer identified in the archived main ECDF. For the supplementary figures, use a separate environment with the same requirements and replace the Matplotlib pin in the command with `matplotlib==3.10.8`. The requirements retain the original NumPy pin. The historical pandas and SciPy versions are unverified, so those entries are unpinned.

```bash
python -m pip install -r requirements-analysis.txt "matplotlib==3.11.2"
```

For CPU tensor processing (steps 2–5), also install the CPU build of PyTorch on Linux or Windows. Step 3 needs `transformers==4.52.4` to load the pinned tokenizer. Step 5 needs pandas, included in the CPU requirements. [PyTorch 2.7.1 installation instructions](https://pytorch.org/get-started/previous-versions/#v271)

```bash
python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "transformers==4.52.4"
```

For GPU recording (step 1), use a separate environment with a BF16-capable CUDA GPU and a driver compatible with the CUDA 12.6 PyTorch build. Install that build first, then the remaining pinned requirements. The original `pyarrow` pin is retained for provenance. The supplied scripts use CSV and do not import PyArrow. [PyTorch 2.7.1 installation instructions](https://pytorch.org/get-started/previous-versions/#v271)

```bash
python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## Execution pipeline

Run commands from the repository root. The scripts resolve default paths against that root. An explicitly supplied relative CLI path is resolved from the current working directory. Use a separate checkout or copy for regeneration because the scripts write to their default output paths. The tables and figures can be inspected directly in `results/` and `figures/`. With the archived `profiles.csv`, CPU reproduction can begin at step 6.

| Step | Command | Required inputs | Outputs |
| --- | --- | --- | --- |
| 1. Record | `python scripts/record.py` | `data/questions.jsonl`, pinned model and tokenizer, BF16 CUDA GPU | `output/final/<strategy>/<question_id>.pt` |
| 2. Extract | `python scripts/extract.py` | Question JSONL and [raw recordings](#raw-dataset-availability) in `output/final/` | `output/features/<strategy>/<question_id>.pt` and `output/features/manifest.csv` |
| 3. Align final answers | `python scripts/identify_answers.py` | `data/answer_candidates_mapping.csv`, extracted tensors, pinned tokenizer | `data/answer_spans.csv` on success, or `logs/answer_spans.errors.csv` for row-level mapping failures with the default span path |
| 4. Export answer-token features | `python scripts/select_answer_features.py` | Mapped spans and extracted tensors | `results/answer_token_features.csv`. This is a separate output used for inspecting answer tokens. |
| 5. Construct profiles | `python scripts/build_profiles.py` | `output/features/manifest.csv`, extracted tensors, and `data/answer_spans.csv` | `results/profiles.csv` |
| 6. Normalize profiles | `python scripts/normalize_profiles.py` | `results/profiles.csv` | `results/profiles_normalized.csv` |
| 7. Compute distances | `python scripts/compute_distances.py` | `results/profiles_normalized.csv` | `results/distance_matrix.csv` |
| 8. Summarize distances | `python scripts/analyze_distances.py` | Normalized profiles and distance matrix | `results/distance_statistics.csv`, `results/overlap_coefficient.csv`, and `figures/distance_ecdf.png` |
| 9. Supplementary analysis | `python scripts/analyze_additional.py` | Raw and normalized profiles from steps 5–6 | CSVs in `results/additional_analysis/` and PNGs in `figures/additional_analysis/` |

Step 2 can accept an existing `--answer-spans` CSV to embed answer features, but the archived extraction used its default and computed logits for every generated token. Step 3 uses reviewed response substrings and matches token boundaries by decoding prefixes of the original generated IDs with the pinned tokenizer. Span bounds use one-based inclusive decoding steps. Step 5 reads the span CSV and indexes the tensors directly, so step 4 is optional for the main analysis. Step 9 computes its own distances and can run after step 6.

## Extracted features

Let $P=N+T-1$ and let $h_{\ell,p}$ be the post-block residual vector at layer $\ell$ and position $p$. Residual features are computed in FP32 from the stored BF16 tensors. Cosine distance is $1-\operatorname{cosine\_similarity}$, with the similarity clamped to $[-1,1]$.

| Feature | Definition | Extracted shape | Profile dimensions |
| --- | --- | --- | ---: |
| `R1` | Euclidean norm of each residual vector | $28 \times P$ | 280 |
| `R2` | Cosine distance between adjacent layers at each position | $27 \times P$ | 270 |
| `R3` | Cosine distance between consecutive decoding prediction states in the same layer | $28 \times (T-1)$ | 280 |
| `R4a` | Signed change in residual norm from the earlier layer to the later layer, for layer pairs $(1,14)$ and $(14,28)$ | $2 \times P$ | 20 |
| `R4b` | Cosine distance for the same two layer pairs | $2 \times P$ | 20 |
| `L1` | Logit of the emitted token at each decoding step | $T$ | 1 |
| `L2` | One plus the number of strictly higher logits, so ties share rank | $T$ | 0 |
| `L3` | Emitted-token logit minus the highest logit among all other tokens | $T$ | 1 |

Layers in the table use one-based numbering. The extractor checks that the emitted token matches the argmax, so `L2` is always 1 under the recorded greedy decoding. It is available in the per-token export and omitted from the computational profile.

## Computational profile construction

For each EOS-terminated response, the builder takes the $T-1$ prediction positions for non-EOS tokens in `R1`, `R2`, `R4a`, and `R4b`, beginning at the final prompt position. It takes the first $T-2$ transitions for `R3`, thereby excluding the transition into the EOS prediction state. Each feature's time axis is split using `torch.tensor_split` into ten contiguous segments. The builder averages within segments, then flattens each layer or layer-pair by segment array. It averages `L1` and `L3` separately over the annotated final-answer tokens.

The resulting profile contains 872 numeric dimensions in the order `R1`, `R2`, `R3`, `R4a`, `R4b`, `L1`, and `L3`. The CSV has 600 rows and 875 columns, including `question_id`, `strategy`, and `task`. Since `R4a` is computed from differences in `R1` and averaged over the same segments, the supplementary analysis includes a sensitivity check that omits `R4a`.

## Normalization and distances

For each feature coordinate, the normalization code calculates the mean and population standard deviation over all 600 profiles in FP64 and computes the z-score. It divides each standardized coordinate in group $g$ by $\sqrt{d_g}$, where $d_g$ is the number of coordinates in that group. In squared Euclidean distance, this weighting makes each group's contribution equal to the mean squared difference between its standardized coordinates. SciPy computes Euclidean distances across the weighted vectors, yielding a symmetric $600 \times 600$ matrix and 179,700 unique off-diagonal pairs.

## Statistical analysis

The main script summarizes the unique pairs using descriptive statistics and empirical cumulative distribution functions (ECDFs). It distinguishes within-strategy pairs (`Intra`), all between-strategy pairs (`Inter`), and the subsets of `Inter` with matching and different questions. The overlap coefficient is the sum of the binwise minima of two normalized histograms. The main analysis compares `Intra` with each of the three between-strategy groups using common bins of width 0.2.

The supplementary analysis reports strategy-wise mean profiles and final-answer logit distributions, different-question distance gaps by feature group, matched and unmatched comparisons of strategy pairs, and within-strategy distances. Feature-group overlaps are evaluated at bin widths 0.025, 0.05, and 0.1. It also reports each group's share of the difference in **mean squared distance** between the different-question inter-strategy group and the intra-strategy group. Sensitivity analyses compute Euclidean distances after omitting `R4a`, both logit groups, or all three, retaining the archived normalization for the included groups. These analyses are descriptive. Pairwise distances share responses, so they cannot be interpreted as independent observations.

## Main findings

The following values are taken from the archived CSVs and rounded for display.

| Pair group | Unique pairs | Mean distance | Overlap with `Intra` |
| --- | ---: | ---: | ---: |
| `Intra` | 59,700 | 3.4549 | — |
| `Inter` | 120,000 | 3.7178 | 0.8624 |
| `Inter_same_question` | 600 | 3.0494 | 0.7358 |
| `Inter_different_question` | 119,400 | 3.7212 | 0.8605 |

Between-strategy pairs on different questions had a mean distance 7.71% above the within-strategy mean and substantial distributional overlap (0.8605). Between-strategy pairs on the same question had the lowest mean of the three mutually exclusive pair groups. [Distance statistics](results/distance_statistics.csv) · [Overlap coefficients](results/overlap_coefficient.csv) · [Main ECDF](figures/distance_ecdf.png)

- On matching questions, `cot` and `structured` had the smallest mean distance (2.6343), followed by `direct` and `cot` (3.1314), then `direct` and `structured` (3.3826). This order held across the four archived feature selections. [Strategy pairs](results/additional_analysis/strategy_pair_distances.csv) · [Sensitivity table](results/additional_analysis/sensitivity.csv)
- `L3` contributed the largest share (25.28%) of the full-profile mean squared-distance gap between different-question inter-strategy pairs and intra-strategy pairs. After omitting `R4a`, `L1`, and `L3`, the different-question inter-strategy mean distance was still 5.72% higher than the intra-strategy mean. [Feature-group distances](results/additional_analysis/feature_group_distances.csv) · [Sensitivity table](results/additional_analysis/sensitivity.csv)

## Reproducibility limitations

- The study uses one model checkpoint, one question set, three specific prompt templates, and one greedy generation per condition. The profiles summarize relative decoding segments and selected answer-token logits. Their distances describe this representation under these conditions.
- The 600 extracted feature files and their manifest are preserved in the local workspace. The original recordings are stored separately in the [Hugging Face archive](#raw-dataset-availability). Regenerating the recordings requires the question text, the pinned checkpoint, and a compatible GPU environment. Changes in hardware or software can affect numerical reproducibility even with deterministic settings.
- The code consumes reviewed candidates and the existing question sample. The workspace contains no scripts that generate the question sample, assign its task labels, construct candidate annotations, or conduct the original correctness review. Both candidate CSVs are preserved locally because some annotation fields differ. The alignment script defaults to `answer_candidates_mapping.csv`.
- The dependency files are not full environment locks. PNG metadata reports Matplotlib 3.11.2 for the main ECDF and 3.10.8 for all supplementary figures. The original pandas and SciPy versions, the exact Python patch release for recording, and a complete snapshot of each analysis environment are unverified.

## Raw Dataset Availability

The raw internal computation recordings are archived in the `llm-reasoning-experiment` Hugging Face Storage Bucket. The original local collection comprised **600 `.pt` files** totaling **86,861,453,464 bytes** (approximately **86.86 GB**). Listing and downloading may require permission from the bucket owner.

### Configure the AWS CLI

Install AWS CLI v2 for your operating system and confirm the installation with `aws --version`. [AWS CLI installation guide](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)

In Hugging Face Access Tokens settings, use **Generate S3 credentials** on a token authorized to read the bucket. Run the command below and enter the generated S3 access key ID and secret access key at the prompts. Set the default region to `us-east-1`. The AWS CLI saves the credentials in `~/.aws/credentials`. Keep that file outside the repository. [Hugging Face S3 credentials](https://huggingface.co/docs/hub/en/storage-buckets-s3#generating-s3-credentials) · [AWS CLI credential settings](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-files.html)

```console
aws configure --profile hf
```

Add or update the `[profile hf]` section in `~/.aws/config`. The endpoint selects the Hugging Face namespace and path-style addressing places the bucket name in the request path. The checksum settings configure compatibility with the Hugging Face S3 gateway. [Hugging Face S3 client configuration](https://huggingface.co/docs/hub/en/storage-buckets-s3#configuring-a-client)

```ini
[profile hf]
region = us-east-1
endpoint_url = https://agungprasetya.s3.hf.co
request_checksum_calculation = when_required
response_checksum_validation = when_required
s3 =
    addressing_style = path
```

### List and download recordings

List all object keys and sizes to identify the recording paths. [AWS CLI `s3 ls`](https://docs.aws.amazon.com/cli/latest/reference/s3/ls.html)

```console
aws --profile hf s3 ls s3://llm-reasoning-experiment/ --recursive --summarize
```

Run the download commands from the repository root. The examples show keys beginning with `direct/`, `cot/`, or `structured/`. If the listing shows these folders under a common prefix, include that prefix in the source URI. For example, for a key `output/final/direct/Q0013.pt`, use `s3://llm-reasoning-experiment/output/final/direct/Q0013.pt` for the individual file and `s3://llm-reasoning-experiment/output/final/` as the recursive source. The local destination stays the same.

To download one recording, create its local strategy directory, such as `output/final/direct/`, and use an exact key from the listing. This example places a `direct` recording where the extractor expects it. [AWS CLI `s3 cp`](https://docs.aws.amazon.com/cli/latest/reference/s3/cp.html)

```console
aws --profile hf s3 cp s3://llm-reasoning-experiment/direct/Q0013.pt output/final/direct/Q0013.pt
```

To download the full raw dataset, reserve enough disk space for the original byte total above, plus room for extracted features if you plan to run the extractor. Copy the three strategy directories recursively, using the shared source prefix identified in the listing. The copy preserves paths relative to that prefix. [AWS CLI recursive copy and filters](https://docs.aws.amazon.com/cli/latest/reference/s3/cp.html)

```console
aws --profile hf s3 cp s3://llm-reasoning-experiment/ output/final/ --recursive --exclude "*" --include "direct/*.pt" --include "cot/*.pt" --include "structured/*.pt"
```

### Verify the local layout

Organize the files under `output/final/` with one directory for each strategy. Keep the recorded question IDs as filenames.

```text
output/final/
├── direct/<question_id>.pt
├── cot/<question_id>.pt
└── structured/<question_id>.pt
```

Check for 200 files per strategy and compare their combined size against the original total above. [`scripts/extract.py`](scripts/extract.py) reads `data/questions.jsonl` and expects a recording for every question ID and strategy. If the files are stored elsewhere, pass the directory containing all three strategy folders with `--raw`. Both `output/` and `*.pt` are covered by [`.gitignore`](.gitignore).

### Reproduction entry points

| Available inputs | Pipeline stages |
| --- | --- |
| Raw recordings and `data/questions.jsonl` | Step 2 extracts features from the saved recordings. Step 1 is needed only to generate recordings again. |
| Extracted feature tensors and the corresponding annotation inputs | Steps 3–5 align final answers, export answer-token features, and construct profiles. |
| `results/profiles.csv` alone | Steps 6–9 reproduce normalization, pairwise distances, descriptive statistics, and supplementary analyses and figures with the CPU requirements. |

## Data availability, citation, and licensing

The proposed GitHub release includes the scripts, non-textual profile and distance CSVs, summary tables, and figures. The local files `data/questions.jsonl`, `data/answer_candidates.csv`, `data/answer_candidates_mapping.csv`, `data/answer_spans.csv`, and `results/answer_token_features.csv` contain textbook-derived questions, full model responses, or answer excerpts and are excluded pending copyright and redistribution review. The data preserves book and page fields for provenance. The raw recordings are archived separately as described in [Raw Dataset Availability](#raw-dataset-availability). Locally stored tensors and logs can contain source questions, decoded responses, or machine-specific metadata and are excluded from Git.

The draft [`CITATION.cff`](CITATION.cff) contains the verified title. Before release, add the confirmed software author list required by CFF 1.2.0 and any verified release identifier. Once the manuscript citation is available, cite it alongside the version of the repository used. [Citation File Format 1.2.0 schema guide](https://github.com/citation-file-format/citation-file-format/blob/main/schema-guide.md)

The MIT License is proposed for the original source code, subject to approval from the copyright holders. Licensing of research inputs and text-bearing outputs requires separate clearance. [MIT License](https://opensource.org/license/mit)
