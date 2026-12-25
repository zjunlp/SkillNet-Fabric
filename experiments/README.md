# Reproducing SkillFabric at AAAI-27

Use `skillfabric-repro` to [recompute the paper results](#recompute-the-results) from released records or [run new experiments](#run-new-experiments) with the same benchmark inputs. Only new runs need model credentials.

## Install

Run these commands from the [repository root](../README.md) on Linux with Python 3.12. If you already have an active virtual environment, start with the install command.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -e ./experiments
```

### Download the dataset

```bash
skillfabric-repro download
```

The downloader uses the current `main` branch of the [Hugging Face dataset](https://huggingface.co/datasets/zjunlp/SkillNet-Fabric). It resolves the branch once, checks the archives against that commit's manifest and prints the commit ID in `revision`. To repeat a download, pass `--revision <commit>`.

The default destination is `experiments/hf-skillnet-fabric/`. Allow about 35 GB for the extracted files and additional space for the Hugging Face cache. To install another version alongside an existing copy, pass `--artifact-root` with an empty destination.

**Already have the dataset?** Skip the download. Point `--artifact-root` at the folder containing `data/`, `graphs/` and `runs/` on each command.

```bash
skillfabric-repro report skillrouter --artifact-root /path/to/hf-skillnet-fabric
```

## Recompute the results

Start with Table 1 or save all five experiments in one JSON file. Both commands run offline.

```bash
skillfabric-repro report skillrouter
skillfabric-repro report > paper-results.json
```

### Tables and figures

Each experiment name works with `report`, `verify` and `run`. The last column lists fields under `results.<experiment>` in the report.

| Paper | Experiment | Measure | JSON fields |
| --- | --- | --- | --- |
| Table 1 | `skillrouter` | SkillFabric Recall and FullCoverage at K = 5 and 10 | `table_1` |
| Table 2 | `skillsbench` | Mean verifier reward by executor and difficulty | `table_2_percent` |
| Table 3 | `agentskillos` | Bradley–Terry scores by skill pool | `table_3` |
| Table 4, Figure 3 | `ablation` | Wiki variant scores and Explorer tokens per task | `table_4`, `figure_3_tokens_per_task` |
| Figure 4 | `localization` | Candidate coverage, final coverage and exploration cost | `figure_4` |

For example, read the SkillFabric row at K = 10 from the saved report.

```python
import json
from pathlib import Path

results = json.loads(Path("paper-results.json").read_text())["results"]
row = results["skillrouter"]["table_1"]["K10"]
print(f"Recall {row['recall_at_b_mean']:.2f}%")
print(f"FullCoverage {row['full_coverage_at_b_mean']:.2f}%")
```

The released runs give **72.11% Recall** and **55.56% FullCoverage**. The [dataset guide](https://huggingface.co/datasets/zjunlp/SkillNet-Fabric) shows where to find the individual task records.

### Verify the results

Check all five experiments or select one by name.

```bash
skillfabric-repro verify
skillfabric-repro verify skillrouter
```

`verify` checks the selected experiment records and compares recomputed metrics with the reports in the same dataset. The paper dataset has 47 reports, listed under `verified_reports`. A failed check exits with status 2 and identifies the problem on stderr.

## Run new experiments

Preview the workloads and [model configurations](configs) before starting a batch. A dry run reads the dataset locally and makes no model calls.

```bash
skillfabric-repro run all --dry-run --run-id preview
```

| Experiment | Work scheduled |
| --- | --- |
| `skillrouter` | 450 routes across 75 tasks, two budgets and three runs |
| `skillsbench` | 2,610 trials across 87 tasks, five methods and two executors |
| `agentskillos` | 180 SkillFabric executions and pairwise comparisons with three archived baselines |
| `ablation` | 150 executions across five Wiki variants on 30 shared tasks |
| `localization` | 1,350 routes across 75 tasks, six candidate pools and three Explorers |

### Configure the runtime

Install the extras for the experiments you plan to run. The command below installs all three benchmark adapters. Localization uses the SkillRouter adapter, and the Wiki ablation uses AgentSkillOS.

```bash
python -m pip install -e './experiments[skillrouter,skillsbench,agentskillos]'
python -m pip check
cp -n .env.example .env
```

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in `.env` using the [example settings](../.env.example). The Responses endpoint must support the models and reasoning settings in the [experiment profiles](configs).

| Experiment | Additional requirements |
| --- | --- |
| All three main benchmarks | Set `EMBEDDING_API_KEY` and `EMBEDDING_BASE_URL` for BGE-M3. The released indexes use `EMBEDDING_MODEL=openai/bge-m3` and `EMBEDDING_DIMENSION=1024`. |
| SkillRouter and localization | The Codex SDK includes its executable. Set `CODEX_BIN` to use a different installation. |
| SkillsBench | Codex SDK, BenchFlow 0.6.3, Docker with Compose, access to task images and `codex-acp` inside task containers. The provider must report token usage. |
| AgentSkillOS and ablation | Claude Agent SDK and Anthropic Messages support on the same service. Install LibreOffice and FFmpeg with `ffprobe`. For Chromium, run `python -m playwright install --with-deps chromium`. |

### Launch a batch

The following command runs the full SkillRouter experiment. Replace `skillrouter` with another experiment name or `all` and choose a new run ID for each batch.

```bash
skillfabric-repro run skillrouter --run-id routing-01 --env-file .env
```

The runner writes to `experiments/outputs/<run-id>/`. Set `--output-root` to store batches elsewhere. Keep the output directory separate from the dataset and allow space for graph copies and task workspaces.

| Path | Contents |
| --- | --- |
| `batch.json` | Run settings, input checksums, code revision, software versions and progress |
| `work/` | Graph copies, task Wikis, checkpoints and execution traces |
| `runs/` | Verified results in the same layout as the released runs |

### Resume and inspect a batch

After an interruption, repeat the original command with `--resume`. The runner checks the inputs against the batch's own `batch.json`. Use a new run ID when changing the inputs, code, configuration or software versions.

```bash
skillfabric-repro run skillrouter --run-id routing-01 --env-file .env --resume
```

For the Wiki ablation, add `--retry-ablation-infrastructure` to a resume command to archive and retry tasks classified as infrastructure failures.

To score your own batch, pass its `runs/` directory to both commands. Keep using `--artifact-root` if your dataset is in a custom location.

```bash
skillfabric-repro report skillrouter --runs-root experiments/outputs/routing-01/runs
skillfabric-repro verify skillrouter --runs-root experiments/outputs/routing-01/runs
```

## Development

The [CLI](src/skillfabric_experiments/cli.py) dispatches to the [downloader](src/skillfabric_experiments/release.py), [batch runner](src/skillfabric_experiments/batch.py) and [offline scorer](src/skillfabric_experiments/report.py). All experiments use prebuilt graphs. To prepare the SkillRouter and SkillsBench corpus manifests separately, run the following commands.

```bash
skillfabric-graph-build prepare-corpora --corpus-root experiments/hf-skillnet-fabric/data
skillfabric-graph-build --help
```

Run the test suites and static checks from the repository root. Tests that read the dataset look for it in `experiments/hf-skillnet-fabric/`.

```bash
python -m pip install -e '.[dev]' -e './experiments[skillrouter,skillsbench,agentskillos,dev]'
python -m pytest -q tests experiments/tests
ruff check src tests experiments/src experiments/tests
ruff format --check src tests experiments/src experiments/tests
```
