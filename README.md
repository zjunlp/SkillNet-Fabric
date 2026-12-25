# SkillFabric

**SkillFabric: Weaving Task-Specific Wikis for Agentic Skill Routing** · AAAI-27

Chen Jiang, Tianxiang Ma, Hongyi Liu, Yifei Ren, Yuqi Zhu, Zhiyu Li, Ningyu Zhang

[Quickstart](#quickstart) · [Reproduce the paper](experiments/README.md) · [Hugging Face dataset](https://huggingface.co/datasets/zjunlp/SkillNet-Fabric) · [Citation](#citation)

SkillFabric selects complementary skills for an agent and prepares a prompt for executing the task. Turning a quarterly report into slides, for example, may require one skill to extract tables, another to check financial metrics and a third to build the deck.

SkillFabric builds a searchable graph from a library of `SKILL.md` files. For each task, it follows links in the graph to collect candidates, alternatives and source files in a **task-specific Wiki**. An agent called the Explorer reads the Wiki, selects skills and explains each choice.

![SkillFabric builds a skill graph once, then creates a Wiki for each task and selects skills from it.](assets/overview.png)

## Quickstart

Clone the repository and create a Python 3.12 environment on Linux. Then choose [your own skills](#route-a-task-with-your-own-skills) or the [paper experiments](#recompute-the-paper-results).

```bash
git clone https://github.com/zjunlp/SkillNet-Fabric.git
cd SkillNet-Fabric
python3.12 -m venv .venv
source .venv/bin/activate
```

### Route a task with your own skills

Install the Codex backend. Run `skillfabric init` to configure your model and embedding services in `.env`.

```bash
python -m pip install -e '.[codex]'
skillfabric init
```

Put each skill in its own folder under `my-skills/`, for example `my-skills/pdf-tables/SKILL.md`. Build the workspace once and reuse it across tasks.

```python
from skillfabric import SkillFabric

fabric = SkillFabric(workspace=".skillfabric", env_file=".env")
fabric.build("my-skills")

task = "Extract financial KPIs from the quarterly report and create slides."
route = fabric.route(task, backend="codex")
print(route.selected_skill_ids)

package = fabric.plan(task, route=route)
print(package.prompt_path)
```

Passing the route to `plan` reuses the selection and writes `execution_prompt.md` for your downstream agent. See the [Python API](src/skillfabric/api.py) or run `skillfabric --help` for the command-line interface.

### Recompute the paper results

The [Hugging Face release](https://huggingface.co/datasets/zjunlp/SkillNet-Fabric) includes the benchmark inputs, five prebuilt graphs and recorded runs. Allow about 35 GB for the extracted files plus space for the download cache. Once downloaded, the records can be scored offline without model credentials.

```bash
python -m pip install -e . -e ./experiments
skillfabric-repro download
skillfabric-repro report skillrouter
```

The [reproduction guide](experiments/README.md) covers existing downloads, verification, all five experiments and new model runs.

## Paper results

**SkillRouter Hard** measures how often the selected skills cover the task requirements. Table 1 reports the mean and sample standard deviation over three runs on 75 tasks, with 79,141 skills in the library.

| Selection budget | Recall (%) | FullCoverage (%) |
| --- | ---: | ---: |
| K = 5 | 66.08 ± 0.63 | 48.00 ± 1.33 |
| K = 10 | 72.11 ± 1.86 | 55.56 ± 0.77 |

**Downstream execution** uses mean verifier reward on 87 [SkillsBench](experiments/src/skillfabric_experiments/skillsbench/report.py) tasks and Bradley–Terry scores on 30 [AgentSkillOS](experiments/src/skillfabric_experiments/agentskillos/report.py) tasks. The last four columns show the three AgentSkillOS pools and their mean.

| Executor | SkillsBench reward (%) | 53 skills | 500 skills | 1,000 skills | Pool mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-5.4-mini | 46.08 | 61.89 | 65.20 | 65.54 | 64.21 |
| GPT-5.6-terra | 66.67 | 90.03 | 78.53 | 80.45 | 83.00 |

[Table and figure index](experiments/README.md#tables-and-figures) · [Experiment configurations](experiments/configs)

## Citation

```bibtex
@inproceedings{jiang2027skillfabric,
  title = {{SkillFabric}: Weaving Task-Specific Wikis for Agentic Skill Routing},
  author = {Jiang, Chen and Ma, Tianxiang and Liu, Hongyi and Ren, Yifei and
            Zhu, Yuqi and Li, Zhiyu and Zhang, Ningyu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## License

The code is released under the [MIT license](LICENSE). Benchmark materials, third-party skills and dependencies retain their upstream terms.
