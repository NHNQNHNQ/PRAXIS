# PRAXIS

**A research workspace for biological data analysis, scientific computing and writing.**

[**Open PRAXIS online**](https://www.biopraxis.cn/) · [Run PRAXIS-Suit locally](#run-the-first-example) · [Browse the knowledge library](docs/brain-library.md) · [Read the paper](https://arxiv.org/abs/2605.23169)

## The online workspace

[PRAXIS](https://www.biopraxis.cn/) connects researchers with specialist agents across **13 research fields**. Start with a question or upload a file. The agent retrieves relevant cases and rules, calls available analysis tools and keeps a record of the results for review.

Choose a field yourself or let PRAXIS suggest one. Use **General assistant** to explore a concept, **Interdisciplinary mode** to consider a question from several fields, or **Writing** to turn an existing analysis into a report or manuscript.

<p align="center">
  <a href="https://www.biopraxis.cn/">
    <img src="assets/praxis-workspace.png" width="760" alt="PRAXIS research workspace showing the 13 research fields and four work modes">
  </a>
</p>

If the landing page opens in Chinese, select **English** in the upper right. Sign in or register to enter the workspace.

## PRAXIS-Suit in this repository

PRAXIS-Suit is the standalone Python framework that accompanies the website. It includes 54 editable knowledge records across the same 13 fields. You can follow a calculation from the original inputs to the recorded tool result, resume a session and pass the evidence to another agent. The local examples work without a PRAXIS account.

[Architecture](docs/architecture.md) · [Evidence checks](docs/anti-hallucination.md) · [Python API](docs/API.md) · [Model setup](docs/MODELS.md)

## Run the first example

Use Python 3.10 or later. The examples run locally with the Python standard library. No model account, network service or GPU is required after setup.

```sh
git clone https://github.com/NHNQNHNQ/PRAXIS.git
cd PRAXIS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

The example passes five measurements to a local Python function. Its first output line is the verified tool result.

```json
{"tool": "summarize_numbers", "call_id": "summary-1", "result": {"count": 5, "mean": 10.0, "minimum": 3, "maximum": 21}}
```

Try a different input and inspect the saved session.

```sh
python examples/quickstart.py --values 2 4 9
praxis inspect runs/quickstart.json
```

The new mean is 5. In the checkpoint, look for the input array in `evidence`, the matching `call_id` in `trace`, and the rule IDs under `retrieval` in the inspection output. The local example uses a deterministic model adapter. The Python function computes the statistics from the supplied values.

## Explore the library

The [knowledge directory](knowledge/) contains **54 English records**. Each of the 13 domains has one case, one counterexample, one rule and one skill description. Two shared rules cover missing information and the origin of results.

```python
from praxis import MemoryStore

memory = MemoryStore.from_directory("knowledge")
for hit in memory.search("relative abundance", domain="microbiome"):
    print(hit.record.kind, hit.record.title)
```

These short records adapt selected reporting and evidence principles from the PRAXIS knowledge library. The scenarios and numbers are illustrative. [Browse the 13 topics](docs/brain-library.md) or edit a JSON file to try a different example. Knowledge files travel with the repository and are loaded by path.

## What can I run?

| Goal | Command |
| --- | --- |
| List the domain identifiers | `praxis domains` |
| Resume a checkpoint after one tool round | `python examples/checkpoint_resume.py` |
| Save and reload a handoff for a second role | `python examples/handoff.py` |
| Check the framework and the bundled library | `python -m unittest discover -s tests -v` |

The framework uses one agent loop across all domains. A skill record supplies written guidance. The only bundled executable tool is `summarize_numbers`, enabled for the Omics example. You can [register your own trusted Python functions](docs/API.md) and restrict them by domain.

## Connect a model

After [configuring a compatible endpoint](docs/MODELS.md), run a reference question or request a calculation.

```sh
praxis run "What can a change in relative abundance tell me?" \
  --domain microbiome --memory knowledge --checkpoint runs/reading.json

praxis run "Summarize these numeric measurements: 3, 5, 8, 13, 21" \
  --domain omics --memory knowledge --require-tool summarize_numbers \
  --checkpoint runs/summary.json
```

By default the CLI exposes no tools. With `--require-tool`, the framework returns the matching tool result as JSON. Missing or inconsistent evidence produces a nonzero exit status. See [evidence checks and limitations](docs/anti-hallucination.md).

The endpoint receives the task, selected context and any tool messages. Checkpoints and handoffs can contain the original inputs. Keep them private and use a different checkpoint path for each run you want to preserve.

## Scope and license

This repository provides the standalone reference framework and a selection of knowledge records. The hosted service maintains the full knowledge library, private workflows, user accounts and remote computing infrastructure.

- The [framework and knowledge license](LICENSE) allows local non-commercial evaluation. Redistribution, commercial use and service deployment require prior written permission.
- The project documentation is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The earlier showcase code in Git history retains [Apache-2.0](LICENSES/Apache-2.0.txt).

## Related work

[PRAXIS](https://arxiv.org/abs/2605.23169) · [MDAgent](https://arxiv.org/abs/2604.18622) · [Transferable Expertise for Autonomous Agents](https://arxiv.org/abs/2604.12717)
