# RSI Challenge

30 Harbor tasks · 20 CPU · 10 single-GPU (H100 or RTX PRO 6000)

## Setup

Use Linux x86-64, Docker and Python 3.12. GPU tasks also need NVIDIA Container Toolkit and a CUDA 12.8 compatible driver.

```bash
git clone https://github.com/bochencs/rsi-challenge.git
cd rsi-challenge
python3.12 -m venv .venv
source .venv/bin/activate
pip install harbor==0.28.0 -r requirements-data.txt
python run.py W3-CL01 -a nop             # starter check, no model key
```

## Run

Configure your agent credentials on the host. Set `MODEL` to a Harbor model ID such as `openai/gpt-5`. The default agent is Codex.

```bash
python run.py W3-CL01 -m "$MODEL" --seconds 600
python run.py C6 -m "$MODEL" --effort high -k 3
python run.py GPU -m "$MODEL" --dry-run
```

Pass a [task ID](catalog.json), paper group (`C6`, `ID11`, `OOD7`, `P20`, `P3`) or filter (`CPU`, `GPU`, `open`, `constrained`, `all`). Runs are sequential. Results go to `jobs/`. Unsupported GPUs are skipped.

## Experiment shortcuts

| Command | Default settings |
| --- | --- |
| `./experiments.sh effort -m "$MODEL"` | P20 · low, medium, high, xhigh |
| `./experiments.sh time -m "$MODEL"` | C6 · 10, 30, 60 minutes per trial |
| `./experiments.sh repeats -m "$MODEL"` | C6 · 16 trials per task |
| `./experiments.sh ood -m "$MODEL"` | OOD7 · 3 trials per task |
| `./experiments.sh turns -m "$CLAUDE_MODEL"` | C6 · 8 and 16 Claude Code turns |
| `./experiments.sh budget -m "$CLAUDE_MODEL"` | C6 · $1 and $5 per Claude Code trial |

Set `CLAUDE_MODEL` to a supported Anthropic model ID. Agent turns may include multiple edits. The shortcuts use the paper’s task groups and score the final submission. Use `GROUP` to narrow a sweep and `--dry-run` to preview it without downloads or model calls.

```bash
GROUP=W5-FI04 ./experiments.sh effort -m "$MODEL" --dry-run
python run.py OOD7 -a claude-code -m "$CLAUDE_MODEL" --turns 8 --budget-usd 2 --seconds 900
```

## Data

Inputs download per task from [Hugging Face](https://huggingface.co/datasets/bochencs/rsi-challenge-data) or upstream. To prefetch, run `python prepare.py TASK_ID`. [MovieLens](https://grouplens.org/datasets/movielens/1m/) (D-R02) and [MSLR](https://www.microsoft.com/en-us/research/project/mslr/) (W6-R03) use local rebuild scripts. Upstream terms apply. Keep verifier data outside the agent workspace.
