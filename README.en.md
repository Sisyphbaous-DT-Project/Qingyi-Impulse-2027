# Qingyi-Impulse-2027 — QOSP (Qingyi Open Source Project)

[中文](README.md) · [Architecture diagram](docs/figures/architecture.en.png) · [Full checkpoint](https://huggingface.co/shiershuihesaixiliya/Qingyi-Impulse-2027) · [QOSP](https://github.com/Sisyphbaous-DT-Project/open-qingyi)

Developed as part of QOSP, Qingyi-Impulse-2027 adds a 128-dimensional event memory and a shared four-layer loop to the Qwen3 chat model. A separate offline planner revisits earlier estimates, checks their sources and simulates when to share a finding.

![The 768 supported hypotheses, grouped by revision outcome](docs/figures/overview.png)

## Architecture comparison

![Original Qwen3 on the left and Qingyi on the right. Memory enters at one prompt position. Layers 15–18 can run twice. The planner runs separately.](docs/figures/architecture.en.png)

Both models have 28 decoder layers. Optional memory writeback adds a vector before the first layer. Reusing layers 15–18 with separate KV slots brings the total to 32 layer evaluations per token.

[Interactive view](docs/index.html#network) · [Vector diagram](docs/architecture.en.svg)

## Reproduce a correction on CPU

Run these commands from the repository root with Python 3.10 or later. This part uses the standard library alone.

```bash
python examples/study.py
python examples/study.py --mode missing
python examples/study.py --revoke
python benchmarks/replay.py
```

The planner picks evidence from a synthetic directory. The first estimate is 12 × 14 − 165 = +3 seconds. A second source reveals 6 seconds of overlap. The corrected estimate is −3 seconds. The example records the threshold that would reverse this decision, then simulates delivery or cancellation. The benchmark reads scoring keys after running the policy.

![A receipt changes the initial estimate from +3 to -3 seconds](docs/figures/example.png)

## Load the language model

Use Python 3.12 for the reference environment. Install the PyTorch build appropriate to your device, then install the dependencies. The model directory includes the full base weights, memory tensors, readout and tokenizer.

```bash
python -m pip install -r requirements.txt
hf download shiershuihesaixiliya/Qingyi-Impulse-2027 --local-dir ./models/Qingyi-Impulse-2027
python tools/verify.py ./models/Qingyi-Impulse-2027
python examples/model.py ./models/Qingyi-Impulse-2027 --local-code --memory --repeat
python tests/check_model.py ./models/Qingyi-Impulse-2027
```

You can also use the local Python package directly from this checkout.

```python
from transformers import AutoTokenizer
from qingyi_impulse import QingyiImpulseForCausalLM

path = "./models/Qingyi-Impulse-2027"
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = QingyiImpulseForCausalLM.from_pretrained(
    path, dtype="auto", local_files_only=True
).eval()
model.check_impulse()
reply = model.generate_impulse(
    tok, [{"role": "user", "content": "What is a cache? Answer in one short sentence."}],
    repeat=True, thinking=False, temperature=0, max_new_tokens=96,
)
print(reply.text, reply.reason)
```

The token budget covers reasoning and the final answer. The research decoder can run to EOS or the context boundary. Standard `generate()` uses the native Qwen chat path.

## Single-item comparisons

We generated 1,440 responses on an RTX 3090 across 80 synthetic Chinese task families. The evaluation used 288 runs for calibration and 1,152 for confirmation.

| Control | Field scored per response | Change in correct responses | Change in explicit answers |
|---|---|---:|---:|
| Qwen thinking mode | Whether to proceed | **+14.06 pp** | +28.52 pp |
| Shared four-layer loop | Whether two records count the same work | **+4.69 pp** | +5.08 pp |

Each comparison uses the same 64 independent confirmation families under the standard prompt. Two conditions per family and four combinations of the other controls yield 512 responses per side. Differences are measured in percentage points with the control on versus off. The loop uses shared weights, separate KV slots and a 0.5 residual mix per pass.

[Evaluation details](docs/RESULTS.md)

## Offline study

The planner uses a probability table and explicit task rules to select evidence from a local archive. It passed all 384 paired checks across 2,304 synthetic scenarios. Among 768 retained hypotheses, 256 recommendations changed after the planner checked for overlap.

![Recommendations before and after checking the ledger](docs/figures/revision.png)

![Token counts across eight configurations and sixteen calibration families](docs/figures/ablation.png)

The [offline report](docs/index.html) is self-contained. Download it before opening it in a browser.

Licensed under [Apache-2.0](LICENSE). See the [notice](NOTICE) for the original Qwen weights, tokenizer and downstream changes.
