# Qingyi-Impulse-2027 — QOSP（Qingyi Open Source Project / 开源清漪计划）

**Qingyi-Impulse-2027** 在 Qwen3 聊天主干上加入 128 维事件记忆、按对象回写和四层循环。配套的离线规划器可以沿着来源记录复查旧结论。

[English](README.en.md) · [完整模型](https://huggingface.co/shiershuihesaixiliya/Qingyi-Impulse-2027) · [架构对比图](docs/figures/architecture.png) · [实验记录](docs/RESULTS.md) · [复现说明](docs/REPRODUCE.md) · [QOSP](https://github.com/Sisyphbaous-DT-Project/open-qingyi)

[![Qingyi-Impulse-2027，768 个正例按改判与数值变化分组](docs/figures/overview.png)](docs/index.html)

## 模型架构对比

![左侧为原版 Qwen3，右侧为清漪。新增单次记忆回写，可选复用第 15–18 层，离线规划器独立运行。](docs/figures/architecture.png)

两边都保留 28 层。打开记忆回写后，选中的历史信息会在第一层之前写入一次。打开循环后，第 15–18 层用同一套权重再算一遍，每个 token 共做 32 次层计算。

[交互对照](docs/index.html#network) · [矢量图](docs/architecture.svg) · [参数与计算公式](docs/ARCHITECTURE.md)

## 先看一次改判

只需 Python 3.10+，在仓库根目录运行。

```bash
python examples/study.py
python examples/study.py --mode p0
python examples/study.py --mode missing
python examples/study.py --revoke
```

默认案例来自 07C 第 4 个合成历史族。礼篮分装预计执行 12 次，每次省 14 秒，固定成本 165 秒。草稿估算能省 3 秒。核对另一条账目后发现 6 秒已算过一次，结果变成净亏 3 秒。只有每次实测至少节省 15 秒，建议才会翻转。

![第 4 族，扣重前后从节省 3 秒改为亏损 3 秒](docs/figures/example.png)

改为 `p0` 后，早期约束会让策略选择另一份测量。换成 `missing`，缺少必要依据时系统会弃权。`--revoke` 会在预约之后撤掉测量的授权，模拟表达随之取消。

用浏览器打开[离线交互页](docs/index.html)，点选环上的任一案例，查看读取顺序与净值计算。

## 使用完整模型

[Hugging Face 仓库](https://huggingface.co/shiershuihesaixiliya/Qingyi-Impulse-2027) 提供包含底座、词表、记忆模块和读取器的单一完整检查点。下载一次即可离线使用，无需另取千问权重。推荐用 Python 3.12。先安装适合当前设备的 PyTorch，再使用下列命令。

```bash
python -m pip install -r requirements.txt
hf download shiershuihesaixiliya/Qingyi-Impulse-2027 --local-dir ./models/Qingyi-Impulse-2027
python tools/verify.py ./models/Qingyi-Impulse-2027
python examples/model.py ./models/Qingyi-Impulse-2027 --local-code --memory --repeat
```

`--local-code` 使用这份源代码。也可以使用 Transformers 自动类，先检查模型目录中的 Python 文件，确认信任后再启用自定义代码。

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./models/Qingyi-Impulse-2027"
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    path, trust_remote_code=True, local_files_only=True, dtype="auto"
).eval()
model.check_impulse()
reply = model.generate_impulse(
    tok, [{"role": "user", "content": "用一句话解释前缀缓存。"}],
    repeat=True, thinking=False, max_new_tokens=96,
)
print(reply.text, reply.reason)
```

示例把思考与回答的总预算设为 96 个 token。标准聊天可直接调用 `model.generate()`，事件记忆和层循环通过 `generate_impulse()` 独立开启。

## 思考与循环的单题对照

这组实验覆盖 80 个中文合成题族，在 RTX 3090 上共生成 1,440 份回答，其中 288 份用于校准，1,152 份用于正式验证。基础提示采用八种推理配置，分步提示采用标准解码。

| 开关 | 单题判断 | 命中率增量 | 明确作答率增量 |
|---|---|---:|---:|
| 思考模式 | 是否继续采用方案 | **+14.06 个百分点** | +28.52 个百分点 |
| 四层循环 | 两份记录是否重复计时 | **+4.69 个百分点** | +5.08 个百分点 |

同一份材料给出两种工况。单题对照使用 64 个独立验证题族，另外两个开关的四种组合等权计入。每项开关开启和关闭各有 512 份回答。表中是开启侧减去关闭侧的观测差值，四层循环采用权重共享和 0.5 残差混合。

![思考模式增加 72 次方向命中，四层循环增加 24 次重复关系命中](docs/figures/confirmation.png)

[查看计算方法](docs/RESULTS.md) · [切换单题指标](docs/index.html#confirmation)

## 记忆与推理路径

切换查询对象，读取器会从同一份历史状态生成不同的读取向量。图中每个圆点对应一个分量。使用 `benchmarks/neural.py` 可以在本地复演。

![青禾与白鹭的查询示例和 128 维读取向量](docs/figures/memory.png)

思考模式、记忆回写和层循环各有一个独立开关。图中每列对应一个校准题族，圆点大小表示生成长度。

![基础提示下八种解码组合的生成长度](docs/figures/ablation.png)

## 离线研究回放

离线规划器在 384 组配对检查中逐组通过，覆盖 2,304 个合成场景。它保留了 768 份带来源的研究稿，其中 256 份在核账后调整了建议。每一份都能查看初始估计、引用的记录和改变结论所需的条件。

![从初次估计到核账后建议的流向](docs/figures/revision.png)

```bash
python benchmarks/replay.py
python benchmarks/summarize.py
python -m unittest discover -s tests
python tests/check_model.py ./models/Qingyi-Impulse-2027
```

[表达时机](docs/RESULTS.md#表达与时机) · [生成长度](docs/index.html#results) · [交互图解](docs/index.html)

## 项目结构

- `qingyi_impulse/` 包含真实神经记忆、选择性读取、独立缓存生成和结构化规划器。
- `examples/` 包含无模型的 CPU 演示和加载完整权重的演示。
- `benchmarks/` 包含可离线复演的 384 个合成历史族、单独存放的评分键与展示偏好。
- `docs/` 包含交互回放、架构图、评测方法和复现实例。

## 许可与来源

项目采用 [Apache-2.0](LICENSE)，基于 [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)。权重来源和改动见 [NOTICE](NOTICE)。研究示例使用合成资料。
