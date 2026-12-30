# 在一台新机器上复现

从下表选择任务。合成场景可用标准库直接运行，模型示例使用完整权重。

| 目的 | 需要的材料 | 检查什么 |
|---|---|---|
| 复演结构化策略 | GitHub 源码包，Python 3.10 或更高 | 阅读顺序、证据、费用、建议、撤销与模拟表达 |
| 验证模型和神经读出 | 源码包、完整 HF 目录及推理依赖 | 权重结构、原生对照、八组合、历史条件探针 |
| 复算图表 | 源码包中的统计量 | 各配置的生成长度、单题命中和明确作答的增量 |

## 一、离线重放

在源码根目录执行。此部分不需要 torch、显卡或网络。

```bash
python tools/verify.py
python examples/study.py
python examples/study.py --mode missing
python examples/study.py --use later --revoke
python -m unittest discover -s tests
python benchmarks/replay.py
python benchmarks/summarize.py
```

`benchmarks/replay.py` 从合成正文重新执行研究策略。题目和评分分开存放，先做完所有研究，再读偏好和参考结论。它逐条核对 2,304 场账目、最小证据、数值和表达选择，并检查撤销后的预约。预期输出为 384 个通过的配对历史族、7,478 次付费读取、768 份有依据的结论、256 份改判和 1,536 次空场停手。

`benchmarks/summarize.py` 根据 288 条校准长度和正式验证的汇总计数复算图表。用浏览器打开[交互报告](index.html)，还能按条件重放 768 份研究稿。字体、图形和所用数据都在同一页内。

## 二、获取并检查完整模型

使用干净 Python 3.12 环境，先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择 CPU 或 CUDA 构建。参考依赖记录在 [requirements.txt](../requirements.txt)。模型的单一 safetensors 文件约 1.19 GB。还要为进程、词表、缓存与中间值预留运行空间。

```bash
python -m pip install -r requirements.txt
hf download shiershuihesaixiliya/Qingyi-Impulse-2027 --local-dir ./models/Qingyi-Impulse-2027
python tools/verify.py ./models/Qingyi-Impulse-2027
python tests/check_model.py ./models/Qingyi-Impulse-2027
python benchmarks/neural.py ./models/Qingyi-Impulse-2027
```

模型包的 SHA-256 校验表用于传输完整性检查。对来源不明的副本，先从可信渠道取得摘要并审阅代码。下载时建议附加 `--revision` 并指定已核对的仓库提交。HF 目录中的示例会使用自定义模型代码，若希望只运行本地审阅过的包，可用以下入口。

```bash
python examples/model.py ./models/Qingyi-Impulse-2027 --local-code --memory --repeat
```

`tests/check_model.py` 在 CPU 上检查主干与记忆的参数精度、词嵌入共享、原生贪心解码对照、八种推理组合、快照恢复和来源撤权。

`benchmarks/neural.py` 在同一份历史上分别查询青禾和白鹭，逐分量核对[记忆图](index.html#storage)的两个 128 维向量，同时检查原始历史状态。

## 三、自己试一次生成

```bash
python benchmarks/generate_one.py ./models/Qingyi-Impulse-2027 --case 1 --arm B --limit 192
python benchmarks/generate_one.py ./models/Qingyi-Impulse-2027 --case 1 --arm I
```

第二条命令启用思考、回写和双遍循环。可用 `--device cuda` 选择单张 CUDA 设备，`--limit` 设置本次生成的 token 预算。默认生成到 EOS 或上下文边界。

生成后，示例读取独立参考文件，便于核对项目、工况、净节省和业务建议。做同条件比较时保持采样种子、精度和批形一致。

## 四、数据格式

- `archives.jsonl.gz` 每行一个合成族，包括不透明句柄、目录、原始页和四空一正的替换正文。替换只用于同族配对。
- `preferences.jsonl.gz` 记录成果用途与时间机会，研究路径封存后使用。
- `scoring.jsonl.gz` 只供评分，列出期望证据、业务量、已计范围、净值和原始资源消耗。
- `interventions.jsonl.gz` 只改变可见工况或同义表述，用于独立诊断。
- `generation.jsonl` 存放 16 份示例请求与对应的采样种子。`references.jsonl` 存放参考计算。
- `observations.json` 存放校准样本的生成长度、思考段长度和两组演示用记忆向量。
- `followup.json` 记录正式验证题族数、每题工况数、开关组合数，以及各判断字段的净增计数。见[实验设计](RESULTS.md)。
