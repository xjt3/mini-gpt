# Mini-GPT：从零训练一个只会说 `hello world` 的微型语言模型

这是一个真正从**随机初始化参数**开始训练的小型 Decoder-only Transformer。
它不调用任何预训练模型，也不使用硬编码分支或模板来生成答案。

训练完成后，模型看到任意格式的输入，都会以自回归方式逐字符生成：

```text
hello world
```

> 注意：它不是一个通用语言模型。这里的“任意输入”指训练分布内的中英文问题，
> 以及包含未知字符的输入。未知 Unicode 字符会映射为 `<unk>`；模型的真正目标是
> 学习“无论用户说什么，都输出固定答案”这一条件策略。

## 项目结构

```text
mini-gpt/
├── data/
│   ├── train.jsonl          # 训练问题与固定回答
│   └── val.jsonl            # 未参与参数更新的验证问题
├── src/mini_gpt/
│   ├── config.py            # 模型与训练配置
│   ├── tokenizer.py         # 字符级 Tokenizer
│   ├── data.py              # 数据集、序列拼接、loss mask
│   ├── model.py             # Causal Self-Attention + Transformer
│   ├── train.py             # 训练、评估、checkpoint、Loss 曲线
│   ├── inference.py         # 加载模型与自回归生成
│   └── cli.py               # train / chat / eval 命令
├── tests/
├── main.py
└── pyproject.toml
```

## 快速开始

项目使用 Python 3.14、PyTorch 和 Matplotlib。CPU 即可完成训练。

```bash
uv sync
uv run python main.py train
uv run python main.py chat --prompt "你是谁"
uv run python main.py eval
```

如果使用已经激活的虚拟环境，也可以直接运行：

```bash
python main.py train
python main.py chat --prompt "今天天气怎么样"
```

训练完成后会生成：

```text
artifacts/
├── hello_world.pt    # 最优模型参数、模型配置、Tokenizer 词表
├── history.json      # 每个评估点的 train/validation loss
└── loss_curve.png    # Loss 曲线
```

## 已验证结果

当前默认配置已在 Windows CPU 环境中实际训练并验证：

| 指标 | 结果 |
| --- | --- |
| 初始验证 Loss | 5.4730 |
| 最佳验证 Loss | 0.0020 |
| 训练集 exact match | 244 / 244 |
| 验证集 exact match | 10 / 10 |
| 随机输入压力测试 | 30 / 30 |
| 参数量 | 35,264 |
| 训练步数 | 800 |

例如：

```text
$ uv run python main.py chat --prompt "今天天气怎么样"
loaded step 800 with validation loss 0.0020 on cpu
hello world

$ uv run python main.py chat --prompt "完全没见过的输入 abc 999"
loaded step 800 with validation loss 0.0020 on cpu
hello world
```

## 模型配置

| 项目 | 配置 |
| --- | --- |
| 模型类型 | Decoder-only Transformer |
| 初始化 | 随机初始化 |
| Tokenizer | 字符级编码 + 控制 Token |
| 层数 | 2 |
| Attention Head | 2 |
| Embedding | 32 |
| Context Length | 64 |
| 参数量 | 约 3.5 万 |
| 设备 | CPU |

模型包含：

- Token Embedding 与可学习位置编码；
- 2 个 Pre-Norm Transformer Block；
- 2 头因果自注意力（Causal Self-Attention）；
- GELU 前馈网络；
- 输入输出 Embedding 权重共享；
- 自回归贪心解码和 `<eos>` 停止条件。

## 训练数据如何构造

每个样本在内部被序列化为：

```text
<bos><user>用户输入<assistant>hello world<eos>
```

模型输入是整段序列去掉最后一个 Token，目标是下一个 Token：

```text
输入：<bos> <user> 你是谁 <assistant> h e l l o ...
目标：     <user> 你是谁 <assistant> h e l l o ... <eos>
```

问题部分的 target 被设为 `-100`，因此交叉熵只计算答案和 `<eos>`：

```python
targets[: len(prompt_ids) - 1] = -100
```

这样模型必须利用用户输入作为条件，而不是只学习一个与输入无关的固定序列。

## 训练过程

每个训练步骤执行：

1. 从训练集取一个 batch；
2. 前向计算每个位置的 next-token logits；
3. 只在回答部分计算 Cross Entropy Loss；
4. 反向传播；
5. 梯度裁剪；
6. AdamW 更新随机初始化的参数。

默认训练 800 步，使用 warmup + cosine learning-rate decay。训练脚本按验证
Loss 保存最佳 checkpoint，并分别报告训练集与验证集的 exact-match 准确率。

## 推理不是硬编码

`chat` 的实际流程是：

1. 加载随机初始化后训练得到的 `model_state`；
2. 将用户输入编码为 Token；
3. 从 `<assistant>` 后开始逐 Token 预测；
4. 每一步取概率最高的 Token；
5. 遇到 `<eos>` 停止；
6. 解码得到 `hello world`。

如果删除或打乱 `artifacts/hello_world.pt`，模型不会通过某个 `if` 分支自动回答
`hello world`。答案完全来自训练后的神经网络参数。

## 常用命令

训练更久：

```bash
uv run python main.py train --steps 1500
```

使用采样方式生成（实验用，不再保证固定输出）：

```bash
uv run python main.py chat --prompt "你好" --temperature 0.8 --top-k 10
```

运行测试：

```bash
uv run python -m unittest discover -s tests -v
```
