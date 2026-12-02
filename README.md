# 旋律的扰动与重建 · Melody Diffusion Course Project

北京大学《音乐与数学》课程项目。我们用 POP909 的单声部主旋律训练一个高斯扩散模型，研究两个问题：**噪声能否生成新的旋律？把真实旋律扰乱后，模型能找回起音时刻和原来的音高吗？** 本仓库提供模型代码、验证方法，以及可直接生成 MIDI 的最终权重。数字化样本由[小组的数据集仓库](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset)提供，本实验不使用 ACFS。

**本版只发布一个模型：[第 100,000 次更新的 POP909 Transformer-DDPM](pretrained/pop909_transformer_ddpm_100000.pt)**（约 19.0 MiB）。从第 20,000 步的完整本地检查点续训 80,000 步；第 100,000 步也是本次固定验证集得分最高的一步。发布文件只包含权重、模型配置和推理所需的元信息，不包含优化器、随机状态或训练数据。

## 先生成一段旋律，不需要下载数据集

以下命令在仓库根目录运行，使用 Python 3.11。Linux 上只想试听时，装 CPU 版 PyTorch 即可：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1'
python -m pip install -r requirements.txt

EXP=experiments.pop909.transformer_ddpm
MODEL=pretrained/pop909_transformer_ddpm_100000.pt
python -m "$EXP" generate --device cpu --checkpoint "$MODEL" \
  --meter 4/4 --seed 17 --out outputs/pop.jsonl
python tools/sample_to_midi.py --input outputs/pop.jsonl --out outputs/pop.mid
```

用 MuseScore 或支持 MIDI 的播放器打开 `outputs/pop.mid`。`--seed` 控制采样，`--meter` 可选训练中出现过的 `2/4`、`3/4`、`4/4`。生成、重建和 MIDI 导出均要求新的输出文件名，以免覆盖已有样例。权重文件的 SHA-256 为 `19a3b3c566e2374751afb747e134cf60797ee79fdab408415b05297217ef5969`。

## 重建：从真实旋律出发

重建、验证和重新训练才需要数据。下载小组已处理好的 [POP909 JSONL](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset/tree/a3708d568b2a2f97b57b41a54a4aefffa84aff6e/data/pop909)，不必另下所有原始 MIDI。固定版本和校验值如下：

```bash
mkdir -p data/pop909
curl -fL 'https://raw.githubusercontent.com/duxingzhe520/Monophonic-Music-Sample-Dataset/a3708d568b2a2f97b57b41a54a4aefffa84aff6e/data/pop909/samples.jsonl' \
  -o data/pop909/samples.jsonl
printf '%s  %s\n' c5a2c648a05391546fb8102ffa9b89a7244a12a811bba41f6972be0b373df256 data/pop909/samples.jsonl | sha256sum -c -
```

沿用上文的 `EXP` 和 `MODEL`。下面选取验证集《丁香花》的第 130–139 小节，共 29 次起音；加噪至 `t=128`，从**同一个含噪输入**比较直接解码和反向重建：

```bash
python -m "$EXP" reconstruct --checkpoint "$MODEL" --split validation \
  --sample-id 'pop909:034@129' --noise-step 128 --seed 17 --out outputs/recon.jsonl
python tools/sample_to_midi.py --input outputs/recon.jsonl --index 0 --out outputs/original.mid
python tools/sample_to_midi.py --input outputs/recon.jsonl --index 1 --out outputs/noisy.mid
python tools/sample_to_midi.py --input outputs/recon.jsonl --index 2 --out outputs/reconstructed.mid
```

三行输出依次是**原曲、含噪直接解码、模型重建**。直接解码不经过模型；重建先从 `t` 逐步去噪到 0，再按相同规则解码。`--noise-step 0` 应逐格还原原曲；从纯噪声开始、不指定原曲，则是前面的 `generate`。

## 模型与训练

- **旋律表示**：每段 128 格，每个四分音符 4 格。`0–127` 表示一个新音及其 MIDI 音高，`128` 表示延音，`129` 表示休止，`130` 是末尾填充。`valid_steps` 以外不加噪、不作为注意力键值、不计损失。
- **扩散过程**：将有效位置的 130 类独热向量映射到 −1/+1，按 256 步余弦日程加入高斯噪声。训练时每段随机抽一个扩散步，优化预测噪声与实际噪声之间的均方误差（MSE）。
- **去噪网络**：6 层双向 Transformer Encoder，隐藏维 256、8 个注意力头、前馈维 1024，输入区分乐段中的位置、扩散步和拍号。生成与重建使用同一个网络。
- **正式训练**：RTX 4090，PyTorch 2.7.1+cu118，batch 128，AdamW，前 500 次更新线性预热至 `2e-4` 后保持不变，梯度裁剪 1.0，种子 7。总计 100,000 次参数更新；第 20,000 步后恢复了优化器和随机状态，没有重新预热。

重新训练需另装与本机驱动匹配的 CUDA 版 PyTorch。代码沿用 JSONL 的 `split`，检查同一 `group_id` 不跨集合。训练 / 验证 / 测试分别有 **29,787 / 3,701 / 3,131** 个片段，不是这么多首独立歌曲。

```bash
RUN=runs/pop909/transformer_ddpm/my-run
python -m "$EXP" train --device cuda --run-dir "$RUN" --steps 100000
# 若自己的训练中断，从最近一次已保存的更新继续：
python -m "$EXP" resume --device cuda --run-dir "$RUN"
```

新训练每 1,000 次更新和结束时验证，写入本地 `last.pt`、`best.pt` 和 `metrics/`。这些文件不提交到 Git。`resume` 需要自己的完整 `last.pt`，不能用本仓库精简后的发布权重续训。

## 实际结果：节奏时刻和准确音高不是一回事

以下是**最终 100,000 步模型的验证结果**，不是独立测试结果。固定 32 个验证曲目组，每组抽一个片段；在相同片段和对应的噪声下比较两种方法，按曲目组平均。**起音 F1** 看新音有没有在正确时间开始；**起音位置音高准确率**还要求在原曲起音的那一格弹对同一个音，漏弹算错。

| 噪声步 | 起音 F1：直接解码 | 起音 F1：模型重建 | 音高准确率：直接解码 | 音高准确率：模型重建 |
|---:|---:|---:|---:|---:|
| 64 | 0.964 | 0.993 | 96.67% | 96.91% |
| 128 | 0.540 | 0.708 | 26.64% | 33.22% |
| 192 | 0.474 | 0.483 | 5.27% | 3.80% |

在同一批验证片段上，三档平均音高准确率从第 20,000 步的 **37.27%** 提高到第 100,000 步的 **44.64%**，超过直接解码的 **42.86%**。中等噪声（`t=128`）下改善最明显；强噪声（`t=192`）下模型仍未超过直接解码。这些指标衡量对原曲的还原程度，不代表主观听感。

- 全程训练与验证 loss：[PNG](figures/loss.png) · [矢量 PDF](figures/loss.pdf)
- 全程原音高还原率：[PNG](figures/pitch-recovery.png) · [矢量 PDF](figures/pitch-recovery.pdf)

```bash
python -m "$EXP" validate --device cuda --checkpoint "$MODEL" --out outputs/validation.json
# 独立测试入口，默认评估全部测试片段；不用于选择模型：
python -m "$EXP" test --device cuda --checkpoint "$MODEL" --out outputs/test.json
```

验证报告包含选中样本的 ID、噪声种子和各档明细。重现上述验证数字应使用相同数据、设备类型、批量和软件环境；CPU 也能执行这些命令，但随机采样结果不保证与 CUDA 逐位相同。

## 项目入口与来源

- [`experiments/pop909/transformer_ddpm/`](experiments/pop909/transformer_ddpm/)：训练、恢复、验证、测试、生成与重建；[`experiments/pop909/data.py`](experiments/pop909/data.py) 负责 POP909 数据划分检查。其他模型可以放在同级目录。
- [`tools/`](tools/)：旋律格式检查与 MIDI 导出，沿用[小组数据集仓库的工具与编码约定](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset/tree/a3708d568b2a2f97b57b41a54a4aefffa84aff6e/tools)。原始音乐来自 [POP909-Dataset](https://github.com/music-x-lab/POP909-Dataset)，本仓库不重新分发原始乐谱或数据集。
- 方法参考：[Ho 等，Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)；[Vaswani 等，Attention Is All You Need](https://arxiv.org/abs/1706.03762)。
