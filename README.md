# 旋律的扰动与重建 · Melody Diffusion Course Project

北京大学《音乐与数学》课程项目。我们用 POP909 的单声部主旋律训练一个高斯扩散模型，研究两个问题：**噪声能否生成新的旋律？把真实旋律扰乱后，模型能找回起音时刻和原来的音高吗？** 本仓库提供模型代码、验证方法，以及可直接生成 MIDI 的验证最优权重。数字化样本由[小组的数据集仓库](https://github.com/duxingzhe520/Monophonic-Music-Sample-Dataset)提供，本实验不使用 ACFS。

**本版只发布一个模型：[验证最优权重 `pretrained/best.pt`](pretrained/best.pt)**（约 19.0 MiB）。共训练 500,000 步，每 1,000 步在同一批验证片段上评估一次。三档噪声的平均起音位置音高准确率在**第 484,000 步达到最高（50.11%）**；最后一步为 50.08%。发布文件只含最佳检查点的权重与推理所需的元信息，不含优化器、随机状态或训练数据。

## 已生成的试听样例

无需运行代码，可下载以下 MP3。所有样例使用第 **484,000 步**的最佳模型，在 CPU 上采样，以相同的合成键盘音色、100 BPM 渲染；不是歌手原唱。MIDI 和整数序列也随仓库提供，[参数及来源记录](examples/pop909/transformer_ddpm/best-484000/manifest.json)固定了模型指纹，避免以后更换 `best.pt` 时混淆。

| 示例 | MP3 试听／下载 | MIDI 与样本序列 |
|---|---|---|
| 轻噪声重建，`t=64` | [原曲 → 含噪 → 重建](examples/pop909/transformer_ddpm/best-484000/reconstruction/comparison-t64.mp3) | [重建 MIDI](examples/pop909/transformer_ddpm/best-484000/reconstruction/reconstructed-t64.mid) · [三阶段 JSONL](examples/pop909/transformer_ddpm/best-484000/reconstruction/reconstruction-t64.jsonl) |
| 中等噪声重建，`t=128` | [原曲 → 含噪 → 重建](examples/pop909/transformer_ddpm/best-484000/reconstruction/comparison-t128.mp3) | [重建 MIDI](examples/pop909/transformer_ddpm/best-484000/reconstruction/reconstructed-t128.mid) · [三阶段 JSONL](examples/pop909/transformer_ddpm/best-484000/reconstruction/reconstruction-t128.jsonl) |
| 从纯噪声生成，种子 17 | [生成旋律](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed17.mp3) | [MIDI](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed17.mid) · [JSONL](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed17.jsonl) |
| 从纯噪声生成，种子 42 | [生成旋律](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed42.mp3) | [MIDI](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed42.mid) · [JSONL](examples/pop909/transformer_ddpm/best-484000/generation/generated-seed42.jsonl) |

重建对照均选自验证集《丁香花》的 `pop909:034@129`（数据记录小节 130–139），随机种子 17。两份对照音频的 **0:00 为原曲、0:19 为含噪直接解码、0:38 为模型重建**；也可到[重建目录](examples/pop909/transformer_ddpm/best-484000/reconstruction/)单独下载各段。这个片段在 `t=64` 时逐格还原正确；在 `t=128` 时，29 个原曲起音中有 16 个在正确时刻还原了正确音高，仍有错音和额外起音。单例不代表整个验证集；纯噪声生成没有原曲输入，也不计算重建准确率。

GitHub 若不提供音频播放器，点击文件页的 **Download raw file** 下载后播放。两类样例分目录存放，不额外复制模型权重。

## 先生成一段旋律，不需要下载数据集

以下命令在仓库根目录运行，使用 Python 3.11。Linux 上只想试听时，装 CPU 版 PyTorch 即可：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1'
python -m pip install -r requirements.txt

EXP=experiments.pop909.transformer_ddpm
MODEL=pretrained/best.pt
python -m "$EXP" generate --device cpu --checkpoint "$MODEL" \
  --meter 4/4 --seed 17 --out outputs/pop.jsonl
python tools/sample_to_midi.py --input outputs/pop.jsonl --out outputs/pop.mid
```

用 MuseScore 或支持 MIDI 的播放器打开 `outputs/pop.mid`。`--seed` 控制采样，`--meter` 可选训练中出现过的 `2/4`、`3/4`、`4/4`。生成、重建和 MIDI 导出均要求新的输出文件名，以免覆盖已有样例。权重文件的 SHA-256 为 `1fda391f6129ab34b0de98ebd98caed679dcd738b224411f6c62297875643401`。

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
- **正式训练**：RTX 4090，PyTorch 2.7.1+cu118，batch 128，AdamW，前 500 次更新线性预热至 `2e-4` 后保持不变，梯度裁剪 1.0，种子 7。总计 500,000 次更新；分别从第 20,000、100,000、150,000、200,000 步的完整检查点续训，保留优化器、随机状态和历史最佳记录，没有重新预热。

重新训练需另装与本机驱动匹配的 CUDA 版 PyTorch。代码沿用 JSONL 的 `split`，检查同一 `group_id` 不跨集合。训练 / 验证 / 测试分别有 **29,787 / 3,701 / 3,131** 个片段，不是这么多首独立歌曲。

```bash
RUN=runs/pop909/transformer_ddpm/my-run
python -m "$EXP" train --device cuda --run-dir "$RUN" --steps 500000
# 若自己的训练中断，从最近一次已保存的更新继续：
python -m "$EXP" resume --device cuda --run-dir "$RUN"
```

新训练每 1,000 次更新和结束时验证，在运行目录写入完整 `last.pt`、`best.pt` 和 `metrics/`。这些本地文件不提交到 Git。`resume` 需要运行目录里的完整 `last.pt`；发布版 `pretrained/best.pt` 是用于生成、重建和评估的精简权重，不能代替续训检查点。

## 实际结果：节奏时刻和准确音高不是一回事

以下是**发布的验证最优模型（第 484,000 步）的验证结果**，不是最后一步的结果，也不是独立测试结果。固定 32 个验证曲目组，每组抽一个片段；在相同片段和对应的噪声下比较两种方法，按曲目组平均。**起音 F1** 看新音有没有在正确时间开始；**起音位置音高准确率**还要求在原曲起音的那一格弹对同一个音，漏弹算错。

| 噪声步 | 起音 F1：直接解码 | 起音 F1：模型重建 | 音高准确率：直接解码 | 音高准确率：模型重建 |
|---:|---:|---:|---:|---:|
| 64 | 0.964 | 0.994 | 96.67% | 98.53% |
| 128 | 0.540 | 0.815 | 26.64% | 47.30% |
| 192 | 0.474 | 0.554 | 5.27% | 4.48% |

同一验证标准下，续训前的最佳成绩为 **47.17%**（第 189,000 步），续训后为 **50.11%**（第 484,000 步）；按未取整的分数计算，提高约 **2.93 个百分点**。直接解码的三档平均为 **42.86%**。相较于上一版发布模型，中等噪声（`t=128`）的音高还原率从 38.33% 升至 47.30%，而重噪声（`t=192`）从 5.06% 降至 4.48%，仍未超过直接解码。平均分提高不代表每个噪声档都改善，也不代表试听效果。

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
