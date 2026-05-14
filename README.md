# SAM LoRA CAMO 微调项目

这是一个最小可复现的 SAM LoRA 微调项目，用于在 CAMO 数据集上对 Segment Anything Model (SAM) 做监督微调。

本仓库只保留训练代码、LoRA 模块和 SAM 模型代码，不包含数据集、SAM 原始权重和训练输出。

实现结果

![](./README.assets/ezgif.com-animated-gif-maker (1).gif)





## 验证集结果

下面是一次本地验证结果，使用配置为：

```text
数据集: CAMO-V.1.0-CVIU2019 Test
验证图片数: 250
模型: SAM ViT-B
LoRA 权重: output/camo_lora/best_lora_only.pth
Prompt 类型: box prompt
```

结果：

```text
Mean IoU: 0.7886
Mean F1:  0.8700
```

这里的 Mean IoU 就是预测 mask 和 GT mask 的平均交并比，是本项目主要关注的验证指标。

## 项目结构





```text
SAM-Lora/
|-- train_camo_lora.py
|-- model.py
|-- sam_lora.py
|-- losses.py
|-- configs/
|   `-- base_config.py
|-- segment_anything/
|-- tests/
|-- requirements.txt
|-- README.md
`-- LICENSE
```

## 环境安装

建议先按你的 CUDA 版本安装 PyTorch。比如 CUDA 12.1：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

如果只是跑测试，CPU 版 PyTorch 也可以；如果要训练 SAM，建议使用 CUDA GPU。

## 数据集和权重准备

CAMO 数据集需要放成下面的结构：

```text
data/CAMO-V.1.0-CVIU2019/
|-- Images/
|   |-- Train/*.jpg
|   `-- Test/*.jpg
`-- GT/*.png
```

SAM ViT-B 权重默认放这里：

```text
checkpoint/sam_vit_b_01ec64.pth
```

默认模型类型是 `vit_b`。如果要用 `vit_l` 或 `vit_h`，需要同时修改 `--model-type`，并提供对应的 SAM checkpoint。

## 从零开始训练

默认直接运行：

```bash
python train_camo_lora.py
```

Windows PowerShell 示例：

```powershell
python .\train_camo_lora.py
```

更完整的命令：

```powershell
python .\train_camo_lora.py --checkpoint-dir .\checkpoint --epochs 5 --batch-size 1 --val-batch-size 1 --out-dir .\output\camo_lora
```

只要不传 `--resume-lora`，就是从随机初始化的 LoRA 开始训练。

## 从已有 LoRA 继续训练

训练过程中会保存 LoRA-only 权重：

```text
output/camo_lora/last_lora_only.pth
output/camo_lora/best_lora_only.pth
```

从最新 LoRA 继续训练：

```powershell
python .\train_camo_lora.py --resume-lora .\output\camo_lora\last_lora_only.pth
```

从验证集最好的 LoRA 继续训练：

```powershell
python .\train_camo_lora.py --resume-lora .\output\camo_lora\best_lora_only.pth
```

注意：这里恢复的是 LoRA 参数，optimizer 状态会重新初始化，不是严格断点续训。

## 训练过程可视化

默认每 50 个 global step，对验证集里的三张固定图片做一次推理：

```text
camourflage_00061
camourflage_00114
camourflage_00473
```

输出会分别保存到三个文件夹：

```text
output/camo_lora/visuals/camourflage_00061/step_000050.png
output/camo_lora/visuals/camourflage_00114/step_000050.png
output/camo_lora/visuals/camourflage_00473/step_000050.png
```

修改可视化间隔：

```powershell
python .\train_camo_lora.py --vis-interval 100
```

指定其他可视化图片：

```powershell
python .\train_camo_lora.py --vis-names camourflage_00061,camourflage_00114,camourflage_00473
```

关闭可视化：

```powershell
python .\train_camo_lora.py --vis-interval 0
```

## 训练输出

默认输出目录：

```text
output/camo_lora/
```

主要文件：

```text
last_lora_only.pth
best_lora_only.pth
visuals/
```

`last_lora_only.pth` 是最后一个 epoch 的 LoRA 权重。

`best_lora_only.pth` 是验证集 IoU 最好的 LoRA 权重。

## 显存和内存设置

默认参数偏向 6GB 显存机器：

```text
batch-size = 1
val-batch-size = 1
num-workers = 0
pin-memory = False
AMP = enabled
gradient checkpointing = enabled
```

如果 CUDA 显存不足：

```text
1. 使用默认的 vit_b，不要用 vit_l / vit_h
2. 关闭其他占用 GPU 的程序
3. 保持 batch-size = 1
4. 保持 gradient checkpointing 开启
```

如果 DataLoader worker 报 CPU MemoryError：

```text
1. 保持 --num-workers 0
2. 不要开启 --pin-memory
3. 关闭占用内存较大的程序
```

## 常用命令

从零训练：

```powershell
python .\train_camo_lora.py
```

继续训练：

```powershell
python .\train_camo_lora.py --resume-lora .\output\camo_lora\last_lora_only.pth
```

换输出目录：

```powershell
python .\train_camo_lora.py --out-dir .\output\camo_lora_exp1
```

关闭可视化：

```powershell
python .\train_camo_lora.py --vis-interval 0
```

## 测试

```bash
pytest tests
```

测试内容包括：

```text
1. LoRA 权重加载
2. 可视化图片保存
3. 可视化输出路径
4. 默认 DataLoader 内存安全参数
```

测试不需要 CAMO 数据集，也不需要 SAM checkpoint。

## 说明

本项目包含 `segment_anything/` 目录下的 SAM 代码，以及基于本地 WeSAM 工作流整理出来的 LoRA 微调脚本。

上传或发布前，请确认你遵守 SAM、CAMO 数据集和相关权重文件的许可证要求。数据集和 checkpoint 不建议直接提交到 GitHub。
