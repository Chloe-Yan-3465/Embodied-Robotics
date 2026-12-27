# 实验三 · 多任务 Mini-VLA 与动作分块

**运行前准备**　从课程实验 3 原始项目中取出对应目录，按以下相对路径放回本分支。
- code/assets
- code/checkpoints

同一份 95K 权重在指定物品归位、平推罐头、左右搬运中各成功 10/10，顺序按键成功 56/60。四类等权平均 **98.33%**，按回合汇总为 86/90。选模与复测使用相同场景。

在支持 NVIDIA EGL 的 Linux GPU 环境使用 Python 3.13，从分支根目录运行以下命令。

```bash
git lfs pull
python -m pip install -r code/requirements-linux.txt
bash evaluate_selected.sh
```

最终权重为 `models/minivla_final.pt`。脚本统一使用 `--execute-k 12 --action-samples 2`，每次预测 16 步并执行前 12 步。另见 [验收与复现命令](验收命令.md)、[模型校验值](models/SHA256SUMS) 和 [课程框架](code/README.md)。

[实验报告](report.pdf) · [LaTeX 源文件](report.tex) · [课程导航与许可](https://github.com/Chloe-Yan-3465/Embodied-Robotics/tree/main)