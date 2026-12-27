# 实验一 · Franka Panda 方块堆叠

**运行前准备**　从课程实验 1 原始项目中取出对应目录，按以下相对路径放回本分支。
- code/third_party

在 MuJoCo 中通过解析正逆运动学完成两个方块的抓取与堆叠。默认种子 1–100 全部通过。核心实现见 [kinematics.py](code/franka_stack/kinematics.py)。

使用 Python 3.10，在分支根目录运行以下命令。

```bash
cd code
python -m pip install -r requirements.txt
python run_experiment.py --quick --json quick.json
python run_experiment.py
```

完整结果写入 `code/results.json`。加上 `--trials 1 --render` 可查看仿真。本实验使用解析控制，无需训练权重。模型来源见 [第三方说明](code/THIRD_PARTY.md)。

[实验报告](report.pdf) · [LaTeX 源文件](report.tex) · [课程导航与许可](https://github.com/Chloe-Yan-3465/Embodied-Robotics/tree/main)