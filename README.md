# 实验二 · UR5e 视觉行为克隆

**运行前准备**　从课程实验 2 原始项目中取出对应目录，按以下相对路径放回本分支。
- code/ocbench

三路图像输入共享卷积网络，输出七维动作。固定种子 1–10 上，蓝方块搬运和抽屉开启各成功 10/10。分别选用第 27 和 28 轮权重。

先按 [环境说明](code/README.md) 准备 Python 3.10 和 PyTorch。在分支根目录运行以下命令，无桌面 Linux 需配置 EGL 并设置 `MUJOCO_GL=egl`。

```bash
git lfs pull
cd code
python -m exp2.evaluate --task blue_block --checkpoint ../models/blue_block_epoch027.pt --device cpu --no-video --video-dir ../evaluation
python -m exp2.evaluate --task drawer_open --checkpoint ../models/drawer_open_epoch028.pt --device cpu --no-video --video-dir ../evaluation
```

报告使用 RTX 4090 D 与 PyTorch 2.6.0+cu124。GPU 评测可将设备改为 `cuda`。另见 [模型校验值](models/SHA256SUMS) 和 [训练复现脚本](workflow/)。

[实验报告](report.pdf) · [LaTeX 源文件](report.tex) · [课程导航与许可](https://github.com/Chloe-Yan-3465/Embodied-Robotics/tree/main)