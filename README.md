# 具身机器人 · Embodied Robotics

三个实验分别保存在独立分支。点击实验名称查看源码和复现命令，点击报告直接阅读 PDF。

| 实验 | 实验内容 | 固定场景评测结果 | 报告 |
| --- | --- | --- | --- |
| [实验一 · 运动学](https://github.com/Chloe-Yan-3465/Embodied-Robotics/tree/experiment-1) | Franka Panda 正逆运动学与双方块堆叠 | 100/100 | [PDF](https://github.com/Chloe-Yan-3465/Embodied-Robotics/blob/experiment-1/report.pdf) |
| [实验二 · 行为克隆](https://github.com/Chloe-Yan-3465/Embodied-Robotics/tree/experiment-2) | UR5e 视觉策略，搬运方块与开抽屉 | 两项各 10/10 | [PDF](https://github.com/Chloe-Yan-3465/Embodied-Robotics/blob/experiment-2/report.pdf) |
| [实验三 · Mini-VLA](https://github.com/Chloe-Yan-3465/Embodied-Robotics/tree/experiment-3) | 统一模型微调、动作分块及闭环评测 | 四任务等权平均 98.33% | [PDF](https://github.com/Chloe-Yan-3465/Embodied-Robotics/blob/experiment-3/report.pdf) |

## 获取实验与权重

安装 Git LFS 后，按需克隆一个分支。下例下载实验三，另两个分支名为 `experiment-1` 和 `experiment-2`。

```bash
git lfs install
git clone --single-branch -b experiment-3 https://github.com/Chloe-Yan-3465/Embodied-Robotics.git
cd Embodied-Robotics
git lfs pull
```

实验一采用解析控制。实验二、三的最终权重位于各自分支的 `models/`，可用 `SHA256SUMS` 校验。运行环境、评测参数和结果解释见各分支首页。

## 考核标准

根据课程 12 月 14 日版《Experiments》课件第 2、6、8、13 页整理。

| 实验 | 总分 | 成功率 | 关键函数 | 实验报告 | 评测方式 |
| --- | ---: | ---: | ---: | ---: | --- |
| 一 | 10 | 45% | 20% | 35% | 默认固定种子，100 回合 |
| 二 | 10 | 45% | 20% | 35% | 默认固定种子，每项 10 回合，两项等权 |
| 三（与 Essay 二选一） | 20 | 60% | — | 40% | 单一 VLA 模型，90 回合，四类等权 |

成功率达到 90% 即获得该分项满分，低于 90% 按比例计分。实验三前三类任务各 10 回合，顺序按键 60 回合。先按类别计算成功率，再求四项算术平均。

报告涵盖实验目标、实验任务、实验环境、训练配置、训练与实验结果、失败分析和实验总结。实验一、二在第 16 周上课结束前检查。实验三可线上或线下验收，提交代码、模型、报告和 Markdown 验收命令，移除生成的数据集。实验二、三会核查模型哈希。

## 许可

原创代码采用 [MIT 许可](LICENSE)。课程框架、预训练模型、第三方代码及场景资产沿用各自的许可和使用条款，详见各分支内的许可及来源说明。
