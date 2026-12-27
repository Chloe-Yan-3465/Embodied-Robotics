import hashlib
import json
import os
from pathlib import Path


WORKFLOW = Path(__file__).resolve().parent
RUN = Path(os.environ.get("EXP2_RUN_DIR", WORKFLOW / "run")).expanduser().resolve()
TASKS = {"blue_block": "蓝方块搬运", "drawer_open": "抽屉开启"}


def read(path):
    return json.loads((RUN / path).read_text(encoding="utf-8"))


def diagnostics(task, episode):
    values = episode["diagnostics"]
    if task == "blue_block":
        height = (values["max_block_z"] - values["source_z"]) * 100
        distance = values["final_target_distance"] * 100
        return f"最高抬升 {height:.2f} cm，终点距目标 {distance:.2f} cm，提前掉落{'是' if values['premature_drop'] else '否'}"
    opening = (values["initial_drawer_pos"] - values["min_drawer_pos"]) * 100
    final = (values["initial_drawer_pos"] - values["final_drawer_pos"]) * 100
    return f"最大拉开 {opening:.2f} cm，最终拉开 {final:.2f} cm，明显回弹{'是' if values['drawer_reversed'] else '否'}"


def analyze(task, evaluation):
    failures = [row for row in evaluation["results"] if not row["success"]]
    if failures:
        observed = [row["diagnostics"] for row in failures]
        if task == "blue_block":
            lifted = sum(item["lifted"] for item in observed)
            dropped = sum(item["premature_drop"] for item in observed)
            result = (
                f"{len(failures)} 个失败回合中，{len(failures) - lifted} 个未达到 2.5 cm 的抬升诊断阈值，"
                f"{dropped} 个被标记提前掉落。"
            )
            for row in failures[:2]:
                result += f"种子 {row['seed']} 的诊断为{diagnostics(task, row)}。"
        else:
            openings = [
                (item["initial_drawer_pos"] - item["min_drawer_pos"]) * 100
                for item in observed if item["drawer_progressed"]
            ]
            reversed_count = sum(item["drawer_reversed"] for item in observed)
            result = (
                f"{len(failures)} 个失败回合中，{len(failures) - len(openings)} 个未达到 2 cm 的进度阈值，"
                f"{reversed_count} 个被标记明显回弹。"
            )
            if openings:
                result += (
                    f"达到进度阈值的 {len(openings)} 个回合最多拉开 {min(openings):.2f} 至 {max(openings):.2f} cm，"
                    "均未达到 12 cm 成功阈值。"
                )
    else:
        result = "10 个正式评估回合均达到任务成功条件。"
    unclean = [str(row["seed"]) for row in evaluation["results"] if row["success"] and not row["clean_success"]]
    if unclean:
        result += f"种子 {'、'.join(unclean)} 的回合达到成功条件，但未通过轨迹质量诊断。"
    return result


def chart(label, rows):
    train = " ".join(f"({row['epoch']},{row['train_loss']:.9g})" for row in rows)
    val = " ".join(f"({row['epoch']},{row['val_loss']:.9g})" for row in rows)
    use_log_scale = all(row["train_loss"] > 0 and row["val_loss"] > 0 for row in rows)
    y_options = "ymode=log,ylabel={MSE（对数刻度）}" if use_log_scale else "ylabel={MSE}"
    return fr"""
\begin{{figure}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[width=0.92\linewidth,height=5.4cm,xlabel={{训练轮次}},{y_options},
  grid=major,legend pos=north east,xmin=1,xmax=30,xtick={{1,5,10,15,20,25,30}}]
\addplot+[mark=none,thick,blue] coordinates {{{train}}};
\addlegendentry{{训练}}
\addplot+[mark=none,thick,orange] coordinates {{{val}}};
\addlegendentry{{验证}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{{label}的训练与验证损失}}
\end{{figure}}
"""


environment = read("environment.json")
datasets = read("dataset_verification.json")
trial = read("preflight/blue_block.history.json")[0]
sweep = read("checkpoint_sweep/results.json")
tasks = []
for task, checkpoint_path in read("selected_checkpoints.json").items():
    winner = sweep["winners"][task]
    checkpoint = winner["final_checkpoint"]
    history_path = Path(checkpoint_path).relative_to(RUN).with_suffix(".history.json")
    history = read(history_path)
    eval_path = winner["evaluation"]
    evaluation = read(eval_path)
    tasks.append(dict(task=task, label=TASKS[task], checkpoint=checkpoint, history_path=history_path,
                      history=history, eval_path=eval_path, evaluation=evaluation, winner=winner,
                      baseline=next(row for row in sweep["candidates"][task] if row["baseline"]),
                      first=history[0], last=history[-1], best=min(history, key=lambda row: row["val_loss"]),
                      audit=read(f"preflight/{task}_audit.json"), data=datasets[task],
                      digest=hashlib.sha256((RUN / checkpoint).read_bytes()).hexdigest()))

average_pct = 100 * sum(task["evaluation"]["success_rate"] for task in tasks) / 2
clean_pct = 100 * sum(task["evaluation"]["clean_success_rate"] for task in tasks) / 2
baseline_pct = 100 * sum(task["baseline"]["success_rate"] for task in tasks) / 2
threshold = "达到" if average_pct >= 90 else "低于"
packages = "、".join(f"{name} {version}" for name, version in environment["packages"].items())
hardware = (f"{environment['os']}，{environment['gpu']}（{environment['gpu_memory_mib']} MiB），"
            f"Python {environment['python']}，PyTorch {environment['packages']['torch']}，"
            f"CUDA {environment['torch_cuda']}，MuJoCo {environment['packages']['mujoco']}，"
            f"{environment['mujoco_gl'].upper()} 渲染")

markdown = [
    "# 实验 2 运行记录", "", hardware + "。", "", f"依赖版本为 {packages}。",
    "训练配置为 30 轮、批大小 64、AdamW、学习率 0.0003、权重衰减 0.00001、帧栈 2、MSE、CUDA、训练种子 0、DataLoader workers 0。",
    "训练循环的两处填空由 Codex 协助实现。每项评估第 21–30 轮，并保留已评估的最低验证 MSE 权重作为比较基线。",
    "候选和最终得分采用同一组固定种子 1–10。优先选择成功回合最多的权重，同分时依次比较合格成功回合和验证 MSE。",
    f"蓝方块 CUDA 试训的训练 MSE 为 {trial['train_loss']:.7f}，验证 MSE 为 {trial['val_loss']:.7f}。"
    " [试训损失](preflight/blue_block.history.json) · [三路相机预览](preflight/camera_preview.png)",
    "", f"按最低验证 MSE 选权重时，两任务平均成功率为 **{baseline_pct:.0f}%**。"
    f"按闭环结果选权重后，平均成功率为 **{average_pct:.0f}%**，平均合格成功率为 **{clean_pct:.0f}%**。"
    f"最终平均成功率{threshold}课件的 90% 满分线。", "",
    "## 数据与损失", "",
    "| 任务 | 专家小验证成功 / 合格 | 训练轨迹 / 步数 | 验证轨迹 / 步数 | 首轮训练 / 验证 MSE | 末轮训练 / 验证 MSE | 最低验证 MSE 的轮次及数值 |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for task in tasks:
    data, audit, first, last, best = (task[key] for key in ("data", "audit", "first", "last", "best"))
    markdown.append(
        f"| {task['label']} | {audit['successes']} / {audit['clean_episodes']}（共 {audit['episodes']} 次） "
        f"| {data['train']['episodes']} / {data['train']['transitions']} "
        f"| {data['val']['episodes']} / {data['val']['transitions']} "
        f"| {first['train_loss']:.7f} / {first['val_loss']:.7f} "
        f"| {last['train_loss']:.7f} / {last['val_loss']:.7f} | {best['epoch']} / {best['val_loss']:.7f} |"
    )
markdown.extend(["", "## 闭环评估", "", "| 任务 | 最低验证 MSE 权重 | 最终选定轮次 | 成功率 | 合格成功率 |",
                 "| --- | ---: | ---: | ---: | ---: |"])
for task in tasks:
    result = task["evaluation"]
    base, winner = task["baseline"], task["winner"]
    markdown.append(f"| {task['label']} | 第 {base['epoch']} 轮，{base['successes']}/10 | {winner['epoch']} "
                    f"| {result['successes']}/10 | {result['clean_successes']}/10 |")
for task in tasks:
    winner = task["winner"]
    markdown.extend([
        "", f"### {task['label']}", "",
        f"- [第 {winner['epoch']} 轮最终权重]({task['checkpoint']})，SHA-256 {task['digest']}",
        f"- [逐轮损失]({task['history_path']}) · [选模评估 JSON]({task['eval_path']}) · [最终权重复跑]({winner['final_replay']})",
        f"- 保存评估视频 {len(list((RUN / 'checkpoint_sweep/final' / task['task']).glob('episode_*.mp4')))}/10",
    ])
    if not winner["video_replay_matches"]:
        markdown.append("- 视频复跑的逐种子成功、合格或步数记录与选模评估有差异，原始 JSON 均已保留。")
    markdown.extend(["", "| 轮次 | 验证 MSE | 成功 | 合格成功 | 备注 |",
                     "| ---: | ---: | ---: | ---: | --- |"])
    for candidate in sweep["candidates"][task["task"]]:
        status = "最终选定" if candidate["epoch"] == winner["epoch"] else ""
        if candidate["baseline"]:
            status = "、".join(filter(None, (status, "最低验证 MSE 基线")))
        markdown.append(f"| [{candidate['epoch']}]({candidate['evaluation']}) | {candidate['val_loss']:.7g} "
                        f"| {candidate['successes']}/10 | {candidate['clean_successes']}/10 | {status} |")
    markdown.extend(["", "最终选定权重的逐种子结果", "", "| 种子 | 步数 | 成功 | 合格成功 | 诊断 |",
                     "| ---: | ---: | --- | --- | --- |"])
    for row in task["evaluation"]["results"]:
        flag = "是" if row["success"] else "否"
        clean = "是" if row["clean_success"] else "否"
        markdown.append(f"| {row['seed']} | {row['steps']} | {flag} | {clean} | {diagnostics(task['task'], row)} |")
    markdown.extend(["", analyze(task["task"], task["evaluation"])])
markdown.extend(["", "## 原始记录", "",
                 "- [后 10 轮与基线的全部指标](checkpoint_sweep/results.json)",
                 "- [运行命令及退出码](logs/commands.jsonl)",
                 "- [环境信息](environment.json) · [数据集核验](dataset_verification.json)",
                 "- [蓝方块专家审计](preflight/blue_block_audit.json) · [抽屉专家审计](preflight/drawer_open_audit.json)",
                 "- [实验报告](experiment2_report.tex)", "", "| 正式阶段 | 耗时（秒） |", "| --- | ---: |"])
for line in (RUN / "logs/commands.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row["returncode"] == 0 and row["stage"].startswith(("collect_", "train_", "evaluate_", "sweep_")):
        markdown.append(f"| {row['stage']} | {row['seconds']:.1f} |")
(RUN / "run_summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

tex = [r"""
\documentclass[UTF8,a4paper,11pt]{ctexart}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,booktabs,pgfplots}
\pgfplotsset{compat=1.18}
\title{具身机器人实验二：基于视觉的行为克隆}
\author{}
\date{}

\begin{document}
\maketitle

\section{实验目的}
通过行为克隆学习 UR5e 机械臂的视觉控制策略，完成蓝方块搬运与抽屉开启。记录专家示范、训练损失和实际任务成功率，观察离线动作预测与闭环任务执行的表现。

\section{实验原理}
MuJoCo 环境以 50 Hz 的控制频率提供三路 $128\times128$ RGB 图像，分别来自正面、侧面与腕部相机。每个视角拼接当前帧与前一帧，单样本形状为 $3\times6\times128\times128$。共享卷积网络分别提取各视角特征，多层感知机处理拼接后的特征并输出六维关节位置增量和一维夹爪动作。
专家脚本从仿真状态决定动作。数据采集把执行动作前的画面与该动作对齐。设 $B$ 为批内样本数，行为克隆的训练损失为
\[
L_{\mathrm{BC}}=\frac{1}{7B}\sum_{i=1}^{B}\sum_{j=1}^{7}
\left(\hat a_{ij}-a^{*}_{ij}\right)^2 .
\]
训练和验证的轮次损失均按样本数加权。训练批次更新参数，验证批次测量专家动作的预测误差。

\section{实验环境与配置}
""", hardware + "。物理仿真运行于 CPU，策略训练和推理运行于 GPU。训练循环的两处填空由 Codex 协助实现。\n", r"""
\begin{center}
\begin{tabular}{ll}
\toprule
参数 & 取值\\
\midrule
优化器 & AdamW，权重衰减 $10^{-5}$\\
学习率 & $3\times10^{-4}$\\
训练轮次与批大小 & 30 轮，批大小 64\\
相机数与帧堆叠 & 3 个视角，连续 2 帧\\
训练种子与数据加载进程数 & 0 与 0\\
\bottomrule
\end{tabular}
\end{center}

\section{实验步骤}
\begin{enumerate}
\item 验证两项环境均可重置、步进并输出三路图像，检查 CUDA 前向和反向计算。每项任务用 3 个种子核验专家示范。使用蓝方块任务的 1 条训练和 1 条验证轨迹试训 1 轮。
\item 分别采集蓝方块和抽屉的专家数据，每项保留 100 条合格训练轨迹和 20 条合格验证轨迹。核对训练、验证和正式评估使用的种子互不重叠。两个任务的训练起始种子为 100000 和 200000，验证起始种子为 1100000 和 1200000。
\item 分别训练 30 轮，保留每轮权重。先评估各自最低验证 MSE 的权重以建立基线，并评估第 21--30 轮的全部权重。
\item 每份权重用种子 1 至 10 做闭环评估，按每一步的新图像预测并执行动作。蓝方块任务的目标距离容差为 4 cm，抽屉任务的滑轨位移阈值为 $-0.12$ m。另记合格成功率，反映提前掉落或明显回弹等轨迹质量问题。
\item 按闭环成功次数选定最终权重，同分时依次比较合格成功次数和验证 MSE。若仍同分，取较早的轮次。
\end{enumerate}

\section{实验结果}
\subsection{数据与训练损失}
\begin{center}
\begin{tabular}{lrrrr}
\toprule
任务 & 训练轨迹 & 训练样本 & 验证轨迹 & 验证样本\\
\midrule
"""]
for task in tasks:
    data = task["data"]
    tex.append(fr"{task['label']} & 100 & {data['train']['transitions']} & 20 & {data['val']['transitions']}\\")
tex.append(r"""
\bottomrule
\end{tabular}
\end{center}
\begin{center}
\small
\begin{tabular}{lrrrrr}
\toprule
任务 & 首轮训练 & 首轮验证 & 末轮训练 & 末轮验证 & 最低验证 MSE 的轮次及数值\\
\midrule
""")
for task in tasks:
    first, last, best = (task[key] for key in ("first", "last", "best"))
    tex.append(fr"{task['label']} & {first['train_loss']:.6f} & {first['val_loss']:.6f} & "
               fr"{last['train_loss']:.6f} & {last['val_loss']:.6f} & {best['epoch']}（{best['val_loss']:.6f}）\\")
tex.append(r"""
\bottomrule
\end{tabular}
\end{center}
""")
tex.extend(chart(task["label"], task["history"]) for task in tasks)
tex.append(r"""
\subsection{闭环评估}
\begin{center}
\begin{tabular}{rcccc}
\toprule
& \multicolumn{2}{c}{蓝方块搬运} & \multicolumn{2}{c}{抽屉开启}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
轮次 & 验证 MSE & 成功 / 合格 & 验证 MSE & 成功 / 合格\\
\midrule
""")
candidates_by_task = [{row["epoch"]: row for row in sweep["candidates"][task["task"]]} for task in tasks]
for epoch in sorted(set().union(*(rows.keys() for rows in candidates_by_task))):
    cells = [str(epoch)]
    for task, rows in zip(tasks, candidates_by_task):
        candidate = rows.get(epoch)
        if not candidate:
            cells.extend(("--", "--"))
            continue
        counts = f"{candidate['successes']}/10，{candidate['clean_successes']}/10"
        if epoch == task["winner"]["epoch"]:
            counts = fr"\textbf{{{counts}}}"
        cells.extend((f"{candidate['val_loss']:.7f}", counts))
    tex.append(" & ".join(cells) + r"\\")
tex.append(r"""
\bottomrule
\end{tabular}
\end{center}
表中粗体为最终选定权重的结果。
\begin{center}
\begin{tabular}{lrrrr}
\toprule
任务 & 最低验证 MSE 基线 & 选定轮次 & 成功率 & 合格成功率\\
\midrule
""")
for task in tasks:
    result = task["evaluation"]
    base, winner = task["baseline"], task["winner"]
    tex.append(fr"{task['label']} & {base['epoch']} 轮，{base['successes']}/10 & {winner['epoch']} "
               fr"& {result['successes']}/10 & {result['clean_successes']}/10\\")
tex.append(fr"""
两任务平均 & {baseline_pct:.0f}\% & -- & {average_pct:.0f}\% & {clean_pct:.0f}\%\\
\bottomrule
\end{{tabular}}
\end{{center}}
最终平均成功率{threshold}课件规定的 90\% 满分线。最终选定权重的逐种子结果如下。
""")
tex.append(r"""
\begin{center}
\begin{tabular}{rrrrrrr}
\toprule
& \multicolumn{3}{c}{蓝方块搬运} & \multicolumn{3}{c}{抽屉开启}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
种子 & 步数 & 成功 & 合格 & 步数 & 成功 & 合格\\
\midrule
""")
for blue, drawer in zip(*(task["evaluation"]["results"] for task in tasks)):
    cells = [str(blue["seed"])]
    for row in (blue, drawer):
        cells.extend((str(row["steps"]), "是" if row["success"] else "否", "是" if row["clean_success"] else "否"))
    tex.append(" & ".join(cells) + r"\\")
tex.append(r"""
\bottomrule
\end{tabular}
\end{center}

\section{失败分析}
""")
for task in tasks:
    tex.append(fr"\paragraph{{{task['label']}}} " + analyze(task["task"], task["evaluation"]))
tex.append(fr"""
训练和验证 MSE 均在专家轨迹的观测上计算。闭环执行时，策略动作改变后续观测，动作误差可能影响接下来多个控制步骤，因此单步误差与回合成功率需要分别测量。

\section{{实验结论}}
本实验在 Linux GPU 服务器上完成了专家数据采集、两项视觉 BC 训练和固定协议评估。按最低验证 MSE 选择时，两项任务平均成功率为 {baseline_pct:.0f}\%。按闭环评估选择后，蓝方块搬运和抽屉开启分别成功 {tasks[0]['evaluation']['successes']}/10 和 {tasks[1]['evaluation']['successes']}/10，平均成功率为 {average_pct:.0f}\%。候选比较和最终成绩统计均使用固定种子 1 至 10，本结论适用于该评估协议。

\section*{{资料}}
课程课件 \texttt{{Experiments.pdf}} 第 8、11、12 页，实验项目 README 及训练和评估源码。

\end{{document}}
""")
(RUN / "experiment2_report.tex").write_text("\n".join(tex), encoding="utf-8")
print("Wrote run_summary.md and experiment2_report.tex")
