"""Rebuildable submission, verified independently from the selected checkpoint."""
from pipeline import *
from collections import Counter
from itertools import groupby

def pct(n):
    return f'{n*100:.2f}'+r'\%'
def esc(s):
    return str(s).replace('_',r'\_').replace('%',r'\%').replace('#',r'\#')
def chart(name,metrics,path):
    train=[]
    with (path/'steps.jsonl').open() as f:
        for _,lines in groupby(map(json.loads,f),key=lambda x:(x['step']-1)//500):
            block=list(lines)
            train.append((block[-1]['step'],sum(x['loss'] for x in block)/len(block)))
    points=lambda arr:' '.join(f'({x},{y:.6g})' for x,y in arr)
    val=points((r['step'],r['loss']) for r in metrics['validation'])
    return r"""
\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[width=.96\linewidth,height=6cm,grid=major,xlabel={优化步},ylabel={损失},ymode=log,legend pos=north east]
\addplot+[blue,mark=none] coordinates {TRAINPOINTS};
\addlegendentry{训练损失（每 500 步均值）}
\addplot+[orange,mark=none] coordinates {VALIDPOINTS};
\addlegendentry{固定验证集速度均方误差}
\end{axis}
\end{tikzpicture}
\caption{STAGENAME的训练和验证曲线}
\end{figure}
""".replace('TRAINPOINTS',points(train)).replace('VALIDPOINTS',val).replace('STAGENAME',name)
def outcome(result):
    d={(r['suite'],r['semantic_variant'],r['environment_seed']):r['success'] for r in result['results']}
    assert len(d)==90
    return d
def changes(a,b):
    x,y=outcome(a),outcome(b)
    assert x.keys()==y.keys()
    return [list(k) for k in x if x[k]!=y[k]]
def diagnostic_table():
    rows=[]
    for step in (10000,30000,60000):
        paths=list((RUN/'diagnostics'/str(step)).glob('*/*.json'))
        if not paths:continue
        episodes=[read(p) for p in paths]
        assert len(episodes)==8 and all(x['checkpoint_step']==step for x in episodes)
        counts=[sum(x['success'] for x in episodes if x['suite']==name) for name in ZH]
        first=sum(x['task_state']['sequence_progress']>0 for x in episodes if x['suite']=='button_sequence')
        rows.append(f'{step} & {counts[0]}/2 & {counts[1]}/1 & {counts[2]}/1 & {first}/4 & {counts[3]}/4 & {sum(counts)}/8'+r'\\')
    if not rows:return ''
    return r"""
\subsection{阶段诊断}
每次使用相同的 8 个场景，均取变体内种子 1。两种指定物品各测一次，另测平推、向左搬运，以及红黄、黄红、蓝红和绿红四种按键顺序。这里的合计只统计完成整个任务的回合。诊断样本少且不覆盖所有变体，单独列出，不用于正式选模。
\begin{center}\small
\begin{tabular}{rrrrrrr}
\toprule 步数 & 归位 & 平推 & 搬运 & 首键正确 & 两键完成 & 合计\\\midrule
"""+'\n'.join(rows)+r"""
\bottomrule\end{tabular}
\end{center}
同一组场景中，能按对首键并不保证能够完成第二键。根据首次触发和后续事件可以区分指令选错与未能完成按压，超时的具体运动原因还需结合轨迹判断。
"""

def checkpoint_analysis(candidates):
    parts=[]
    for mode in ('main','tune'):
        group=[r for r in candidates if r['profile']==mode]
        if not group:continue
        baseline,=[r for r in group if r['validation_baseline']]
        best=min(group,key=ranking)
        delta=(best['mean']-baseline['mean'])*100
        same=baseline['epoch_step']==best['epoch_step']
        note=('两种选模方法在本阶段选中了同一权重。' if same else
              f"用闭环结果选取第 {best['epoch_step']} 步后，均值提高了 {delta:.2f} 个百分点。")
        parts.append(f"{NAMES[mode]}中，验证损失最低的第 {baseline['epoch_step']} 步权重在闭环评测中取得 {pct(baseline['mean'])}。"+note)
    details=[]
    for r in candidates:
        if r['profile']!='main' or r['epoch_step'] not in (80000,90000):continue
        s=r['by_suite']
        n=sum(s[k]['successes'] for k in ZH if k!='button_sequence')
        details.append(f"第 {r['epoch_step']} 步验证损失为 {r['validation_loss']:.6f}，前三类任务共成功 {n}/30，"
                       f"按键成功 {s['button_sequence']['successes']}/60，四任务均值为 {pct(r['mean'])}。")
    if len(details)==2:
        parts.append(''.join(details)+'两次验证损失接近，但按键和物品操作的变化方向相反。验证损失衡量专家观测下的速度预测误差，闭环执行时每个动作会改变下一次观测，连续动作的偏差可能影响接触与释放。')
    return '\n\n'.join(parts)

def tune_comparison(candidates):
    fine=[r for r in candidates if r['profile']=='tune']
    if not fine:return ''
    main=min((r for r in candidates if r['profile']=='main'),key=ranking)
    best=min(fine,key=ranking)
    before=outcome(read(Path(main['evaluation'])))
    after=outcome(read(Path(best['evaluation'])))
    assert before.keys()==after.keys()
    lines=[]
    for suite,label in ZH.items():
        transitions=Counter((before[k],after[k]) for k in before if k[0]==suite)
        counts=[transitions[t] for t in [(True,True),(False,True),(True,False),(False,False)]]
        lines.append(' & '.join([label]+list(map(str,counts)))+r'\\')
    return r"""
\subsection{精调前后的回合对照}
"""+f"将第三轮第 {main['epoch_step']} 步与精调第 {best['epoch_step']} 步按任务、指令变体和环境种子配对。两列成败发生变化的回合分别反映精调后新完成的任务和丢失的成功案例。"+r"""
\begin{center}\small
\begin{tabular}{lrrrr}
\toprule 任务 & 两次均成功 & 失败转成功 & 成功转失败 & 两次均失败\\\midrule
"""+'\n'.join(lines)+r"""
\bottomrule\end{tabular}
\end{center}
新增数据集中在少数任务，每批一半窗口来自这些示范，改变了各任务参与训练的比例。若进一步验证这种分配的影响，可固定起始权重、学习率和总步数，只调整新增窗口比例，同时跟踪原有成功回合的保持情况。
"""

def button_matrix(result):
    colors={'red':'红','yellow':'黄','blue':'蓝','green':'绿'}
    trials=Counter()
    successes=Counter()
    for r in result['results']:
        if r['suite']!='button_sequence':continue
        order=tuple(r['task_state']['expected_sequence'])
        trials[order]+=1
        successes[order]+=int(r['success'])
    assert trials==Counter({(x,y):5 for x in colors for y in colors if x!=y})
    lines=[]
    for x,name in colors.items():
        cells=['--' if x==y else f'{successes[x,y]}/5' for y in colors]
        lines.append(' & '.join([name]+cells)+r'\\')
    return r"""
\begin{center}\small
\begin{tabular}{lrrrr}
\toprule 首键 $\backslash$ 次键 & 红 & 黄 & 蓝 & 绿\\\midrule
"""+'\n'.join(lines)+r"""
\bottomrule\end{tabular}

按指令统计两次按压均成功的回合数。每种顺序只测 5 次，单个回合相当于 20 个百分点。
\end{center}
"""

def render(w,candidates,grading,video,verified):
    main=read(RUN/'main_selection.json')
    a=read(DATA/'main_audit.json')
    profiles=['main']+(['tune'] if (RUN/'tune_selection.json').exists() else [])
    curves=[];stats=[]
    for mode in profiles:
        path=RUN/'training'/mode
        m=read(path/'training_metrics.json')
        curves.append(chart(NAMES[mode],m,path))
        best=read(RUN/f'{mode}_selection.json')
        probe=next(x['probe'] for x in m['validation'] if x['step']==best['epoch_step'])
        stats.append(f"{NAMES[mode]}完成 {m['last_step']} 步，含阶段诊断用时 {m['elapsed_seconds']/3600:.2f} 小时。"
                     f"验证损失最低点为第 {m['best_step']} 步，损失为 {m['best_validation_loss']:.6f}。"
                     f"闭环最佳为第 {best['epoch_step']} 步，等权成功率 {pct(best['mean'])}。"
                     f"这一权重的 {probe['pairs']} 组语言探针中，预测差异与专家差异的范数之比中位数为 {probe['median_ratio']:.3f}。")
    tune='第三轮已达到目标，未触发额外精调。'
    if 'tune' in profiles:
        t=read(RUN/'tuning_decision.json')
        extra=read(DATA/'tune_audit.json')
        assert extra['unique']==extra['total']==1644 and not extra['near_duplicate_pairs']
        assert read(RUN/'training/tune/training_config.json')['source_sha256']==main['sha256']
        dist='、'.join(f'{ZH[k]} {v} 条' for k,v in t['allocation'].items())
        tune=(f"第三轮最佳模型首个按钮选对率为 {pct(t['first_correct'])}。为改善失败区域，额外采集 144 条成功示范，其中{dist}。"
              f"对失败指令使用新种子采集，未使用评测回合本身作为训练样本。合并后共有 {extra['unique']} 条不同的轨迹，训练集增加到 1394 条，验证集仍为 250 条。"
              f"累计屏蔽 {extra['masked']} 个人为扰动动作。按键纠偏主要覆盖首键完成后的转移和次键接近阶段。"
              "沿用第三轮最佳权重和归一化统计，重建优化器。每批使用 32 个新增窗口及 32 个旧训练窗口。"
              r"精调 30000 步，预热 750 步，视觉、语言及其余参数组学习率分别为 $3\times10^{-6}$、$10^{-6}$ 和 $10^{-5}$。")
        if t['pair_loss']:
            tune+=r"在相同观测和同一初始噪声下，对不同指令的预测速度差与专家动作差计算前 3 维均方误差，系数为 0.1。该项只参与训练。"
        else:tune+='本轮未同时满足语言响应和首按准确率的触发条件，保留原有速度损失。'
        delta=100*(read(RUN/'tune_selection.json')['mean']-main['mean'])
        tune+=f"精调前后各自最佳均值相差 {delta:+.2f} 个百分点。"
    rows=[]
    for c in candidates:
        win=c['sha256']==w['sha256']
        rate=pct(c['mean'])
        scores=[f"{c['by_suite'][k]['successes']}/{c['by_suite'][k]['rollouts']}" for k in ZH]
        rows.append(' & '.join([NAMES[c['profile']],str(c['epoch_step']),f"{c['validation_loss']:.5f}",*scores,
                    r'\textbf{'+rate+'}' if win else rate])+r'\\')
    verification=[]
    for label,res in [('选模',grading),('视频复跑',video),('提交副本',verified)]:
        verification.append(' & '.join([label]+[f"{res['by_suite'][k]['successes']}/{res['by_suite'][k]['rollouts']}" for k in ZH]+
            [pct(res['mean_task_success_rate']),pct(res['overall_success_rate'])])+r'\\')
    failures=[]
    for k,label in ZH.items():
        rs=[x for x in grading['results'] if x['suite']==k]
        fail=[x for x in rs if not x['success']]
        counts=Counter((x['failure_reason'] or 'timeout').split(':')[0] for x in fail)
        causes='、'.join(f"{dict(timeout='超时',wrong_button='按键错误',invalid_action='无效动作').get(key,esc(key))} {v} 次" for key,v in counts.items())
        text=f"共 {len(rs)} 回合，成功 {len(rs)-len(fail)} 回合。"
        if fail:text+=f"失败记录包含{causes}。"
        if k=='button_sequence':
            p=Counter(x['task_state']['sequence_progress'] for x in rs)
            text+=f"完成至少一次正确按压的有 {p[1]+p[2]} 回合，完成整个顺序的有 {p[2]} 回合。"
        if k=='selected_object':
            text+=f"失败回合中，{sum(x['gripper_open_close_transition_count']==0 for x in fail)} 次没有夹爪开合指令切换。该记录无法单独确定抓取失败的物理原因。"
        if fail:
            x=fail[0]
            text+=f"可复核的失败样例为 {esc(x['semantic_variant'])}，环境种子 {x['environment_seed']}。"
        failures.append(r'\paragraph{'+label+'}'+text)
    historical=[c for c in candidates if c['profile'] not in profiles]
    comparison=''
    if historical:
        prev=min(historical,key=ranking)
        comparison=f"历史最优均值为 {pct(prev['mean'])}。第三轮与这一结果相差 {(main['mean']-prev['mean'])*100:+.2f} 个百分点。"
    achieved='达到' if w['mean']>=.9 else '未达到'
    return r"""\documentclass[UTF8,a4paper,11pt]{ctexart}
\usepackage[margin=2.25cm]{geometry}
\usepackage{amsmath,booktabs,longtable,pgfplots}
\pgfplotsset{compat=1.18}
\title{具身机器人实验三：统一 Mini-VLA 的多任务行为克隆与闭环评测}
\author{}
\date{}
\begin{document}
\maketitle
\section{实验目标与平台}
微调课程提供的一个 Mini-VLA，在 Franka Panda 仿真中完成指定物品归位、平推罐头、左右目标搬运和顺序按键。四类任务的成功率等权平均，目标为 $90\%$。实验采用 RTX 4090 D、Python 3.13、PyTorch 2.8.0、CUDA 12.6、MuJoCo 3.10 和 NVIDIA EGL 离屏渲染。

\section{方法与基线分析}
双路 $128\times128$ RGB 图像经两个 ResNet-18 编码。BERT-mini 处理语言，MLP 编码九维机器人状态，Transformer 融合各模态。动作包含三维平移、三维旋转和夹爪控制。对专家序列 $A$ 及高斯噪声 $\epsilon$，令 $x_t=(1-t)\epsilon+tA$，学习带有效位置掩码的速度回归
\[
L=\frac{\sum_j m_j\Vert v_\theta(x_t,t,o)_j-(A_j-\epsilon_j)\Vert_2^2}{7\sum_j m_j}.
\]
早期配置使用单步预测，初始学习率 $10^{-3}$ 在第 9369 步出现非有限梯度。完整的历史首轮将学习率降到 $3\times10^{-4}$，历史第二轮进一步把语言组学习率降到 $10^{-5}$ 并增加低时刻采样。两轮各 30000 步，批大小 16。原始 384 条示范包含 84 条按键记录。对其状态和动作序列去重后只有 12 条不同轨迹，训练和验证存在重复。历史第二轮所选模型按键成功 5/60，60 次首按中有 42 次按蓝色，未能稳定地随指令改变行动。

\section{第三轮数据}
保留原有 300 条物品类示范及 12 条标准按键轨迹，增加 1188 条。物品任务采用原有水平位置 $\pm8$ mm 及偏航角 $\pm5^\circ$ 扰动。新增物品归位示范含 240 对相同布局、不同目标的轨迹。固定按键面板不动，通过公开控制接口在接近首键、转移或接近第二键时注入水平偏移，后续由原专家继续控制。仅接纳原任务判定成功的示范，记录扰动索引并截断跨越扰动的监督窗口。该方法利用人工扰动诱发纠偏，覆盖范围受专家可恢复状态限制。

\begin{center}
\begin{tabular}{lrrr}
\toprule 任务 & 训练 & 验证 & 合计\\\midrule
指定物品归位 & 500 & 100 & 600\\
平推罐头 & 150 & 30 & 180\\
左右搬运 & 300 & 60 & 360\\
顺序按键 & 300 & 60 & 360\\\midrule
总计 & 1250 & 250 & 1500\\\bottomrule
\end{tabular}
\end{center}
"""+f"""53 条试采均成功回放。正式集合的 {a['unique']} 条动作与状态序列均不同，排除 {a['masked']} 个人为扰动动作，训练集有效起点为 {a['valid_actions']} 个。仅用训练集有效样本计算归一化统计。同一按键指令下，轨迹两两逐时刻末端位置距离最大值的最小值为 {a['min_path_gap_mm']:.2f} mm。按键任务的公共路径仍然较多，整条轨迹不同并不代表所有训练窗口都独立。
"""+r"""
\section{训练配置与选模}
第三轮从课程基座恢复 16 步动作预测，每次只执行第一个动作。物理批大小为 64，四类任务依次抽取 20、8、12、24 个窗口，强调夹爪变化、按钮决策及纠偏阶段。使用 AdamW，权重衰减 $10^{-4}$，梯度范数裁剪为 1，训练 120000 步。视觉、语言、其余模块初始学习率分别为 $3\times10^{-5}$、$10^{-5}$、$10^{-4}$。预热 3000 步后按余弦衰减到初始值的 10\%。训练时以 0.8 概率取 $t=u^6$，其余取 $t=u$，其中 $u$ 在 $[0,1]$ 上均匀采样。验证使用固定噪声和均匀时刻。语言探针固定观测和噪声，在首键和次键分支上比较指令变化带来的平移速度变化。

正式评测在 17 个变体内复用固定种子，前三类各 10 回合，按键 60 回合。每回合最多 600 步，已锁定的错误按键可在无视频评测时提前记录。推理用 8 次采样、5 步欧拉积分，指令引导系数为 1。第三轮从 80000 步起每隔 5000 步评测，另计验证损失最低的权重。精调候选从 20000 至 30000 步每隔 2000 步评测，并保留最低验证损失对照。依次按等权成功率、最低单项成功率、验证损失和较早步数选模。
\subsection{后续调整}
"""+tune+'\n\\section{训练结果}\n'+'\n\n'.join(stats)+'\n'+''.join(curves)+diagnostic_table()+r"""
\clearpage
\section{闭环结果与复核}
{\small\setlength{\tabcolsep}{4pt}
\begin{longtable}{lrrrrrrr}
\toprule 阶段 & 步数 & 验证损失 & 物品 & 平推 & 左右 & 按键 & 等权均值\\\midrule\endhead
"""+'\n'.join(rows)+r"""
\bottomrule\end{longtable}}
\begin{center}\small
\begin{tabular}{lrrrrrr}
\toprule 实验 & 物品 & 平推 & 左右 & 按键 & 等权均值 & 按回合统计\\\midrule
"""+'\n'.join(verification)+r"""
\bottomrule\end{tabular}
\end{center}
"""+f"""最终选择{NAMES[w['profile']]}第 {w['epoch_step']} 步。{comparison}视频复跑和提交副本相对选模记录分别有 {len(changes(grading,video))} 和 {len(changes(grading,verified))} 个回合的成败发生变化。复测不参与重新排名。
"""+r"""
\subsection{验证损失和闭环成功率的对照}
"""+checkpoint_analysis(candidates)+r"""
按课程标准，四项成功率各占四分之一。前三类中任一回合的成败可改变均值 2.50 个百分点，按键每回合约影响 0.42 个百分点。按回合汇总时，按键占 60/90，故两种统计口径可能相差较大。
"""+tune_comparison(candidates)+r"""
\section{失败分析}
"""+'\n'.join(failures)+button_matrix(grading)+r"""
\section{总结与局限}
"""+f"""选定模型的闭环等权均值为 {pct(w['mean'])}，{achieved}课程目标。本次同时改变了数据、批次组成、预测长度、学习率与训练量，各项单独贡献仍需对照实验验证。不同轮次的验证集、动作长度和归一化统计有所变化，损失数值不宜直接比较。反复使用同一组固定种子选模可能产生选择偏差，这组成功率只描述给定评测条件。
"""+r"""
\end{document}
"""

def main():
    w=read(RUN/'selection.json');all_rows=read(RUN/'all_candidates.json')
    grading=read(Path(w['evaluation']));video=read(RUN/'final_replay/multitask_results.json')
    final=Path(os.environ.get('EXP3_SUBMISSION_DIR',RUN.parent.parent/'EmbodiedRobotics_Experiment3_Submission_V3')).resolve()
    if final.exists():
        if (RUN/'verification.json').exists() and digest(final/'models/minivla_final.pt')==w['sha256']:return
        raise FileExistsError(final)
    guard(.65)
    stage=RUN/'submission_staging';stage.mkdir(exist_ok=True)
    target=stage/'code'
    shutil.copytree(PROJECT,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns(
        'data','training_output','evaluation_output','__pycache__','*.pyc','.pytest_cache',
        'rollout_videos','alignment_output','core_output','grasp_output','task_output'))
    (stage/'models').mkdir(exist_ok=True)
    workflow=stage/'workflow';workflow.mkdir(exist_ok=True)
    for name in ('env.sh','launch.sh','supervise.sh','experiment.py','pilot_gate.py','preflight_v3.py','pipeline.py','package_v3.py','notifier.py'):
        shutil.copy2(RUN/name,workflow/name)
    model=stage/'models/minivla_final.pt'
    shutil.copy2(w['checkpoint'],model)
    assert digest(model)==w['sha256'] and digest(target/'checkpoints/minivla_base.pt')==digest(BASE)
    assert len(list(stage.rglob('*.pt')))==2 and not any(stage.rglob('*.h5*')) and not any(stage.rglob('*.hdf5'))
    assert not any(p.is_symlink() for p in stage.rglob('*'))
    verified=evaluate('verify_package',model,w['epoch_step'],RUN/'submission_verification',project=target)
    audit=dict(sha256=w['sha256'],folder=str(final),selection_score=w['mean'],
               video_score=video['mean_task_success_rate'],score=verified['mean_task_success_rate'],
               video_changes=changes(grading,video),submission_changes=changes(grading,verified),
               video_vs_copy=changes(video,verified))
    report=render(w,all_rows,grading,video,verified)
    assert report.count('{')==report.count('}') and 'TRAINPOINTS' not in report
    for loc in (stage,RUN):(loc/'experiment3_report.tex').write_text(report)
    guide=f"""# 实验三验收命令

统一模型见 [minivla_final.pt](models/minivla_final.pt)，选自{NAMES[w['profile']]}第 {w['epoch_step']} 步。
模型 SHA-256 为 `{w['sha256']}`。四任务等权均值为 {w['mean']:.2%}，提交副本复测为 {audit['score']:.2%}。
[实验报告](experiment3_report.tex) 采用 XeLaTeX 和 ctexart，可在本地编译。

## 独立评测

使用支持 NVIDIA EGL 的 Linux GPU 服务器和 Python 3.13 独立环境。系统需提供 NVIDIA 驱动和 libEGL.so.1，Debian 或 Ubuntu 缺少后者时可安装 libegl1。进入本提交目录后执行以下命令。

    cd code
    python -m pip install -r requirements-linux.txt
    export MUJOCO_GL=egl CUBLAS_WORKSPACE_CONFIG=:4096:8
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python -B evaluation/evaluate_multitask.py --checkpoint ../models/minivla_final.pt --output-dir ../evaluation_output/grade --device cuda --execute-k 1 --guidance-scale 1 --action-samples 8 --no-video --concurrency 4

入口自动读取权重中的预测长度和归一化统计。需要视频时去掉 `--no-video` 并指定新的输出目录。
评测包含 17 种变体，共 90 回合。取输出文件 `multitask_results.json` 中的 `mean_task_success_rate`。
按键一旦按错即锁定失败，无视频模式提前记录该回合。正式成绩按四任务等权平均计算。
课程基座在 code/checkpoints 内，加载推理模型时同样需要它。无需训练数据。

## 复现新一轮训练

返回提交目录，使用独立工作目录。建议预留至少 32 GiB 磁盘空间及 48 GiB 可用主机内存，本次训练的图像缓存峰值约为 36 GiB。安装上述依赖，脚本会沿用当前已激活的 Python 环境。全流程的后台监督需要 Bash 和 flock。
以下命令先重新生成第一版原始示范，再执行试采、增量采集、训练、选模和条件精调。历史基线未重新训练时仅对新候选排序。

    export WORK=$(mktemp -d "$PWD/../exp3-reproduction-XXXXXXXX")
    cp -a code "$WORK/project"
    cp -a workflow/. "$WORK/"
    cd "$WORK"
    mkdir -p project/data tmp logs mail
    source env.sh
    export EXP3_SOURCE_DATA="$WORK/project/data"
    export EXP3_SUBMISSION_DIR="$WORK/rebuilt_submission"
    export EXP3_HISTORY_DIR="$WORK/history"
    python -B project/benchmark/generate_suite_demonstrations.py --workers 4
    bash supervise.sh

中断后在同一工作目录中恢复上述环境变量并再次执行 bash supervise.sh，采集分片、训练断点和一致的评测缓存可复用。
各阶段记录保存在 logs、training 和 evaluation 中。mail 保存本地事件，复现不要求配置邮箱。若需可选邮件通知，在复现工作目录执行 python3 notifier.py setup，按提示设置本人的收件地址及 SMTP 授权。随后运行 python3 notifier.py run。程序不含个人凭据。
"""
    (stage/'验收命令.md').write_text(guide)
    assert len(list(stage.rglob('*.tex')))==1 and not any(stage.rglob('*.pdf'))
    write(RUN/'verification.json',audit)
    stage.rename(final)
    print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main()
