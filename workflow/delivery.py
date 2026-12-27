"""Build only after the selected policy has passed independent evaluation."""
import json,shutil,zipfile,hashlib,re
from pathlib import Path
from experiment import RUN,PROJECT,read,write,digest,GIB

def rate(x):return f'{100*x:.2f}'+r'\%'
def table(rows):
    lines=[]
    for name,r in rows:
        lines.append(' & '.join([name,str(r['k']),str(r['n']),str(r['count']),*[rate(x) for x in r['rates']],rate(r['mean'])])+r'\\')
    return r"""
{\small\setlength{\tabcolsep}{3pt}
\begin{longtable}{lrrrrrrrr}
\toprule 模型或阶段 & $K$ & $N$ & 回合 & 归位 & 平推 & 搬运 & 按键 & 均值\\\midrule\endhead
"""+'\n'.join(lines)+r"""
\bottomrule\end{longtable}}
"""
def render(rows,best,default,video,copy,stop):
    stop=stop.replace('%',r'\%')
    v3=RUN.parent/'exp3_20261216_v3'
    old=(v3/'experiment3_report.tex').read_text().split(r'\section{总结与局限}')[0]
    old=old.replace('最终选择第三轮','V3 阶段选择第三轮').replace(r'\section{实验目标与平台}',r'\section{实验目标与平台}'+'\n前半部分记录 V3 基线，最终模型与验收结果见末节。')
    search=read(RUN/'reports/search.json')
    text=old+r"""
\clearpage
\section{第四轮诊断与推理实验}
核验了课程基座、训练权重和归一化统计。基座为 LIBERO 预训练的 Mini-VLA，使用 16 步动作序列。专家在按键任务第 84 至 103 步包含连续的零平移命令，随后切换到水平移动。零平移指令并不保证实际末端完全静止。将每次重规划后执行的动作数记为 $K$，将流采样次数记为 $N$，比较重复规划与分段执行的表现。所有任务共用同一模型和一组推理参数。
\subsection{固定权重的参数筛查}
第一轮每种指令各取一个场景，复筛每种指令取三个场景。这些分数用于筛查，正式选模需完成 90 回合。第四轮的候选范围涵盖各轮后 2/3 保存的权重。历史实验仅能使用已保留的权重。
"""+table([(r['id'],r) for r in search['quick']+search['mid']])
    from discussion import diagnostic_section
    text+=diagnostic_section(table)
    if not (RUN/'training').exists():
        text+='现有权重已满足两次独立复跑的停止标准，第四轮仅调整推理设置，没有更新模型参数。'
    for mode,title in [('A','按键等待及移动切换重采样'),('B','冻结视觉与语言骨干和批归一化统计'),('C','混入 360 条新纠偏示范，每批 13 个新增窗口'),('D','从课程基座重新训练')]:
        root=RUN/'training'/mode
        if not (root/'training_metrics.json').exists():continue
        m=read(root/'training_metrics.json');cfg=read(root/'training_config.json')
        text+=r'\subsection{实验 '+mode+'，'+title+'}\n'
        text+=f"共 {m['last_step']} 步，有效批量 64，预热 {cfg['warmup_steps']} 步，动作模块峰值学习率为 {cfg['new_module_lr']:.6f}。最低验证损失为 {m['best_validation_loss']:.6f}，出现在第 {m['best_step']} 步。"
        points=' '.join(f"({x['step']},{x['loss']:.6g})" for x in m['validation'])
        text+=r"""
\begin{center}\begin{tikzpicture}
\begin{axis}[width=.9\linewidth,height=5cm,xlabel={训练步},ylabel={验证损失},ymode=log]
\addplot coordinates {"""+points+r"""};
\end{axis}\end{tikzpicture}\end{center}
"""
    text+=r'\section{完整闭环评测}'+'\n各行代表独立记录，m 表示第三轮主训练，t 表示上一轮精调，数字以千步计。字母 A 至 D 后为该实验优化步数。'+table([(('原记录' if r['tag']=='archive' else '默认复测' if r['tag']=='default_check' else '')+r['id'],r) for r in rows])
    rep=RUN/'reports'/f"repeat_{best['id']}_{best['k']}_{best['n']}.json"
    checks=[('独立复跑'+str(i+1),r) for i,r in enumerate(read(rep))] if rep.is_file() else []
    text+=r'\section{最终模型与复核}'+'\n'+f"选择 {best['id']}，按四项等权计算的选模成绩为 {rate(best['mean'])}。停止原因是{stop}。"+table([('默认配置',default)]+checks+[('视频复跑',video),('提交复测',copy)])
    failed=read(Path(copy['file']))['results']
    buttons=[r for r in failed if r['suite']=='button_sequence']
    text+=f"提交复测中，{sum(r['task_state']['sequence_progress']>0 for r in buttons)}/60 回合按对首键，{sum(r['success'] for r in buttons)}/60 完成完整顺序。"
    text+=f"共成功 {sum(x['success'] for x in failed)}/90 回合。评分类别等权，因此最终成绩取四个任务成功率的算术平均。"
    errors=[x for x in failed if not x['success']]
    if errors:
        text+="提交副本的失败场景包括"+'、'.join(x['semantic_variant'].replace('_',r'\_')+f"（种子 {x['environment_seed']}）" for x in errors[:8])+"。"
    if best['id']=='m95' and (RUN/'reports/contrast95.json').exists():
        paired=read(RUN/'reports/contrast95.json')['paired']['0-2']
        text+=r"""
\subsection{同一权重在相同场景中的变化}
固定 95K 权重及两次采样，将每次连续执行的动作从 1 步改为 12 步。按相同指令与种子对齐，以下统计每类任务成功状态发生变化的回合数。
\begin{center}\small
\begin{tabular}{lrr}
\toprule 任务 & 失败转成功 & 成功转失败\\\midrule
"""
        for k,name in zip(('selected_object','push_can','left_right','button_sequence'),('归位','平推','左右搬运','按键')):
            text+=f"{name} & {paired[k]['gain']} & {paired[k]['loss']}"+r"\\"+'\n'
        text+=r"""\bottomrule\end{tabular}\end{center}
同一 95K 权重下，默认配置的 10 个平推回合中有 8 次物品首尾水平位移不足 5 mm。采用连续 12 步、两次采样时全部完成。按键任务也显示出相同方向的改善。每次模型仍生成 16 步，执行其中的 12 步后重新读取图像和状态。其余 4 步直接丢弃。所有成绩均依赖验收命令指定的参数，直接采用脚本默认值会得到不同表现。
"""
    text+=r'\section{结论与局限}'+'\n'
    text+=f"提交副本在统一参数 $K={best['k']}$、$N={best['n']}$ 下的四任务均值为 {rate(copy['mean'])}，相对同一模型的默认复跑变化了 {(copy['mean']-default['mean'])*100:+.2f} 个百分点。"
    text+=r"""本次使用相同的评测种子筛选模型与推理配置，存在选择偏差。复跑用于观察重复性，无法代替未见布局的泛化测试。失败分类依赖末端轨迹与接触状态，单个超时不能独立证明等待动作造成失败。
\end{document}
"""
    assert text.count('{')==text.count('}') and text.count(r'\end{document}')==1
    return text

def deliver(rows,best,default,video,stop,checkpoint,evaluate,desc):
    from runner import guard
    guard(1.3)
    final=RUN.parent.parent/'EmbodiedRobotics_Experiment3_Submission_V4'
    stage=RUN/'submission_staging'
    if not final.exists():
        stage.mkdir(exist_ok=True)
        shutil.copytree(PROJECT,stage/'code',dirs_exist_ok=True,ignore=shutil.ignore_patterns('data','__pycache__','*.pyc','.pytest_cache','*.pending'))
        (stage/'models').mkdir(exist_ok=True)
        model=stage/'models/minivla_final.pt'
        shutil.copy2(checkpoint,model)
        assert digest(model)==best['sha']
        workflow=stage/'workflow';workflow.mkdir(exist_ok=True)
        for p in [*RUN.glob('*.py'),*RUN.glob('*.sh')]:shutil.copy2(p,workflow/p.name)
        # Include the V3 training workflow and the two files updated since V3.
        history=RUN.parent/'exp3_20261216_v3'
        origin=workflow/'v3'
        origin.mkdir(exist_ok=True)
        for p in [*history.glob('*.py'),*history.glob('*.sh')]:shutil.copy2(p,origin/p.name)
        (origin/'project').mkdir(exist_ok=True)
        for name in ['index_v3.py','collect_v3.py']:shutil.copy2(history/'project'/name,origin/'project'/name)
        copy=evaluate(best['id'],(best['k'],best['n']),tag='submission',project=stage/'code',override=model)
        write(RUN/'reports/submission.json',copy)
        tex=render(rows,best,default,video,copy,stop)
        for root in [stage,RUN/'reports']:(root/'experiment3_report.tex').write_text(tex)
        cmd='python -B evaluation/evaluate_multitask.py --device cuda --checkpoint ../models/minivla_final.pt --concurrency 4 --no-video --guidance-scale 1'
        wrapper=stage/'evaluate_selected.sh'
        wrapper.write_text('#!/usr/bin/env bash\nset -eu\ncd -- "$(dirname -- "$0")/code"\nexport MUJOCO_GL=egl CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\nmkdir -p ../evaluation_output\nOUT=$(mktemp -d ../evaluation_output/selected-XXXXXXXX)\n'+cmd+f" --execute-k {best['k']} --action-samples {best['n']}"+' --output-dir "$OUT"\necho "$OUT/multitask_results.json"\n')
        wrapper.chmod(0o755)
        guide=f"""# 统一 Mini-VLA 验收
模型 {best['id']}，统一使用 --execute-k {best['k']} --action-samples {best['n']}。第一条评测命令用于验收，第二条为默认参数对照。SHA-256 为 {best['sha']}。选模成绩 {best['mean']:.2%}，提交复测 {copy['mean']:.2%}。
在支持 NVIDIA EGL 的 Linux GPU 服务器和 Python 3.13 独立环境中，从提交目录运行下列命令。系统应提供 libEGL.so.1。

    python -m pip install -r code/requirements-linux.txt
    bash evaluate_selected.sh

该脚本为每次验收新建输出目录，调用课程评测入口。如需手动对照，返回提交根目录执行下列命令。

    cd code
    python -m pip install -r requirements-linux.txt
    export MUJOCO_GL=egl CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    {cmd} --execute-k {best['k']} --action-samples {best['n']} --output-dir ../evaluation_output/selected
    {cmd} --execute-k 1 --action-samples 8 --output-dir ../evaluation_output/default

读取各自 multitask_results.json 的 mean_task_success_rate。重新测试时使用新的空输出目录。无需训练数据。
## 训练复现

返回提交根目录，下面的可选操作用于从课程基座重新训练 V3。新建独立工作区，先复制通用代码，再覆盖 V3 当时使用的采集及索引脚本。需充足的磁盘、主机内存和 CUDA 算力。重新训练受硬件和浮点运算影响，模型文件哈希可能与提交权重不同。

    export WORK=$(mktemp -d "$PWD/../retrain-XXXXXXXX")
    cp -a code "$WORK/project"
    cp -a workflow/v3/. "$WORK/"
    cd "$WORK"
    mkdir -p project/data tmp logs mail
    source env.sh
    export EXP3_SOURCE_DATA="$WORK/project/data"
    export EXP3_SUBMISSION_DIR="$WORK/rebuilt_submission"
    export EXP3_HISTORY_DIR="$WORK/history"
    python -B project/benchmark/generate_suite_demonstrations.py --workers 4
    bash supervise.sh

V3 主训练保存的模型位于 training/main/step_95000.pt。第四轮调度源码位于 workflow，依赖原始运行目录的历史权重和示范索引，仅用于研究复现。独立验收不需要这些资料或邮箱授权。
"""
        (stage/'验收命令.md').write_text(guide)
        assert len(list(stage.rglob('*.pt')))==2 and not any(p.is_symlink() or p.suffix in ('.hdf5','.h5','.mp4','.sent','.pdf') for p in stage.rglob('*'))
        stage.rename(final)
    assert digest(final/'models/minivla_final.pt')==best['sha']
    copy=read(RUN/'reports/submission.json')
    archive=final.with_suffix('.zip');temp=final.with_suffix('.zip.partial')
    if not archive.exists():
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in sorted(final.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(final.parent))
        with zipfile.ZipFile(temp) as z:
            assert not z.testzip()
            with z.open(final.name+'/models/minivla_final.pt') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==best['sha']
        temp.rename(archive)
    write(RUN/'reports/archive.json',dict(sha256=digest(archive),path=str(archive),model=best['sha']))
    return desc(best)+f"。默认 {default['mean']:.2%}，视频 {video['mean']:.2%}，副本复测 {copy['mean']:.2%}。{stop}。提交包 {archive}"
