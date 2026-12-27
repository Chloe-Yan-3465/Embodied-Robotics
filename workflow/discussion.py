"""Experimental comparisons derived from fixed, paired rollout records."""
from pathlib import Path
from experiment import RUN,read
import statistics
def diagnostic_section(table):
    folder=RUN/'reports'
    if not (folder/'offline.json').exists():return ''
    offline=read(folder/'offline.json')
    text=r"""
\subsection{模型加载和动作误差}
GPU 上严格加载课程基座后，将全部状态项与原始导出逐项比较。模型包含约 4732 万个参数，预训练来源为 LIBERO 第 21000 步。第三轮使用下游示范的状态和动作统计，双路相机保持课程环境的原生方向。下表在相同的下游归一化条件下比较固定噪声的动作预测。每条验证示范对每个可用阶段取一个中间窗口，使用五步欧拉积分。统计前六维连续动作的平均绝对误差，夹爪单独判断符号。平移和旋转均以控制指令单位表示，不能当作米或弧度。
\begin{center}\small
\begin{tabular}{lrrrr}
\toprule 模型 & 窗口数 & 首步误差 & 有效序列误差 & 夹爪首步正确率\\\midrule
"""
    for key,v in offline.items():
        name={'base':'课程基座','diagnostic.pt':'主训练 60K','step_80000.pt':'主训练 80K','step_105000.pt':'主训练 105K','step_24000.pt':'精调 24K','step_30000.pt':'精调 30K'}[Path(key).name]
        n=sum(x['n'] for x in v.values())
        avg=lambda k:sum(x[k]*x['n'] for x in v.values())/n
        text+=f"{name} & {n} & {avg('mae_first'):.6f} & {avg('mae_chunk'):.6f} & {avg('gripper')*100:.2f}"+r"\%\\"+'\n'
    text+=r"""\bottomrule\end{tabular}\end{center}
105K 在专家观测上的首步误差小于 80K，但默认闭环表现较差。离线误差无法反映策略偏离专家路线后的恢复能力。12 种原始按键示范在第 104 步的状态变化范数中位数只有约 0.000148，动作却需要从等待切换到横移。单帧输入缺少显式的阶段计时信息。
"""
    controls=[]
    for step in (60,80,95):
        p=folder/f'contrast{step}.json'
        if not p.exists():continue
        d=read(p)['scores']
        assert len(d)==4 and len({r['sha'] for r in d})==1
        controls.extend((str(step)+'K',r) for r in sorted(d,key=lambda x:(x['k'],x['n'])))
    if not controls:return text
    text+=r"""
\subsection{连续执行步数与采样次数的配对对照}
为了区分连续执行步数和采样数量的影响，将 $K$ 取 1 或 12，$N$ 取 2 或 8。复用同配置下已完成的回合并补齐其余种子，每行均覆盖同一组 90 个场景。补充对照用于解释现象，不追加到候选排名中。
"""+table(controls)
    for step in (60,80,95):
        group={(r['k'],r['n']):r for name,r in controls if name==f'{step}K'}
        if not group:continue
        effects=[100*(group[12,n]['mean']-group[1,n]['mean']) for n in (2,8)]
        text+=f"固定 {step}K 权重，当采样次数为 2 和 8 时，将连续执行步数从 1 提高到 12，四任务均值分别变化 {effects[0]:+.2f} 和 {effects[1]:+.2f} 个百分点。"
        for k in (1,12):
            b=[x for x in read(Path(group[k,2]['file']))['results'] if x['suite']=='button_sequence']
            count=sum(x['success'] for x in b)
            miss=sum(x['trace']['category']=='no_descent' for x in b)
            text+=f"取 $N=2$、$K={k}$ 时，按键成功 {count}/60，另有 {miss} 次失败在水平接近第二键后未充分下降。"
        text+='\n\n'
    text+=r"""这里将首键正确后末端与第二键的水平距离曾小于 22 mm、且在这个区域的最低高度仍高于 0.98 m 的超时，记作接近后未充分下降。该诊断只读仿真状态，策略始终只接收双路图像、语言及机器人状态，成功标准保持不变。

例如 60K 默认配置下，红后黄、种子 1 的回合在第 53 步按对了红键，后续水平距离黄键最近约 1.47 mm，在目标附近的最低高度约为 1.030 m，随后继续横移并超时。这个案例说明接近目标后仍可能错过下压时机。每步重新规划时只执行序列开头，连续执行则有机会保留已预测的阶段切换。同时，连续执行也会降低反馈频率，可能影响需要精细纠偏的抓取任务。以上实验只能度量改变推理设置的效果，未单独证明等待示范或某个网络模块是唯一原因。
"""
    return text
