import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def plot_results(out, board, records, route, example, train_seed, eval_seed):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    navy, teal, orange = "#18334b", "#087970", "#ba521d"
    fig, (ax, grid) = plt.subplots(1, 2, figsize=(11, 5.6), width_ratios=[1.35, 1])
    fig.subplots_adjust(left=.08, right=.97, top=.84, bottom=.26, wspace=.22)
    ax.set_title("每 100 局的成功率", color=navy, pad=18, fontsize=15)
    for i, (episodes, recent, score) in enumerate(records):
        for x, value, color in [(i-.18, recent, orange), (i+.18, score, teal)]:
            if value is None:
                continue
            ax.bar(x, value, width=.32, color=color)
            ax.text(x, value+2, f"{value}%", ha="center", color=color)
    ax.set_xticks(range(len(records)), ["随机基线"] + [f"{r[0]} 局后" for r in records[1:]])
    ax.set_ylim(0, 115)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    ax.tick_params(length=0)
    handles = [Rectangle((0,0),1,1,color=c) for c in (orange,teal)]
    ax.legend(handles, ["最近 100 局训练", "独立评估"], loc="upper left", frameon=False)

    grid.set_title("最终评估第 1 局  /  关闭探索", color=navy, pad=18, fontsize=15)
    grid.set(xlim=(0,4), ylim=(4,0), aspect="equal")
    grid.axis("off")
    for s, tile in enumerate(board.flat):
        y, x = divmod(s, 4)
        color = {"H":navy, "S":"#a2e3d3", "G":"#ffce88"}.get(tile, "#e4f2f7")
        grid.add_patch(Rectangle((x,y),1,1,fc=color,ec="white",lw=2))
        label = str(s) + {"H":"  洞", "S":"  起点", "G":"  终点"}.get(tile,"")
        grid.text(x+.08,y+.23,label,color="white" if tile=="H" else navy)
    points = [(s%4+.5, s//4+.56) for s in route]
    for p, end in zip(points, points[1:]):
        grid.annotate("", end, p, arrowprops=dict(arrowstyle="-|>", color=teal, lw=2.5))
    grid.text(2,4.32," → ".join(map(str,route)),ha="center",color=teal)
    ep, step, s, a, ns, reward, _, _, old, target, new = example
    fig.text(.08,.11,f"训练种子 {train_seed}    /    评估种子 {eval_seed}      ·      无打滑，训练探索率 40%，评估时并列随机选。",color=navy)
    fig.text(.08,.05,f"第 {ep} 局第 {step} 步    格 {s} 向{'左下右上'[a]}到格 {ns}    奖励 {reward:g}    旧值 {old:g}    目标 {target:.8f}    新值 {new:.8f}",color=teal,fontsize=12)
    fig.savefig(out / "lake.png", dpi=150)
    plt.close(fig)
