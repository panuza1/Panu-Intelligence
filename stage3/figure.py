"""Render the accuracy-cost Pareto comparisons from audited results."""
from pathlib import Path

from panu.benchmark import read_json
from stage3.data import ROOT


def create(root=ROOT, target=Path("docs/stage3-pareto.png")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary=read_json(root/"analysis.json")
    fig, axes=plt.subplots(1,3,figsize=(13.5,4.4),sharey=False)
    panels=[("GSM8K","router","gsm",["static","symbol","adaptive","sc3","long"]),
            ("Fresh constraints","router","fresh",["direct","static","adaptive","sc3","long"]),
            ("Hard mathematics and AIME","contest",None,["direct","interactive","unavailable"])]
    names=dict(direct="Direct",symbol="Symbolic",adaptive="Adaptive",focused="Correction",
               sc3="Vote@3",long="Long direct",interactive="Interactive",unavailable="Tool withheld",
               static="Static route")
    colors=dict(direct="#314e78",symbol="#a7522d",adaptive="#00795f",focused="#7e4488",
                sc3="#42566f",long="#85705b",interactive="#00795f",unavailable="#85705b",static="#8a3535")
    for ax,(title,phase,group,chosen) in zip(axes,panels,strict=True):
        data=summary[phase]["groups"][group] if group else summary[phase]["pooled"]
        pts={k:data["methods"][k] for k in chosen}
        plotted_frontier=sorted((v["output"],100*v["accuracy"]) for k,v in pts.items()
                             if not any(other["output"]<=v["output"] and other["accuracy"]>=v["accuracy"]
                                        and (other["accuracy"]>v["accuracy"] or other["output"]<v["output"])
                                        for other in pts.values()))
        if plotted_frontier:
            xs,ys=zip(*plotted_frontier)
            ax.step(xs,ys,where="post",linestyle="--",color="#8799a5",linewidth=1,zorder=1)
        for key,v in pts.items():
            ax.scatter(v["output"],v["accuracy"]*100,color=colors[key],s=48,label=names[key],zorder=2)
        ax.set_title(title,loc="left",fontsize=12,fontweight="bold")
        ax.set_xlabel("Generated tokens per problem")
        ax.set_ylabel("Exact accuracy (%)")
        ax.set_ylim(0,105)
        ax.grid(alpha=.16)
        ax.legend(frameon=False,fontsize=8,loc="best")
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Qwen3-4B accuracy and measured generation cost",x=.04,ha="left",fontweight="bold",fontsize=16)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(target,dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    create()
