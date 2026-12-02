"""Regenerate paper diagrams and plots from archived inputs; never runs a model."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent.parent
FIG = BASE / "figures"
DATA = BASE / "data"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, BLUE, TEAL, GREY = "#233747", "#eaf0f5", "#e7f1ee", "#f1f2f3"


def node(ax, xy, width, height, label, fill=BLUE, size=8.3):
    x, y = xy
    patch = FancyBboxPatch((x, y), width, height,
                          boxstyle="round,pad=0.025,rounding_size=0.06",
                          linewidth=0.8, edgecolor=INK, facecolor=fill)
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
            fontsize=size, fontfamily="DejaVu Sans", color=INK, linespacing=1.45)
    return {"n": (x+width/2, y+height), "s": (x+width/2, y),
            "e": (x+width, y+height/2), "w": (x, y+height/2)}


def edge(ax, a, b, text=None, offset=(0, 0), dashed=False, rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11,
                                linewidth=0.85, color=INK,
                                linestyle="--" if dashed else "-",
                                connectionstyle=f"arc3,rad={rad}",
                                shrinkA=3, shrinkB=3))
    if text:
        ax.text((a[0]+b[0])/2+offset[0], (a[1]+b[1])/2+offset[1], text,
                ha="center", va="center", fontsize=7.7, color=INK,
                fontfamily="DejaVu Sans", bbox=dict(fc="white", ec="none", pad=1.3))


def architecture():
    fig, ax = plt.subplots(figsize=(7.1, 4.0))
    ax.set(xlim=(0, 9.9), ylim=(0, 5.8)); ax.axis("off")
    video = node(ax, (0.2,4.8), 2.3,.65,"Road video\n+ source timestamp")
    det = node(ax, (3.4,4.8), 2.3,.65,"YOLOv8n\n+ ByteTrack")
    sched = node(ax, (6.8,4.8), 2.7,.65,"Causal depth scheduler\ntrack state + soft budget", TEAL)
    cache = node(ax, (3.4,3.05), 2.3,.65,"Per-track cache\nage and validity", GREY)
    depth = node(ax, (6.8,3.05), 2.7,.65,"Shared full-frame\nrelative depth map")
    quality = node(ax, (.2,1.45), 2.3,.65,"Heuristic quality\n+ missing evidence", TEAL)
    state = node(ax, (3.4,1.45), 2.3,.65,"Measurement state\nscore, source, age", GREY)
    surface = node(ax, (6.8,1.45), 2.7,.65,"Robust road reference\n+ core residual gates")
    output = node(ax, (.2,.05), 9.3,.75,"Observation and track artifacts  |  Relative 2.5D grids\nOptional GPS synchronization and human review", GREY, 8.0)
    edge(ax,video["e"],det["w"]); edge(ax,det["e"],sched["w"])
    edge(ax,sched["s"],depth["n"],"run",(.28,0))
    edge(ax,sched["w"],cache["n"],"skip",(-.05,-.08))
    edge(ax,depth["s"],surface["n"])
    edge(ax,surface["w"],state["e"],"fresh extraction",(0,.57))
    edge(ax,cache["s"],state["n"],"bounded reuse",(.58,0))
    edge(ax,state["w"],quality["e"])
    edge(ax,quality["s"],(quality["s"][0], output["n"][1]))
    fig.savefig(FIG/"fig1_architecture.pdf", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def lifecycle():
    fig, ax = plt.subplots(figsize=(3.45, 3.35))
    ax.set(xlim=(0,5.7), ylim=(0,5.5)); ax.axis("off")
    queued=node(ax,(.12,4.56),2.1,.55,"QUEUED",size=8)
    init=node(ax,(.12,3.4),2.1,.55,"INITIALIZING",size=8)
    run=node(ax,(.12,2.24),2.1,.55,"RUNNING",TEAL,size=8)
    complete=node(ax,(.12,1.08),2.1,.55,"COMPLETED",TEAL,size=8)
    cancel=node(ax,(3.25,2.82),2.15,.55,"CANCELLING",GREY,size=8)
    cancelled=node(ax,(3.25,1.08),2.15,.55,"CANCELLED",GREY,size=8)
    edge(ax,queued['s'],init['n']);edge(ax,init['s'],run['n']);edge(ax,run['s'],complete['n'])
    edge(ax,init['e'],cancel['n'],"cancel",(.2,.13))
    edge(ax,run['e'],cancel['w'])
    edge(ax,cancel['s'],cancelled['n'],"boundary",(.48,0))
    ax.text(2.85,.42,"Errors / restart interruption can produce FAILED.\nQueued jobs can be cancelled before initialization.",
            ha="center",va="center",fontsize=6.9,color=INK,fontfamily="DejaVu Sans",linespacing=1.6)
    fig.savefig(FIG/"fig7_job_lifecycle.pdf", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def temporal():
    d=json.loads((DATA/"result_scheduler_temporal.json").read_text())["temporal_filtering_ablation"]
    arms=["raw","legacy_ema_zero_clamp","validity_aware_ema","rolling_median_validity_ema"]
    names=["Raw","Legacy EMA","Validity EMA","Median + validity"]
    colors=["#a1a7ad","#7696ad","#397f88","#254f65"]
    fig,axes=plt.subplots(2,1,figsize=(3.45,3.35),layout="constrained")
    for ax,key,xlab in [(axes[0],"mean_step_to_step_diff","Mean step-to-step variation (relative units)"),
                       (axes[1],"step_response_at_f12_target_0_22","Response at frame 12 (target = 0.22)")]:
        vals=[d[a][key] for a in arms]
        ax.barh(names,vals,color=colors,height=.6)
        ax.invert_yaxis();ax.set_xlabel(xlab,fontsize=7.4);ax.tick_params(labelsize=7)
        ax.set_xlim(0,max(vals)*1.32)
        for j,v in enumerate(vals): ax.text(v+max(vals)*.025,j,f"{v:.5f}",va="center",fontsize=7)
        ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    axes[1].axvline(.22,ls="--",lw=.8,color="#9a542d")
    fig.savefig(FIG/"fig8_temporal_tradeoff.pdf",bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


def archived_example():
    example=DATA/"illustration"
    d=json.loads((example/"archived_snapshot.json").read_text())
    raw=base64.b64decode(d['source_crop_data_url'].split(',',1)[1])
    crop=np.asarray(Image.open(io.BytesIO(raw)))
    frame=np.asarray(Image.open(example/"annotated_frame.jpg"))
    grid=np.array([[np.nan if v is None else float(v) for v in r] for r in d['signed_residual_grid']])
    row=int(d['default_cross_sections']['row_idx'])
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.65),layout="constrained")
    axes[0,0].imshow(frame);axes[0,0].axis('off')
    axes[0,0].set_title(f"(a) Archived annotated frame {d['frame_idx']}",fontsize=9)
    axes[0,1].imshow(crop);axes[0,1].axis('off')
    axes[0,1].set_title("(b) Stored source ROI",fontsize=9)
    lim=float(np.nanmax(np.abs(grid)))
    im=axes[1,0].imshow(grid,extent=[0,1,1,0],cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto',interpolation='nearest')
    axes[1,0].axhline((row+.5)/grid.shape[0],color=INK,lw=.9,ls='--')
    axes[1,0].set(xlabel='Normalized ROI x',ylabel='Normalized ROI y')
    axes[1,0].set_title('(c) Signed relative residual grid',fontsize=9)
    cb=fig.colorbar(im,ax=axes[1,0],pad=.02);cb.ax.tick_params(labelsize=7)
    cb.set_label('Uncalibrated residual',fontsize=7)
    x=(np.arange(grid.shape[1])+.5)/grid.shape[1]
    axes[1,1].plot(x,grid[row],color='#397f88',lw=1.3)
    axes[1,1].axhline(0,color='0.5',lw=.6)
    axes[1,1].set(xlabel='Normalized ROI x',ylabel='Signed relative residual',xlim=(0,1))
    axes[1,1].grid(alpha=.2)
    axes[1,1].set_title('(d) Horizontal section (dashed row)',fontsize=9)
    for ax in axes[1]: ax.tick_params(labelsize=7)
    fig.savefig(FIG/'fig9_archived_inspection.pdf',bbox_inches='tight',pad_inches=.03)
    plt.close(fig)


if __name__=='__main__':
    FIG.mkdir(exist_ok=True)
    architecture(); lifecycle(); temporal(); archived_example()
    print('Generated architecture, job lifecycle, temporal plot, and archived inspection illustration.')
