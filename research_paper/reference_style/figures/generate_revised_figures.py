"""Reference-style diagrams and saved-evidence plots; no training or inference."""
from pathlib import Path
import base64,io,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch,Polygon
import numpy as np
from PIL import Image

BASE=Path(__file__).resolve().parent.parent
FIG=BASE/'figures';DATA=BASE/'data'
INK='#202c35';NAVY='#294f6b';PALE='#eef2f5';TEAL='#eaf1ed'
plt.rcParams.update({'font.family':'STIXGeneral','font.size':8.5,'pdf.fonttype':42,
                     'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})


def box(ax,x,y,w,h,text,fill='white',size=8,rounded=True):
    p=FancyBboxPatch((x-w/2,y-h/2),w,h,
                    boxstyle='round,pad=.025,rounding_size=.07' if rounded else 'square,pad=.025',
                    facecolor=fill,edgecolor=INK,linewidth=.7)
    ax.add_patch(p)
    ax.text(x,y,text,ha='center',va='center',fontsize=size,color=INK,
            fontfamily='DejaVu Sans',linespacing=1.25)
    return {'n':(x,y+h/2),'s':(x,y-h/2),'e':(x+w/2,y),'w':(x-w/2,y)}


def diamond(ax,x,y,w,h,text):
    p=Polygon([(x,y+h/2),(x+w/2,y),(x,y-h/2),(x-w/2,y)],
              closed=True,facecolor=PALE,edgecolor=INK,linewidth=.7)
    ax.add_patch(p)
    ax.text(x,y,text,ha='center',va='center',fontsize=7.4,
            fontfamily='DejaVu Sans',linespacing=1.2,color=INK)
    return {'n':(x,y+h/2),'s':(x,y-h/2),'e':(x+w/2,y),'w':(x-w/2,y)}


def arrow(ax,a,b,label=None,offset=(0,0),via=None):
    if via:
        points=[a]+list(via)+[b]
        for p,q in zip(points[:-2],points[1:-1]):
            ax.plot([p[0],q[0]],[p[1],q[1]],color=INK,lw=.7)
        start=points[-2]
    else:start=a
    ax.add_patch(FancyArrowPatch(start,b,arrowstyle='-|>',mutation_scale=10,
                                color=INK,linewidth=.7,shrinkA=2,shrinkB=2))
    if label:
        ax.text((a[0]+b[0])/2+offset[0],(a[1]+b[1])/2+offset[1],label,
                ha='center',va='center',fontsize=7.1,fontfamily='DejaVu Sans',
                bbox={'fc':'white','ec':'none','pad':1},color=INK)


def architecture():
    fig=plt.figure(figsize=(7.1,2.55));ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,11.6),ylim=(0,6.2));ax.axis('off')
    video=box(ax,1.15,5.45,2.0,.95,'Road video\n+ source time',PALE)
    det=box(ax,3.8,5.45,2.15,.95,'YOLOv8n\n+ ByteTrack',PALE)
    sched=box(ax,6.65,5.45,2.45,.95,'Track-aware depth\nselection + budget',TEAL)
    depth=box(ax,10.25,5.45,2.2,.95,'One shared\nrelative-depth map',PALE)
    cavity=box(ax,10.25,3.22,2.2,.95,'Robust local fit\n+ cavity gates',PALE)
    cache=box(ax,6.65,3.22,2.45,.95,'Validity + EMA\nsource age + cache',TEAL)
    quality=box(ax,3.8,3.22,2.15,.95,'Quality evidence\n+ null diagnostics',PALE)
    out=box(ax,7.15,1.04,8.35,.95,'API, stored observations, and relative 2.5D grids\nOptional GPS association and persistent human review',PALE,8)
    arrow(ax,video['e'],det['w']);arrow(ax,det['e'],sched['w'])
    arrow(ax,sched['e'],depth['w'],'run',offset=(0,.2))
    arrow(ax,sched['s'],cache['n'],'skip',offset=(.37,0))
    arrow(ax,depth['s'],cavity['n'])
    arrow(ax,cavity['w'],cache['e'],'fresh attempt',offset=(0,.75))
    arrow(ax,cache['w'],quality['e'])
    arrow(ax,quality['s'],(quality['s'][0],out['n'][1]))
    fig.savefig(FIG/'architecture_revised.pdf',bbox_inches='tight',pad_inches=.025)
    plt.close(fig)


def flowcharts():
    fig=plt.figure(figsize=(7.1,4.7))
    axes=[fig.add_axes([.012,.035,.478,.90]),fig.add_axes([.51,.035,.478,.90])]
    for ax in axes:
        ax.set(xlim=(0,8.25),ylim=(0,11.6));ax.axis('off')
    a=axes[0]
    a.text(4.1,11.35,'(a) Robust surface and cavity assessment',ha='center',fontsize=9,fontweight='bold')
    inp=box(a,3.0,10.5,4.0,.8,'Depth map + candidate ROI',PALE)
    rim=box(a,3.0,9.18,4.0,.85,'Build annulus; exclude\nneighbours and invalid pixels')
    support=diamond(a,3.0,7.65,3.5,1.5,'Support\nsufficient?')
    sample=box(a,3.0,6.10,4.0,.85,'Stratify at most\n512 reference samples')
    fit=box(a,3.0,4.57,4.0,1.0,'Batch hypotheses until\nadaptive budget is reached')
    valid=diamond(a,3.0,2.95,3.5,1.5,'Fit and cavity\ngates pass?')
    score=box(a,3.0,1.28,4.0,.95,'Return relative score\nand fit diagnostics',TEAL)
    reject=box(a,6.95,4.57,1.7,.9,'Reject\n(null)',PALE,7.7)
    arrow(a,inp['s'],rim['n']);arrow(a,rim['s'],support['n'])
    arrow(a,support['s'],sample['n'],'Yes',offset=(-.35,0))
    arrow(a,sample['s'],fit['n']);arrow(a,fit['s'],valid['n'])
    arrow(a,valid['s'],score['n'],'Yes',offset=(-.35,0))
    arrow(a,support['e'],reject['n'],'No',offset=(.35,.95),via=[(6.95,7.65)])
    arrow(a,valid['e'],reject['s'],'No',offset=(.35,-.35),via=[(6.95,2.95)])
    b=axes[1]
    b.text(4.1,11.35,'(b) Budget-aware depth scheduling',ha='center',fontsize=9,fontweight='bold')
    frame=box(b,3.0,10.5,4.0,.8,'Frame + associated tracks',PALE)
    cand=diamond(b,3.0,9.0,3.5,1.5,'Candidate\ntracks?')
    refresh=diamond(b,3.0,7.0,3.5,1.5,'Refresh\nrequested?')
    critical=diamond(b,3.0,5.05,3.5,1.5,'Critical event\nor starvation?')
    budget=diamond(b,3.0,3.03,3.5,1.5,'Budget\npressure?')
    run=box(b,3.0,1.1,4.0,.95,'Run shared depth\nand update track cache',TEAL)
    no=box(b,6.95,9.0,1.7,1.0,'No tracks:\nskip depth',PALE,7.3)
    cache=box(b,6.95,3.8,1.7,1.15,'Read\nage-limited\ncache',PALE,7.5)
    arrow(b,frame['s'],cand['n']);arrow(b,cand['e'],no['w'],'No',offset=(0,.2))
    arrow(b,cand['s'],refresh['n'],'Yes',offset=(.35,0))
    arrow(b,refresh['s'],critical['n'],'Yes',offset=(.35,0))
    arrow(b,refresh['e'],cache['n'],'No',offset=(.4,.8),via=[(6.95,7.0)])
    arrow(b,critical['s'],budget['n'],'No',offset=(.35,0))
    arrow(b,critical['w'],run['w'],'Yes',offset=(-.4,0),via=[(.5,5.05),(.5,1.1)])
    arrow(b,budget['s'],run['n'],'No',offset=(.35,0))
    arrow(b,budget['e'],cache['w'],'Yes',offset=(0,-.75),via=[(5.4,3.03),(5.4,3.8)])
    fig.savefig(FIG/'method_flowcharts.pdf',bbox_inches='tight',pad_inches=.025)
    plt.close(fig)


def tradeoffs():
    geom=json.loads((DATA/'result_geometry.json').read_text())['reference_plane_ablation']
    depth=json.loads((DATA/'result_depth_cavity.json').read_text())['depth_model_and_resolution_ablation']
    # Read inference means from the same archived CSV used by the original manuscript.
    import csv
    rows={r['arm']:r for r in csv.DictReader((DATA/'tables/depth_resolution_ablation.csv').open())}
    fig,ax=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
    ids=['B_ols_plane','C_ransac_baseline','D_optimized_msac_ransac'];x=np.arange(3)
    mean=[geom[k]['mean_latency_ms'] for k in ids];p95=[geom[k]['p95_latency_ms'] for k in ids]
    for shift,vals,color,label,hatch in [(-.18,mean,NAVY,'Mean',''),(.18,p95,'#b4c6d1','P95','//')]:
        bars=ax[0].bar(x+shift,vals,.34,color=color,edgecolor=INK,lw=.5,label=label,hatch=hatch)
        for bar,v in zip(bars,vals):ax[0].text(bar.get_x()+bar.get_width()/2,v+.22,f'{v:.2f}',ha='center',fontsize=7)
    ax[0].set(xticks=x,xticklabels=['OLS','RANSAC','Optimized'],ylabel='Region-extraction latency (ms)',ylim=(0,16))
    ax[0].legend(frameon=False,ncol=2,loc='upper left',fontsize=8)
    ax[0].set_title('(a) Synthetic region extraction',fontsize=9)
    specs=[('midas_256_fp32','M256 FP32','s',(5,5),'left'),('midas_256_fp16','M256 AC','s',(0,-12),'center'),
           ('dav2_266_fp16','D266 AC','o',(5,-4),'left'),('dav2_336_fp16','D336 AC','o',(5,-10),'left'),
           ('dav2_336_fp32','D336 FP32','^',(-6,7),'right'),('dav2_392_fp16','D392 AC','o',(5,6),'left'),
           ('dav2_518_fp16','D518 AC','o',(-5,-11),'right')]
    for key,label,marker,offset,ha in specs:
        row=rows[key];xx=float(row['inference_ms_mean']);yy=float(row['fresh_valid_coverage_pct'])
        ax[1].scatter(xx,yy,s=30,marker=marker,c=NAVY if key.startswith('dav') else '#9b6d3f',edgecolors=INK,lw=.5,zorder=3)
        ax[1].annotate(label,(xx,yy),xytext=offset,textcoords='offset points',fontsize=7,ha=ha,va='center')
    ax[1].set(xlabel='Mean depth inference latency (ms)',ylabel='Fresh-valid box coverage (%)',xlim=(0,165),ylim=(20,76))
    ax[1].set_title('(b) Depth scale and precision',fontsize=9)
    for a in ax:a.grid(alpha=.22,ls='--');a.set_axisbelow(True);a.tick_params(labelsize=8)
    fig.savefig(FIG/'geometry_depth_tradeoffs.pdf',bbox_inches='tight',pad_inches=.025);plt.close(fig)


def scheduler_states():
    d=json.loads((DATA/'result_scheduler_temporal.json').read_text())['scheduling_ablation']
    ids=['A_always_on','B_candidate_gated','C_fixed_interval','D_track_aware','E_budget_aware']
    names=['Always-on','Candidate','Fixed interval','Track-aware','Budget-aware']
    colors=[NAVY,'#9bb8cc','#d9b887','#926655','#d1d3d5']
    keys=['fresh_valid_count','cached_valid_count','fresh_invalid_count','expired_count','not_evaluated_count']
    labels=['Fresh valid','Cached valid','Fresh invalid','Expired','Not evaluated']
    fig,ax=plt.subplots(figsize=(3.45,2.45),layout='constrained');left=np.zeros(5)
    for key,label,color in zip(keys,labels,colors):
        vals=np.array([d[i][key] for i in ids]);ax.barh(names,vals,left=left,color=color,height=.58,label=label,ec='white',lw=.5);left+=vals
    ax.invert_yaxis();ax.set(xlim=(0,480),xlabel='Candidate observations')
    ax.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(-.01,-.22),fontsize=7.2)
    ax.tick_params(labelsize=8);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    fig.savefig(FIG/'scheduler_states_revised.pdf',bbox_inches='tight',pad_inches=.025);plt.close(fig)


def inspection_example():
    p=DATA/'illustration';d=json.loads((p/'archived_snapshot.json').read_text())
    crop=np.asarray(Image.open(io.BytesIO(base64.b64decode(d['source_crop_data_url'].split(',',1)[1]))))
    frame=np.asarray(Image.open(p/'annotated_frame.jpg'))
    grid=np.array([[np.nan if v is None else float(v) for v in row] for row in d['signed_residual_grid']])
    row=int(d['default_cross_sections']['row_idx'])
    fig,axes=plt.subplots(2,2,figsize=(7.1,3.7),layout='constrained')
    for ax,image,title in [(axes[0,0],frame,f"(a) Archived frame {d['frame_idx']}"),(axes[0,1],crop,'(b) Stored source ROI')]:
        ax.imshow(image);ax.axis('off');ax.set_title(title,fontsize=9)
    lim=np.nanmax(np.abs(grid));im=axes[1,0].imshow(grid,extent=[0,1,1,0],cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto',interpolation='nearest')
    axes[1,0].axhline((row+.5)/grid.shape[0],ls='--',lw=.8,c=INK)
    axes[1,0].set(xlabel='Normalized ROI x',ylabel='Normalized ROI y',title='(c) Signed relative field')
    cbar=fig.colorbar(im,ax=axes[1,0],pad=.02);cbar.set_label('Relative residual',fontsize=7);cbar.ax.tick_params(labelsize=7)
    x=(np.arange(grid.shape[1])+.5)/grid.shape[1]
    axes[1,1].plot(x,grid[row],c=NAVY,lw=1.1);axes[1,1].axhline(0,c='0.5',lw=.5)
    axes[1,1].set(xlabel='Normalized ROI x',ylabel='Relative residual',xlim=(0,1),title='(d) Horizontal section')
    axes[1,1].grid(alpha=.2)
    for ax in axes[1]:ax.tick_params(labelsize=7);ax.title.set_size(9)
    fig.savefig(FIG/'inspection_example_revised.pdf',bbox_inches='tight',pad_inches=.025);plt.close(fig)


if __name__=='__main__':
    FIG.mkdir(exist_ok=True)
    architecture();flowcharts();tradeoffs();scheduler_states();inspection_example()
    print('Generated revised architecture, two flowcharts, component plots, state plot, and archived example.')
