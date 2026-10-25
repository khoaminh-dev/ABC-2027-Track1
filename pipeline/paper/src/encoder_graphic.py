"""Compact CNN illustration made from parallel perspective feature planes.

The time vector is identical in every plane; only range and channel depth
change. Thin orange slices are operations, not extra feature tensors.
"""
import numpy as np
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch


BLUE = '#2495E5'
BLUE_EDGE = '#205E91'
ORANGE = '#FFAD42'
GREEN = '#36B99D'
INK = '#263645'


def draw_encoder(ax, text, panel, standalone=False):
    panel(ax,18,'a','Shared range encoder · convolution, activation and range pooling')
    # A plane's diagonal is time (400 throughout); its vertical is range.
    tx, ty, cy = 48, -24, 112

    def plane(x, h):
        return np.array([[x,cy-h/2],[x+tx,cy-h/2+ty],
                         [x+tx,cy+h/2+ty],[x,cy+h/2]])

    def stack(x, h, depth, n, fill, edge, alpha=.28):
        # Back-to-front composition retains translucent internal channel lines.
        for offset in np.linspace(depth,0,n):
            ax.add_patch(Polygon(plane(x+offset,h),closed=True,
                         fc=fill,ec=edge,lw=.48,alpha=alpha))
        ax.add_patch(Polygon(plane(x,h),closed=True,fill=False,ec=edge,lw=.8))
        ax.add_patch(Polygon(plane(x+depth,h),closed=True,fill=False,ec=edge,lw=.7))
        for vertex in [0,2,3]:
            p=plane(x,h)[vertex]
            ax.plot([p[0],p[0]+depth],[p[1],p[1]],color=edge,lw=.65,alpha=.8)

    # Compact neighboring stacks; channels become thicker as range tapers.
    stages=[(42,100,7,2),(168,66,27,9),(302,42,43,13),(447,27,57,17),(600,13,57,17)]
    # A fine continuous dependency line joins the centers behind the planes.
    ax.add_patch(FancyArrowPatch((48,100),(705,100),arrowstyle='-|>',
                 mutation_scale=7,lw=.7,color='#92A1AD',zorder=0))
    for i,(x,h,depth,n) in enumerate(stages):
        if i:
            px,ph,pd,_=stages[i-1]
            # Light tapered envelope makes range reduction visible, without
            # introducing an additional computational operation.
            a=plane(px+pd+(7 if i>1 else 0),ph)
            b=plane(x,h)
            ax.add_patch(Polygon([a[1],b[1],b[2],a[2]],fc='#EFF5F8',
                                 ec='none',alpha=.65,zorder=0))
        stack(x,h,depth,n,GREEN if i==4 else BLUE,
              '#467F66' if i==4 else BLUE_EDGE,.34 if i==4 else .23)
        if 0<i<4:
            stack(x+depth+3,h,5,2,ORANGE,'#AF7136',.68)

    centers=[72,207,350,502,651]
    names=['Input / radar','Conv2D 1 → GELU','Conv2D 2 → GELU',
           'Conv2D 3 → GELU','Adaptive avg. pool']
    dims=['2 × 400 × 368','12 × 400 × 92','24 × 400 × 23',
          '32 × 400 × 12','32 × 400 × 4']
    for x,name,dim in zip(centers,names,dims):
        text(ax,x,170,name,size=7.0,weight='bold')
        text(ax,x,185,dim,size=7.3)
    for x,label in zip(centers[1:],['k 3×9 · s 1×4 · p 1×4',
                'k 3×7 · s 1×4 · p 1×3','k 1×5 · s 1×2 · p 0×2','range 12 → 4']):
        text(ax,x,199,label,size=6.4,color='#536575')
    text(ax,72,199,'C × T × R',size=6.4,color='#536575')

    # Axis cue uses the same projection as the actual feature planes.
    ax.annotate('',xy=(90,47),xytext=(57,63),
                arrowprops=dict(arrowstyle='->',lw=.65,color='#596D7D'))
    text(ax,127,55,'T = 400',size=6.6,color='#536575')
    text(ax,31,108,'Range',size=6.5,rot=90,color='#536575')
    text(ax,459,47,'Range ↓     Channels ↑     Time unchanged',size=7.1,color='#536575')

    for x,fill,label in [(34,BLUE,'Feature maps / Conv2D'),(235,ORANGE,'GELU'),(330,GREEN,'Adaptive average pooling')]:
        ax.add_patch(Rectangle((x,212),9,7,fc=fill,ec='#61788A',lw=.5))
        text(ax,x+15,215.5,label,size=6.8,ha='left')
    text(ax,690,215.5,'Schematic; not to scale',size=6.5,ha='right',color='#536575')

    if standalone:
        ax.plot([25,695],[235,235],color='#D7E0E6',lw=.6)
        text(ax,360,252,'Each orange slice is a separate GELU operation; the tensor shape is unchanged.',size=7.7)
        text(ax,360,270,'Tensor labels: channels × time × range. Kernel, stride and padding: time × range.',size=7.7)
        text(ax,360,288,'One encoder is shared across all three radars. No intermediate pooling or dropout.',size=7.7)
