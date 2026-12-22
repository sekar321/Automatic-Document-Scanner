"""Synthetic robustness check (not a replacement for unseen real photos)."""
from pathlib import Path
import numpy as np, cv2, pandas as pd
from scanner import automatic_document_scanner,evaluate_corners
ROOT=Path(__file__).resolve().parents[1]
def run(root=ROOT):
    cv2.setNumThreads(1)
    rng=np.random.default_rng(20261222)
    W,H=960,720
    rows=[]
    for i in range(16):
        # Independent, procedural examples: varied paper, shadows, background colors,
        # in-plane rotations and perspective; known corners from the generator.
        base=np.array([rng.integers(35,175),rng.integers(45,190),rng.integers(45,185)],np.float32)
        bg=np.clip(base+rng.normal(0,4,(H,W,1)),0,255).astype(np.uint8)
        paper=np.full((520,360,3),rng.integers(185,255),np.uint8)
        for y in range(35,495,19):cv2.line(paper,(25,y),(rng.integers(170,330),y),(60,60,60),2)
        theta=rng.uniform(-.5,.5);R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        quad=(np.array([[-190,-265],[190,-265],[190,265],[-190,265]])+rng.normal(0,18,(4,2)))@R.T+[W/2,H/2]
        quad=np.array(quad,np.float32)
        M=cv2.getPerspectiveTransform(np.array([[0,0],[359,0],[359,519],[0,519]],np.float32),quad)
        warp=cv2.warpPerspective(paper,M,(W,H));mask=cv2.warpPerspective(np.full(paper.shape[:2],255,np.uint8),M,(W,H))
        comp=np.where(mask[:,:,None]>0,warp,bg)
        if i%2:
            yy,xx=np.mgrid[:H,:W]
            shadow=np.where(xx+.5*yy>rng.uniform(450,900),.60,1.).astype(np.float32)
            comp=np.clip(comp*shadow[:,:,None],0,255).astype(np.uint8)
        r=automatic_document_scanner(comp)
        e,n,iou=evaluate_corners(r['corners_original'],quad,comp.shape) if r['success'] else (np.nan,np.nan,np.nan)
        rows.append(dict(case=f'synthetic_{i+1:02d}',type='document',shadow=bool(i%2),detected=r['success'],success=bool(r['success'] and n<=3 and iou>=.85),corner_error_px=e,iou=iou))
    for i,im in enumerate([np.full((H,W,3),100,np.uint8),np.tile(np.linspace(30,180,W,dtype=np.uint8)[None,:,None],(H,1,3)),np.clip(rng.normal(110,6,(H,W,3)),0,255).astype(np.uint8)]):
        r=automatic_document_scanner(im)
        rows.append(dict(case=f'negative_{i+1:02d}',type='no_document',shadow=False,detected=r['success'],success=not r['success'],corner_error_px=np.nan,iou=np.nan))
    pd.DataFrame(rows).to_csv(root/'results/synthetic_stress.csv',index=False)
    print(pd.DataFrame(rows).groupby('type').agg(n=('case','size'),passed=('success','sum')).to_string());return rows
if __name__=='__main__':run()
