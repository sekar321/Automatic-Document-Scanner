"""Reproducible paired evaluation on the team's 32 images. No training/test claim."""
from pathlib import Path
import json,platform,time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scanner import load_image,automatic_document_scanner,order_points,evaluate_corners,perspective_transform,enhance_document
from validate_annotations import run as validate,COLS
import teammate_v5
ROOT=Path(__file__).resolve().parents[1]
IOU_LIMIT=.85; ERROR_LIMIT=3.0 # percentage of original diagonal
def save(p,a):
    if a is not None:
        p.parent.mkdir(exist_ok=True,parents=True); cv2.imwrite(str(p),a)
def run(root=ROOT,repeats=3):
    cv2.setNumThreads(1);validate(root)
    out=root/'results'; images=out/'images';graphs=out/'graphs'
    # Clear only generated files within the selected project, never input data.
    import shutil
    if images.exists():shutil.rmtree(images)
    for p in (images,graphs):p.mkdir(parents=True,exist_ok=True)
    conditions=pd.read_csv(root/'dataset/annotations/conditions.csv')
    gt=pd.read_csv(root/'dataset/annotations/ground_truth.csv').set_index('image')
    rows=[];thresholds=[]
    for _,c in conditions.iterrows():
        name=c.image;img=load_image(root/'dataset/raw'/name);truth=gt.loc[name,COLS].to_numpy(float).reshape(4,2)
        for strategy,filter_method in [('baseline','gaussian'),('teammate_v5','gaussian'),('enhanced','gaussian'),('robust','gaussian'),('robust','median')]:
            # Each run includes decode-excluded preprocessing, detection, full-resolution warp and enhancement.
            if strategy=='teammate_v5':
                results=[]
                for _ in range(repeats):
                    tr=teammate_v5.automatic_document_scanner(img,filter_method,'adaptive')
                    dc=tr['detected_corners']
                    results.append(dict(success=bool(tr['document_detected'] and tr['processing_mode']=='detected_document'),corners_original=dc/tr['scale'] if dc is not None else None,runtime=tr['runtime'],
                                        reason=tr['processing_mode'],status=tr['processing_mode'],processed=tr['processed']))
            else:
                results=[automatic_document_scanner(img,filter_method,'adaptive',strategy,allow_fallback=True) for _ in range(repeats)]
            r=results[-1]; times=[x['runtime']*1000 for x in results];err,nerr,iou=evaluate_corners(r['corners_original'],truth,img.shape) if r['success'] else (np.nan,np.nan,np.nan)
            passed=bool(r['success'] and iou>=IOU_LIMIT and nerr<=ERROR_LIMIT)
            rows.append(dict(image=name,angle=c.angle,lighting=c.lighting,background=c.background,strategy=strategy,
                             filter=filter_method,detected=r['success'],processed=r['processed'],processing_mode=r['status'],success=passed,corner_error_px=err,
                             normalized_error_pct=nerr,iou=iou,runtime_ms=float(np.median(times)),candidate=r['reason']))
            if strategy=='robust' and filter_method=='gaussian':
                dst=images/Path(name).stem
                save(dst/'01_input.jpg',img);save(dst/'02_grayscale.png',r['gray']);save(dst/'03_filter.png',r['filtered']);save(dst/'04_edges.png',r['edges'])
                save(dst/'05_corners.jpg',r['visualization']);save(dst/'10_candidate_map.png',r['candidate_map']);save(dst/'06_warp.jpg',r['scan']);save(dst/'07_adaptive.png',r['enhanced'])
                if r['scan'] is not None:save(dst/'08_global.png',enhance_document(r['scan'],'global'))
                # Overlay manual ground truth and detected polygon in resized frame
                canvas=r['resized'].copy();cv2.polylines(canvas,[np.rint(truth*r['scale']).astype(np.int32)],True,(255,180,0),3)
                if r['corners'] is not None:cv2.polylines(canvas,[np.rint(r['corners']).astype(np.int32)],True,(0,230,0),2)
                save(dst/'09_reference_vs_prediction.jpg',canvas)
        # Threshold-only paired comparison: manually annotated ROI on each of the 32 originals.
        # Isolate illumination from detector failures; border band is a heuristic, NOT text accuracy.
        warp=perspective_transform(img,order_points(truth)); h,w=warp.shape[:2]; band=max(2,round(.035*min(h,w)))
        mask=np.zeros((h,w),bool);mask[:band,:]=mask[-band:,:]=True;mask[:,:band]=mask[:,-band:]=True
        for method in ['global','adaptive']:
            start=time.perf_counter();outs=[]
            for _ in range(repeats):
                t=time.perf_counter();b=enhance_document(warp,method);outs.append((time.perf_counter()-t)*1000)
            thresholds.append(dict(image=name,angle=c.angle,lighting=c.lighting,background=c.background,threshold=method,
                border_black_pct=float((b[mask]==0).mean()*100),black_pct=float((b==0).mean()*100),runtime_ms=float(np.median(outs))))
            save(images/Path(name).stem/f'gt_roi_{method}.png',b)
    df=pd.DataFrame(rows); th=pd.DataFrame(thresholds);df.to_csv(out/'all_detector_metrics.csv',index=False);th.to_csv(out/'threshold_comparison.csv',index=False)
    primary=df[(df.strategy=='robust')&(df['filter']=='gaussian')].copy();primary.to_csv(out/'metrics.csv',index=False)
    primary[['image','detected','processed','processing_mode','success','candidate']].to_csv(out/'export_status.csv',index=False)
    paired=[]
    new=primary.set_index('image')
    for (strategy,flt),sub in df.groupby(['strategy','filter']):
        if strategy=='robust' and flt=='gaussian':continue
        old=sub.set_index('image');joint=old.success & new.success
        paired.append(dict(strategy=strategy,filter=flt,joint_valid=int(joint.sum()),newly_valid=int((~old.success & new.success).sum()),lost_valid=int((old.success & ~new.success).sum()),
           prior_error_px=old.loc[joint,'corner_error_px'].mean(),robust_error_px=new.loc[joint,'corner_error_px'].mean()))
    pd.DataFrame(paired).to_csv(out/'paired_comparison.csv',index=False)
    def summary(df,keys):
        return df.groupby(keys,dropna=False).agg(n=('image','size'),detected=('detected','sum'),processed=('processed','sum'),successful=('success','sum'),
                 corner_error_mean_px=('corner_error_px','mean'),norm_error_mean_pct=('normalized_error_pct','mean'),
                 mean_iou=('iou','mean'),runtime_mean_ms=('runtime_ms','mean')).reset_index().assign(success_rate_pct=lambda x:100*x.successful/x.n)
    all_summary=summary(df,['strategy','filter']);all_summary.to_csv(out/'detector_summary.csv',index=False)
    comp=summary(df[df.strategy=='robust'],['filter']);comp.to_csv(out/'filter_comparison.csv',index=False)
    for key in ['angle','lighting','background']:
        summary(primary,[key]).to_csv(out/f'by_{key}.csv',index=False)
    ts=th.groupby(['threshold','lighting']).agg(n=('image','size'),border_black_pct=('border_black_pct','mean'),black_pct=('black_pct','mean'),runtime_ms=('runtime_ms','mean')).reset_index()
    ts.to_csv(out/'threshold_summary.csv',index=False)
    df['configuration']=df.strategy+' / '+df['filter']
    plt.style.use('seaborn-v0_8-whitegrid')
    def bar(names,values,filename,ylabel,lim=None):
        fig,ax=plt.subplots(figsize=(9.0,4.8));bars=ax.bar(names,values,color=['#8193A2','#5EA0A8','#F4A261','#197C83','#3E6B89'][:len(names)])
        ax.bar_label(bars,fmt='%.2f',padding=3);ax.set_ylabel(ylabel);ax.spines[['top','right']].set_visible(False)
        if lim:ax.set_ylim(*lim)
        else:ax.set_ylim(0,max(values)*1.26+1e-5)
        fig.tight_layout();fig.savefig(graphs/filename,dpi=170);plt.close(fig)
    labs=[f'{s}\n{f}' for s,f in zip(all_summary.strategy,all_summary['filter'])]
    bar(labs,all_summary.success_rate_pct.tolist(),'success_rate.png','Validated success (%)',(0,115))
    bar(labs,all_summary.corner_error_mean_px.tolist(),'corner_error.png','Mean error on detections (px)')
    bar(labs,all_summary.runtime_mean_ms.tolist(),'runtime.png','Mean per-image median (ms)')
    piv=ts.pivot(index='lighting',columns='threshold',values='border_black_pct')
    ax=piv.plot.bar(figsize=(7.8,4.2),color=['#197C83','#E8AB59'],rot=0);ax.set_ylabel('Black pixels in border band (%)');ax.set_xlabel('Lighting');ax.legend(title='Threshold')
    for container in ax.containers:ax.bar_label(container,fmt='%.2f',padding=2)
    ax.set_ylim(0,max(1,piv.max().max()*1.25));plt.tight_layout();plt.savefig(graphs/'threshold_border.png',dpi=170);plt.close()
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,key in zip(axs,['angle','lighting','background']):
        s=pd.read_csv(out/f'by_{key}.csv');b=ax.bar(s[key],s.success_rate_pct,color='#197C83');ax.bar_label(b,labels=[f'{a}/{n}' for a,n in zip(s.successful,s.n)],padding=3);ax.set_title(key.title());ax.set_ylim(0,115);ax.tick_params(axis='x',rotation=25)
    axs[0].set_ylabel('Validated success (%)');fig.tight_layout();fig.savefig(graphs/'conditions.png',dpi=170);plt.close(fig)
    info=dict(images=len(conditions),repeats=repeats,success_rule=f'IoU >= {IOU_LIMIT}, corner error <= {ERROR_LIMIT}% of diagonal, valid warp',
              python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,pandas=pd.__version__,
              platform=platform.platform(),threads=cv2.getNumThreads(),timing='median of repeats per image, mean across images; image decode excluded. v5 runs native resized warp and fallback; new methods full resolution.',
              threshold='ground-truth ROI, 3.5% min-dimension border band, proxy for background cleanliness only')
    (out/'experiment_info.json').write_text(json.dumps(info,indent=2))
    print(all_summary.to_string(index=False)); print(ts.to_string(index=False));return df,th
if __name__=='__main__':run()
