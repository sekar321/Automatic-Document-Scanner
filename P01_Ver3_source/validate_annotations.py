from pathlib import Path
import pandas as pd
import numpy as np
import cv2
from scanner import load_image,order_points
ROOT=Path(__file__).resolve().parents[1]
COLS=['x_tl','y_tl','x_tr','y_tr','x_br','y_br','x_bl','y_bl']
def run(root=ROOT):
    raw=root/'dataset/raw'; original=root/'original'; out=root/'dataset/annotations'; out.mkdir(parents=True,exist_ok=True)
    g=pd.read_csv(original/'ground_truth.csv',sep=';'); c=pd.read_csv(original/'conditions.csv')
    names={p.name for p in raw.iterdir() if p.is_file()}
    assert names==set(g.image)==set(c.image) and len(names)==len(g)==len(c)==32
    assert not g.image.duplicated().any() and not c.image.duplicated().any()
    records=[]; audit=[]
    for _,r in g.iterrows():
        im=load_image(raw/r.image); h,w=im.shape[:2]
        pts=r[COLS].to_numpy(float).reshape(4,2)
        assert np.isfinite(pts).all() and ((pts[:,0]>=0)&(pts[:,0]<w)&(pts[:,1]>=0)&(pts[:,1]<h)).all(),r.image
        q=order_points(pts); assert cv2.isContourConvex(q) and cv2.contourArea(q)>0
        records.append(dict(image=r.image,**dict(zip(COLS,q.astype(int).ravel()))))
        audit.append(dict(image=r.image,width=w,height=h,ordered_changed=not np.array_equal(q,pts),
                          reference_status="visual review of original points; reordered, no point relocation",
                          coordinate_frame="EXIF-oriented display image"))
    pd.DataFrame(records).to_csv(out/'ground_truth.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'annotation_audit.csv',index=False)
    c.to_csv(out/'conditions.csv',index=False)
    return pd.DataFrame(audit)
if __name__=='__main__':print(run().to_string(index=False))
