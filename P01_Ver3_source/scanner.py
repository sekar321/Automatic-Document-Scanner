"""P01 scanner: classical OpenCV, no learned model. Detection uses only pixels."""
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1000

def load_image(path):
    """Decode in display orientation, consistent with visual annotations."""
    with Image.open(path) as im:
        return cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR)

def order_points(points):
    """Sort cyclically around center, then start at geometric upper-left.
    Unlike sum/difference extrema alone, every point appears exactly once.
    """
    p=np.asarray(points,np.float32).reshape(4,2)
    if not np.isfinite(p).all() or len(np.unique(p,axis=0))!=4:
        raise ValueError("Four distinct corners required")
    center=p.mean(0)
    p=p[np.argsort(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))]
    p=np.roll(p,-int(np.argmin(p.sum(1))),axis=0)
    return p.astype(np.float32)

def preprocessing(image, method="gaussian"):
    if image is None or image.ndim!=3 or min(image.shape[:2])<32:
        raise ValueError("Gambar harus berwarna dan minimal 32 x 32 piksel.")
    h,w=image.shape[:2]; factor=min(1.,MAX_SIDE/max(h,w))
    nw,nh=max(1,round(w*factor)),max(1,round(h*factor))
    res=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA) if factor<1 else image.copy()
    gray=cv2.cvtColor(res,cv2.COLOR_BGR2GRAY)
    if method=="gaussian": filt=cv2.GaussianBlur(gray,(5,5),0)
    elif method=="median": filt=cv2.medianBlur(gray,5)
    else: raise ValueError("Filter harus gaussian atau median.")
    return res,gray,filt,np.array([nw/w,nh/h],np.float32)

def edge_detection(filtered, low=50, high=150, k=3):
    edges=cv2.Canny(filtered,low,high)
    return cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))

def _score(q, gray, distance):
    h,w=gray.shape; area=cv2.contourArea(q); frac=area/(h*w)
    sides=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
    if not .10<=frac<=.97 or min(sides)<.10*min(h,w): return None
    if not cv2.isContourConvex(q): return None
    qn=np.rint(q).astype(np.int32)
    # Edge support sampled along each side; tolerate 3 px around boundary.
    edge_support=[]
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        pts=np.linspace(a,b,120); xs=np.clip(np.rint(pts[:,0]).astype(int),0,w-1); ys=np.clip(np.rint(pts[:,1]).astype(int),0,h-1)
        edge_support.append(float((distance[ys,xs]<=3.5).mean()))
    # Contrast across sides. A whole-image border should not win.
    center=q.mean(0); inner=[]; outer=[]
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        mid=np.linspace(a,b,60)[5:-5]; direction=center-mid
        direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-6)
        ip=mid+direction*8; op=mid-direction*8
        good=(op[:,0]>=0)&(op[:,0]<w)&(op[:,1]>=0)&(op[:,1]<h)&(ip[:,0]>=0)&(ip[:,0]<w)&(ip[:,1]>=0)&(ip[:,1]<h)
        if good.any():
            ii=np.rint(ip[good]).astype(int); oo=np.rint(op[good]).astype(int)
            ii[:,0]=np.clip(ii[:,0],0,w-1);ii[:,1]=np.clip(ii[:,1],0,h-1);oo[:,0]=np.clip(oo[:,0],0,w-1);oo[:,1]=np.clip(oo[:,1],0,h-1)
            inner.extend(gray[ii[:,1],ii[:,0]].astype(float));outer.extend(gray[oo[:,1],oo[:,0]].astype(float))
    contrast=float(np.median(np.array(inner)-np.array(outer))) if inner else 0
    border=float(((q[:,0]<3)|(q[:,1]<3)|(q[:,0]>w-4)|(q[:,1]>h-4)).mean())
    support=float(np.mean(edge_support))
    # Geometry, edge evidence and brighter interior; not a probability.
    score=1.4*frac+1.4*support+.65*min(1,max(-1,contrast/45))-.38*border
    return score,support,frac,contrast

def detect_corners(filtered, gray, strategy="enhanced"):
    primary=edge_detection(filtered)
    if strategy=="baseline":
        candidates,_=cv2.findContours(primary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(candidates,key=cv2.contourArea,reverse=True)[:20]:
            q=cv2.approxPolyDP(c,.02*cv2.arcLength(c,True),True)
            if len(q)==4 and cv2.isContourConvex(q) and cv2.contourArea(q)>1000:
                pts=q.reshape(4,2); s=pts.sum(1); d=np.diff(pts,axis=1).ravel()
                rect=pts[[s.argmin(),d.argmin(),s.argmax(),d.argmax()]].astype(np.float32)
                if len(np.unique(rect,axis=0))==4: return rect,primary,None,"Canny baseline"
        return None,primary,None,"No valid quadrilateral"
    if strategy!="enhanced": raise ValueError("Unknown strategy")
    maps=[("Canny 50/150",primary),("Canny 25/75",edge_detection(filtered,25,75,5)),("Canny 12/40",edge_detection(filtered,12,40,7))]
    _,otsu=cv2.threshold(filtered,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    maps.append(("Otsu segmentation",cv2.morphologyEx(otsu,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))))
    edge_union=cv2.Canny(filtered,12,40)
    distance=cv2.distanceTransform(255-edge_union,cv2.DIST_L2,3)
    best=None
    for name,m in maps:
        cs,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cs,key=cv2.contourArea,reverse=True)[:35]:
            if cv2.contourArea(c)<.08*gray.size: break
            perimeter=cv2.arcLength(c,True)
            for eps in (.012,.02,.035,.05):
                a=cv2.approxPolyDP(c,eps*perimeter,True)
                if len(a)!=4 or not cv2.isContourConvex(a): continue
                q=order_points(a)
                v=_score(q,gray,distance)
                if v is None: continue
                if best is None or v[0]>best[0]:best=(v[0],q,name,v)
    if best is None or best[3][1]<.23:
        return None,primary,None,"No sufficiently supported quadrilateral"
    return best[1],primary,best[0],best[2]

def perspective_transform(image,corners):
    tl,tr,br,bl=np.asarray(corners,np.float32)
    w=round(max(np.linalg.norm(tr-tl),np.linalg.norm(br-bl)))
    h=round(max(np.linalg.norm(bl-tl),np.linalg.norm(br-tr)))
    if min(w,h)<2 or max(w,h)>10000: raise ValueError("Invalid warp size")
    dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
    return cv2.warpPerspective(image,cv2.getPerspectiveTransform(np.asarray(corners,np.float32),dst),(w,h))

def enhance_document(image, method="adaptive"):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    if method=="global":
        return cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    if method=="adaptive":
        # Equivalent physical window to the initial 21 px at 1000 px resolution.
        block=max(3,int(round(21*max(gray.shape)/1000))|1)
        return cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,block,10)
    raise ValueError("Threshold harus global atau adaptive.")

def automatic_document_scanner(image,filter_method="gaussian",threshold_method="adaptive",strategy="robust",rotation=0,manual_corners=None,allow_fallback=False):
    if rotation not in (0,90,180,270): raise ValueError("Rotation must be 0/90/180/270")
    if threshold_method not in ("global","adaptive","grayscale","color"): raise ValueError("Unknown output method")
    start=time.perf_counter()
    res,gray,filt,scale=preprocessing(image,filter_method)
    candidate_map=None
    if manual_corners is not None:
        full=order_points(manual_corners)
        h,w=image.shape[:2]
        if not cv2.isContourConvex(full) or cv2.contourArea(full)<.01*h*w or np.any(full<0) or np.any(full[:,0]>=w) or np.any(full[:,1]>=h):
            raise ValueError("Empat titik manual harus membentuk polygon cembung di dalam foto.")
        corners=full*scale; edges=edge_detection(filt); score=None;reason="Manual correction"
    elif strategy=="robust":
        from robust import detect_robust
        best=detect_robust(res,gray,filt,filter_method)
        edges=edge_detection(filt);corners=None;score=None;reason="No sufficiently supported quadrilateral"
        if best is not None:
            score,corners,reason,_,_,candidate_map=best
    else:
        corners,edges,score,reason=detect_corners(filt,gray,strategy)
    overlay=res.copy(); scan=enhanced=None;full_corners=None;status="not_detected"
    if corners is not None:
        cv2.polylines(overlay,[np.rint(corners).astype(np.int32)],True,(0,230,0),3)
        for i,(x,y) in enumerate(np.rint(corners).astype(int)):
            cv2.circle(overlay,(x,y),6,(0,0,255),-1)
            cv2.putText(overlay,str(i+1),(x+7,max(15,y)),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
        full_corners=corners/scale
        try:
            scan=perspective_transform(image,full_corners);status="manual" if manual_corners is not None else "detected"
        except (cv2.error,ValueError) as exc:
            reason=str(exc);status="warp_failed";scan=None
    if scan is None and allow_fallback:
        scan=image.copy();status="fallback_full_frame"
        cv2.putText(overlay,"FALLBACK - FULL FRAME",(15,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,180,255),2)
    if scan is not None:
        if rotation==90: scan=cv2.rotate(scan,cv2.ROTATE_90_CLOCKWISE)
        elif rotation==180: scan=cv2.rotate(scan,cv2.ROTATE_180)
        elif rotation==270: scan=cv2.rotate(scan,cv2.ROTATE_90_COUNTERCLOCKWISE)
        if threshold_method=="color":enhanced=scan.copy()
        elif threshold_method=="grayscale":enhanced=cv2.cvtColor(scan,cv2.COLOR_BGR2GRAY)
        else:enhanced=enhance_document(scan,threshold_method)
    return dict(success=status=="detected",processed=enhanced is not None,status=status,reason=reason,runtime=time.perf_counter()-start,
                corners=corners,corners_original=full_corners,score=score,scale=scale,resized=res,gray=gray,filtered=filt,
                edges=edges,candidate_map=candidate_map,visualization=overlay,scan=scan,enhanced=enhanced)

def evaluate_corners(pred,truth,shape):
    """Best cyclic/reversed correspondence, geometric error in display frame."""
    if pred is None: return np.nan,np.nan,np.nan
    p=order_points(pred); g=order_points(truth)
    err=min(np.linalg.norm(p-np.roll(a,k,axis=0),axis=1).mean() for a in (g,g[::-1]) for k in range(4))
    diag=np.hypot(*shape[:2]); a=cv2.contourArea(p);b=cv2.contourArea(g)
    inter,_=cv2.intersectConvexConvex(p,g); union=a+b-inter
    return float(err),float(err/diag*100),float(inter/union if union>0 else 0)
