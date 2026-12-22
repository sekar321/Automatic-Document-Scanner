"""Multichannel candidate detection: luminance, CLAHE, LAB chroma and saturation. No use of labels."""
import cv2,numpy as np
from scanner import order_points,edge_detection,_score

def detect_robust(color,gray,filtered,filter_method="gaussian"):
 """Return ranked candidate, with hue/chroma edges and all-side contrast support."""
 h,w=gray.shape
 # Reject near-uniform images, including fine noise without large-scale structure.
 # Percentile range is robust to isolated bright/noisy pixels.
 small=cv2.resize(color,(max(8,w//20),max(8,h//20)),interpolation=cv2.INTER_AREA)
 if np.max(np.percentile(small,95,axis=(0,1))-np.percentile(small,5,axis=(0,1)))<8:
  return None
 lab=cv2.cvtColor(color,cv2.COLOR_BGR2LAB)
 hsv=cv2.cvtColor(color,cv2.COLOR_BGR2HSV)
 blur5=lambda a: cv2.GaussianBlur(a,(5,5),0) if filter_method=="gaussian" else cv2.medianBlur(a,5)
 blur7=lambda a: cv2.GaussianBlur(a,(7,7),0) if filter_method=="gaussian" else cv2.medianBlur(a,7)
 clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray)
 maps=[("Canny 50/150",edge_detection(filtered)),("Canny 25/75",edge_detection(filtered,25,75,5)),("Canny 12/40",edge_detection(filtered,12,40,7)),("CLAHE Canny",edge_detection(blur5(clahe),20,60,5))]
 eu=cv2.Canny(filtered,12,40)
 for name,ch in [('Luminance',filtered),('CLAHE',clahe),('LAB a',lab[:,:,1]),('LAB b',lab[:,:,2]),('Saturation',hsv[:,:,1])]:
  # Chromatic segmentation stays useful under illumination shadows.
  blur=blur7(ch)
  _,b=cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
  for polarity,mask in [('light',b),('dark',255-b)]:
   for k in (5,13,25):
    cl=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    maps.append((name+' '+polarity+' '+str(k),cl))
  if name in ('LAB a','LAB b','Saturation'):
   e=cv2.Canny(blur,6,18)
   eu=cv2.bitwise_or(eu,e)
   maps.append((name+' Canny',cv2.morphologyEx(e,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))))
 distance=cv2.distanceTransform(255-eu,cv2.DIST_L2,3)
 labf=cv2.GaussianBlur(lab,(5,5),0).astype(np.float32)
 best=None; seen=set()
 for name,m in maps:
  cs,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
  for c in sorted(cs,key=cv2.contourArea,reverse=True)[:20]:
   area=cv2.contourArea(c)
   if area<.08*gray.size:break
   if area>.98*gray.size:continue
   # convex hull closes gaps from shadows without changing points based on GT.
   for contour in (c,cv2.convexHull(c)):
    per=cv2.arcLength(contour,True)
    for eps in (.012,.02,.035,.05):
     a=cv2.approxPolyDP(contour,eps*per,True)
     if len(a)!=4 or not cv2.isContourConvex(a):continue
     q=order_points(a)
     key=tuple(np.rint(q/4).astype(int).ravel())
     if key in seen:continue
     seen.add(key)
     v=_score(q,gray,distance)
     if v is None:continue
     # Prefer even edge evidence, not just strong text/shadow edges on some sides.
     ed=[]
     for a,b in zip(q,np.roll(q,-1,axis=0)):
      pts=np.linspace(a,b,120); xs=np.clip(np.rint(pts[:,0]).astype(int),0,w-1); ys=np.clip(np.rint(pts[:,1]).astype(int),0,h-1)
      ed.append(float((distance[ys,xs]<=3.5).mean()))
     if np.mean(ed)<.23:continue
     contrasts=[]
     center=q.mean(0)
     for aa,bb in zip(q,np.roll(q,-1,axis=0)):
      mid=np.linspace(aa,bb,80)[8:-8]; side=bb-aa
      normal=np.array([-side[1],side[0]])/max(1.,np.linalg.norm(side))
      if np.dot(normal,center-(aa+bb)/2)<0:normal=-normal
      ip=np.rint(mid+normal*9).astype(int); op=np.rint(mid-normal*9).astype(int)
      for z in (ip,op):z[:,0]=np.clip(z[:,0],0,w-1);z[:,1]=np.clip(z[:,1],0,h-1)
      diff=labf[ip[:,1],ip[:,0]]-labf[op[:,1],op[:,0]]
      contrasts.append(float(np.median(np.linalg.norm(diff,axis=1))))
     score=v[0]+.45*min(ed)+.9*min(1,min(contrasts)/16)+.55*min(1,np.median(contrasts)/23)
     if best is None or score>best[0]:best=(score,q,name,v,ed,m)
 return best

