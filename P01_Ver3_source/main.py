"""Gradio: scan one photo, manually correct four corners, or scan a ZIP batch."""
import tempfile, zipfile
from pathlib import Path
import cv2
import gradio as gr
import numpy as np
import pandas as pd
from scanner import automatic_document_scanner, load_image

IMAGE_EXTS={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
MAX_ZIP_FILES=100
MAX_UNCOMPRESSED=300*1024*1024

def rgb(image):
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB) if image is not None and image.ndim==3 else image

def process(image,filter_method,threshold,rotation,points=None,manual=False,fallback=False):
    if image is None:return "Pilih foto terlebih dahulu.",None,None,None,None,None
    if manual and (points is None or len(points)!=4):
        return "Tandai tepat empat sudut dokumen pada foto sebelum koreksi manual.",None,None,None,None,None
    try:
        bgr=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
        r=automatic_document_scanner(bgr,filter_method,threshold,rotation=int(rotation),manual_corners=points if manual else None,allow_fallback=fallback)
        labels={"detected":"Kandidat dokumen ditemukan — periksa overlay", "manual":"Koreksi manual berhasil", "fallback_full_frame":"Fallback seluruh frame — bukan deteksi dokumen", "warp_failed":"Koreksi perspektif gagal", "not_detected":"Dokumen belum terdeteksi"}
        status=f"{labels.get(r['status'],r['status'])} | {r['runtime']*1000:.1f} ms | {r['reason']}"
        if not r['processed']:return status,None,r['gray'],r['edges'],rgb(r['visualization']),None
        path=Path(tempfile.mkdtemp(prefix='p01_scan_'))/'document_scan.png'
        if not cv2.imwrite(str(path),r['enhanced']):raise IOError('Gagal menyimpan hasil')
        return status,rgb(r['enhanced']),r['gray'],r['edges'],rgb(r['visualization']),str(path)
    except (ValueError,cv2.error,IOError) as exc:
        return f"Gagal: {exc}",None,None,None,None,None

def reset_points(image):
    return [],image,"0/4 titik ditandai"

def select_point(image,points,evt:gr.SelectData):
    if image is None:return [],None,"Unggah foto dahulu."
    points=list(points or [])
    if len(points)==4:return points,draw_points(image,points),"4/4 titik — hapus bila ingin memilih kembali."
    x,y=map(int,evt.index)
    if x<0 or y<0 or x>=image.shape[1] or y>=image.shape[0]:return points,draw_points(image,points),"Koordinat di luar foto."
    if [x,y] not in points:points.append([x,y])
    return points,draw_points(image,points),f"{len(points)}/4 titik ditandai"

def draw_points(image,points):
    if image is None:return None
    im=np.array(image).copy();radius=max(5,round(min(im.shape[:2])*.008))
    for n,(x,y) in enumerate(points,1):
        cv2.circle(im,(x,y),radius,(255,80,40),-1)
        cv2.putText(im,str(n),(x+radius,y),cv2.FONT_HERSHEY_SIMPLEX,max(.6,radius/9),(255,50,30),2)
    return im

def undo_point(image,points):
    pts=list(points or [])[:-1];return pts,draw_points(image,pts),f"{len(pts)}/4 titik ditandai"

def batch_process(zip_path,filter_method,threshold,rotation,fallback):
    """No extraction of untrusted filenames; bounded input and unique safe exports."""
    if not zip_path:return "Upload ZIP terlebih dahulu.",None
    try:
        out=Path(tempfile.mkdtemp(prefix='p01_batch_'))
        with zipfile.ZipFile(zip_path) as z:
            members=[m for m in z.infolist() if not m.is_dir() and Path(m.filename).suffix.lower() in IMAGE_EXTS and not Path(m.filename).name.startswith('._')]
            if not members:raise ValueError("ZIP tidak berisi gambar.")
            if len(members)>MAX_ZIP_FILES or sum(m.file_size for m in members)>MAX_UNCOMPRESSED:
                raise ValueError("Maksimal 100 gambar dan 300 MB setelah dekompresi.")
            rows=[]
            target=out/'scan_results.zip'
            with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as result:
                for i,m in enumerate(members,1):
                    name=f'{i:03d}_{Path(m.filename).stem}'
                    # A numbered filename prevents collisions; zip entries always have a safe basename.
                    raw=out/f'{i:03d}{Path(m.filename).suffix.lower()}'
                    try:
                        raw.write_bytes(z.read(m)); image=load_image(raw)
                        r=automatic_document_scanner(image,filter_method,threshold,rotation=int(rotation),allow_fallback=fallback)
                        files=[('corner_detect',r['visualization']),('perspective_or_fallback',r['scan']),('enhanced',r['enhanced'])]
                        for folder,img in files:
                            if img is not None:
                                ok,buf=cv2.imencode('.png',img)
                                if not ok:raise IOError("Gagal mengodekan PNG")
                                result.writestr(f'{folder}/{name}.png',buf.tobytes())
                        rows.append(dict(image=m.filename,detected=r['success'],processed=r['processed'],mode=r['status'],reason=r['reason'],runtime_ms=round(r['runtime']*1000,2)))
                    except (ValueError,IOError,cv2.error) as exc:
                        rows.append(dict(image=m.filename,detected=False,processed=False,mode='error',reason=str(exc),runtime_ms=None))
                    finally:
                        if raw.exists():raw.unlink()
                df=pd.DataFrame(rows);result.writestr('export_status.csv',df.to_csv(index=False))
            return f"{len(df)} foto • {int(df.detected.sum())} kandidat otomatis • {int(df.processed.sum())} keluaran • {int((df['mode']=='fallback_full_frame').sum())} fallback. Kandidat bukan akurasi.",str(target)
    except (ValueError,zipfile.BadZipFile,IOError) as exc:return f"ZIP gagal: {exc}",None

def build_app():
    with gr.Blocks(title="P01 Automatic Document Scanner — Ver3") as app:
        gr.Markdown("# Automatic Document Scanner\nDeteksi batas dokumen, koreksi perspektif resolusi asli, dan enhancement. Periksa batas hijau sebelum menyimpan hasil.")
        with gr.Tab("Scan satu foto"):
            points=gr.State([])
            with gr.Row():
                with gr.Column():
                    photo=gr.Image(type="numpy",label="Foto asli • klik empat sudut untuk manual",sources=["upload"])
                    with gr.Row():
                        filtering=gr.Radio(["gaussian","median"],value="gaussian",label="Filtering")
                        output=gr.Radio(["adaptive","global","grayscale","color"],value="adaptive",label="Keluaran")
                    rotation=gr.Radio([0,90,180,270],value=0,label="Rotasi hasil (derajat searah jarum jam)")
                    fallback=gr.Checkbox(value=False,label="Boleh output seluruh frame jika gagal (fallback)")
                    scan_btn=gr.Button("Scan otomatis",variant="primary")
                    with gr.Accordion("Koreksi manual — klik empat sudut di foto asli",open=False):
                        preview=gr.Image(label="Titik manual",interactive=False)
                        count=gr.Textbox(value="0/4 titik ditandai",interactive=False,label="Jumlah titik")
                        with gr.Row():
                            undo=gr.Button("Undo titik");clear=gr.Button("Hapus semua")
                            manual_btn=gr.Button("Scan titik manual",variant="primary")
                with gr.Column():
                    result=gr.Image(label="Hasil scan",format="png",interactive=False)
                    status=gr.Textbox(label="Status proses",interactive=False)
                    download=gr.File(label="Unduh PNG",interactive=False)
            with gr.Accordion("Tahapan Computer Vision",open=False):
                with gr.Row():
                    gray=gr.Image(label="Grayscale",interactive=False)
                    edges=gr.Image(label="Canny dasar",interactive=False)
                    overlay=gr.Image(label="Batas terpilih",interactive=False)
            photo.select(select_point,[photo,points],[points,preview,count])
            photo.change(reset_points,[photo],[points,preview,count])
            clear.click(reset_points,[photo],[points,preview,count]);undo.click(undo_point,[photo,points],[points,preview,count])
            ins=[photo,filtering,output,rotation,points]
            outs=[status,result,gray,edges,overlay,download]
            def run_auto(image,f,t,r,p,fb):return process(image,f,t,r,p,False,fb)
            def run_manual(image,f,t,r,p):return process(image,f,t,r,p,True,False)
            scan_btn.click(run_auto,ins+[fallback],outs,api_name="scan")
            manual_btn.click(run_manual,ins,outs,api_name="manual_scan")
        with gr.Tab("Batch ZIP"):
            batch=gr.File(label="ZIP foto (maksimal 100 gambar)",file_types=[".zip"],type="filepath")
            bfilter=gr.Radio(["gaussian","median"],value="gaussian",label="Filtering")
            bout=gr.Radio(["adaptive","global","grayscale","color"],value="adaptive",label="Keluaran")
            brot=gr.Radio([0,90,180,270],value=0,label="Rotasi")
            bfb=gr.Checkbox(value=True,label="Sertakan fallback seluruh frame (ditandai di CSV)")
            btn=gr.Button("Scan batch",variant="primary")
            summary=gr.Textbox(label="Ringkasan",interactive=False)
            archive=gr.File(label="Unduh ZIP hasil",interactive=False)
            btn.click(batch_process,[batch,bfilter,bout,brot,bfb],[summary,archive],api_name="batch_scan")
        gr.Markdown("Deteksi otomatis menghasilkan kandidat, bukan jaminan akurat. Fallback dan koreksi manual tidak dihitung sebagai keberhasilan deteksi otomatis.")
    return app
if __name__=="__main__":
    build_app().launch(server_name="127.0.0.1",share=False)
