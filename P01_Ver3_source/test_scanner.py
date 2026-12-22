import unittest
from pathlib import Path
import numpy as np
import cv2
from scanner import order_points,evaluate_corners,automatic_document_scanner,load_image
from main import process,build_app,batch_process
ROOT=Path(__file__).resolve().parents[1]
class ScannerTests(unittest.TestCase):
    def test_order_unique(self):
        points=np.array([[0,30],[30,0],[60,30],[30,60]])
        r=order_points(points)
        self.assertEqual(len(np.unique(r,axis=0)),4)
        self.assertTrue(cv2.isContourConvex(r))
    def test_same_polygon(self):
        pts=np.array([[0,0],[100,0],[100,150],[0,150]],np.float32)
        err,norm,iou=evaluate_corners(pts,np.roll(pts,2,axis=0),(200,200))
        self.assertAlmostEqual(err,0);self.assertAlmostEqual(iou,1)
    def test_blank(self):
        self.assertFalse(automatic_document_scanner(np.full((500,600,3),120,np.uint8))['success'])
    def test_real_input(self):
        r=automatic_document_scanner(load_image(ROOT/'dataset/raw/raw1.jpeg'))
        self.assertTrue(r['success']);self.assertEqual(r['enhanced'].ndim,2)
        self.assertTrue(set(np.unique(r['enhanced'])).issubset({0,255}))
    def test_callback(self):
        im=cv2.cvtColor(load_image(ROOT/'dataset/raw/raw1.jpeg'),cv2.COLOR_BGR2RGB)
        status,scan,gray,edge,overlay,file=process(im,'median','global',90)
        self.assertIsNotNone(scan);self.assertTrue(Path(file).exists());self.assertTrue(status.startswith('Kandidat'))
    def test_ui_build(self):
        self.assertIsNotNone(build_app())
    def test_no_image(self):
        self.assertIsNone(process(None,'gaussian','adaptive',0)[1])
    def test_manual_corners(self):
        im=np.full((200,300,3),120,np.uint8)
        r=automatic_document_scanner(im,manual_corners=np.array([[20,20],[280,20],[280,180],[20,180]]))
        self.assertEqual(r['status'],'manual');self.assertFalse(r['success']);self.assertTrue(r['processed'])
    def test_fallback_is_not_detection(self):
        r=automatic_document_scanner(np.full((500,600,3),120,np.uint8),allow_fallback=True)
        self.assertTrue(r['processed']);self.assertFalse(r['success']);self.assertEqual(r['status'],'fallback_full_frame')
    def test_batch_zip(self):
        import tempfile,zipfile,pandas as pd
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'test.zip'
            with zipfile.ZipFile(f,'w') as z:z.write(ROOT/'dataset/raw/raw13.jpeg','raw13.jpeg')
            status,out=batch_process(f,'gaussian','adaptive',0,True)
            self.assertIsNotNone(out)
            with zipfile.ZipFile(out) as z:
                self.assertIn('export_status.csv',z.namelist())
                df=pd.read_csv(z.open('export_status.csv'))
                self.assertTrue(df.processed.iloc[0]);self.assertEqual(len(df),1)
    def test_color_and_rotation(self):
        img=load_image(ROOT/'dataset/raw/raw13.jpeg')
        a=automatic_document_scanner(img,threshold_method='color')
        b=automatic_document_scanner(img,threshold_method='color',rotation=90)
        self.assertEqual(a['enhanced'].shape[:2],b['enhanced'].shape[1::-1])
if __name__=='__main__':unittest.main()
