import unittest
from pathlib import Path
import math
import numpy as np
import cv2
from calibration import collect, solve
from geometry import ray, nominal, ShapeScale, observe, validate_camera
from tracker_core import EdgeTracker3D, Frame
from board_bundle import bundle


class GeometryTests(unittest.TestCase):
    def test_in_plane_rotation_and_real_scale_change(self):
        shape=ShapeScale()
        ref=observe(nominal(),160,120,16,64,900)
        rot=observe(nominal(),160,120,64,16,900)
        zoom=observe(nominal(),160,120,32,128,3600)
        self.assertAlmostEqual(shape.update(ref,0,1)[0],1.)
        self.assertLess(abs(shape.update(rot,0,1)[0]-1),.05)
        self.assertAlmostEqual(shape.update(zoom,0,1)[0],.5)

    def test_known_range_and_resolution(self):
        tr=EdgeTracker3D()
        for i in range(15):
            pixels=np.zeros((240,320),np.uint8)
            if i>=10: pixels[80:140,105:160]=200
            state=tr.process(Frame.from_gray(pixels,i*.04))
        tr.calibrate_depth(1.75,state)
        self.assertAlmostEqual(tr.process(Frame.from_gray(pixels,.65)).depth_m,1.75)
        a=observe(nominal(),100,90,30,40,1200)
        b=observe(nominal(),200.5,180.5,60,80,4800,640,480)
        np.testing.assert_allclose(a,b)

    def test_projected_grid(self):
        k=np.array([[230.,0,155],[0,228.,119],[0,0,1.]])
        d=np.array([-.08,.04,.001,-.0005,0.])
        world=np.zeros((54,3),np.float32)
        world[:,:2]=np.mgrid[:9,:6].T.reshape(-1,2)-[4,2.5]
        views=[]
        for i in range(12):
            rot=np.array([.3*math.sin(i),.35*math.cos(i),.02*i])
            t=np.array([i%3-1.,i%4-1.5,10.+i%5])
            views.append(cv2.projectPoints(world,rot,t,k,d)[0])
        camera,rms=solve(views)
        self.assertLess(rms,.001)
        np.testing.assert_allclose(camera[:4],[230,228,155,119],atol=.01)
        uv=cv2.projectPoints(np.array([[.4,.3,1.]]),np.zeros(3),np.zeros(3),k,d)[0].ravel()
        np.testing.assert_allclose(ray(camera,*uv),[.4,.3],atol=.0001)

    def test_bad_views_and_lens_rejected(self):
        with self.assertRaises(ValueError):solve([])
        with self.assertRaises(ValueError):validate_camera((0,)*8)
        with self.assertRaises(ValueError):validate_camera((float('nan'),)*8)
        with self.assertRaises(ValueError):collect([],np.zeros((240,320),np.uint8))
        gray=np.full((240,320),255,np.uint8)
        for j in range(7):
            for i in range(10):
                if (i+j)%2==0:gray[36+j*24:60+j*24,40+i*24:64+i*24]=0
        views=[]
        collect(views,gray)
        with self.assertRaises(ValueError):collect(views,gray)

    def test_exported_script(self):
        source=bundle(Path(__file__).parent,nominal(),.12,18)
        compile(source,"main.py","exec")
        self.assertIn("OBJECT_HEIGHT_M = 0.12",source)
        self.assertNotIn("from geometry import",source)
        self.assertNotIn("from contour_gate",source)
        self.assertIn("DIFFERENCE_THRESHOLD = 18",source)
