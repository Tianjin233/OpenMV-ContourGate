"""Manual and checkerboard intrinsics, normalized to the full 320 x 240 sensor stream."""
import cv2
import numpy as np
from geometry import validate_camera

PATTERN = (9, 6)


def collect(views, gray):
    if gray is None or gray.shape != (240, 320):
        raise ValueError("请先连接 QVGA 相机")
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
    if not found:
        raise ValueError("未发现完整的 9 × 6 内角点，请调整距离、角度和光线")
    if any(min(np.linalg.norm(corners-old),np.linalg.norm(corners[::-1]-old)) / np.sqrt(len(corners)) < 6 for old in views):
        raise ValueError("角点位置与已采集视图接近，请移动或倾斜标定板")
    views.append(corners)


def solve(views):
    if len(views)<8:
        raise ValueError("至少采集 8 个不同视角，包含横向和纵向倾斜")
    coords = np.zeros((54,3),np.float32)
    coords[:,:2] = np.mgrid[:9,:6].T.reshape(-1,2)
    rms,K,D,rotations,_ = cv2.calibrateCamera([coords]*len(views),views,(320,240),
                                               None,None,flags=cv2.CALIB_FIX_K3)
    normals=np.array([cv2.Rodrigues(rot)[0][:,2] for rot in rotations])
    if min(np.ptp(normals[:,:2],axis=0)) < .18:
        raise ValueError("视角差异不足，请增加左右、俯仰方向的倾斜")
    if not np.isfinite(rms) or rms>1.0:
        raise ValueError(f"重投影 RMS {rms:.3f} px，请重新采集清晰视图")
    camera=validate_camera([K[0,0],K[1,1],K[0,2],K[1,2],*D.ravel()[:4]])
    return camera, rms
