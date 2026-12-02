import cv2, numpy as np, torch
from models.cliff_res50.cliff import CLIFF            # use cliff_hr48 for the hr48 weights
from common import constants
from common.utils import estimate_focal_length, strip_prefix_if_present
from scipy.spatial.transform import Rotation as R

from photoToJoints.dataProcessing import regressBetas

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Build the model and load weights
model = CLIFF(constants.SMPL_MEAN_PARAMS).to(device).eval()
ckpt = torch.load("data/ckpt/res50-PA45.7_MJE72.0_MVE85.3_3dpw.pt", map_location=device)
state = ckpt["model"] if "model" in ckpt else ckpt       # check ckpt.keys() if this fails
model.load_state_dict(strip_prefix_if_present(state, prefix="module."), strict=True)

def predict_betas(img_path, bbox,gender="neutral"):
    """bbox = (x1, y1, x2, y2) around one person, in pixels. Returns (10,) betas."""
    img = img_path if not isinstance(img_path, str) else cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    img_h, img_w = img.shape[:2]

    # box -> center and size (the model crops at a 256:192 aspect ratio)
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    b = max(bw * constants.CROP_IMG_HEIGHT / constants.CROP_IMG_WIDTH, bh)  # crop height in pixels

    # crop and resize to 256x192 via an affine warp
    s = constants.CROP_IMG_HEIGHT / b
    M = np.array([[s, 0, constants.CROP_IMG_WIDTH / 2 - s * cx],
                  [0, s, constants.CROP_IMG_HEIGHT / 2 - s * cy]], dtype=np.float32)
    crop = cv2.warpAffine(img, M, (constants.CROP_IMG_WIDTH, constants.CROP_IMG_HEIGHT),
                          flags=cv2.INTER_LINEAR)
    crop = (crop / 255.0 - np.array(constants.IMG_NORM_MEAN)) / np.array(constants.IMG_NORM_STD)
    x = torch.from_numpy(crop.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    # box info, normalised the way the demo does it
    f = float(estimate_focal_length(img_h, img_w))
    bi = torch.tensor([cx - img_w / 2, cy - img_h / 2, b], dtype=torch.float32)
    bi[:2] = bi[:2] / f * 2.8
    bi[2] = (bi[2] - 0.24 * f) / (0.06 * f)
    bi = bi.unsqueeze(0).to(device)

    with torch.no_grad():
        pred_rotmat, pred_betas, pred_cam_crop = model(x, bi)

    betas = pred_betas[0].cpu().numpy()  # (10,)
    rotmat = pred_rotmat[0].cpu().numpy()  # (24, 3, 3)
    poses = R.from_matrix(rotmat[:22]).as_rotvec().reshape(-1)
    betas = regressBetas(betas, gender )

    return betas, poses         # (10)
