import os
from argparse import ArgumentParser
import cv2
import numpy as np
from tqdm import tqdm
import scipy.stats
from scipy.signal import fftconvolve

OVERLAY_ALPHA = 0.3
REFRAME_ASPECT_RATIO = (9,16)
VIDEO_RESOLUTION = (1280, 720)

all_crops_gt = []
all_crops_pred = []

def find_max_sum_position(image, box_shape):

    box_kernel = np.ones(box_shape, dtype=int)
    convolution_result = fftconvolve(image, box_kernel, mode='same')
    # Find the position with the maximum sum
    max_position = np.unravel_index(np.argmax(convolution_result), convolution_result.shape)
    return max_position


def get_crop_points(saliency_map_path, reduce_factor=0.8, reframe=False):

    saliency_map = cv2.imread(saliency_map_path)

    assert saliency_map is not None, "saliency map is None"

    if reframe:
        fx, fy = compute_scaling_factors(VIDEO_RESOLUTION)
        fx*=reduce_factor
        fy*=reduce_factor
    else:
        fx = fy = reduce_factor

    if VIDEO_RESOLUTION != saliency_map.shape[:2]:
        saliency_map = cv2.resize(saliency_map, (VIDEO_RESOLUTION[1], VIDEO_RESOLUTION[0]))

    if len(saliency_map.shape) == 3:
        rect_shape = (int(saliency_map.shape[0]*fy), int(saliency_map.shape[1]*fx), saliency_map.shape[2])
    else:
        rect_shape = (int(saliency_map.shape[0]*fy), int(saliency_map.shape[1]*fx))

    optimal_bbox = find_max_sum_position(saliency_map, rect_shape)
    x0, y0 = (np.clip(optimal_bbox[1] - rect_shape[1] // 2, 0, np.inf),
              np.clip(optimal_bbox[0] - rect_shape[0] // 2, 0, np.inf))
    x1, y1 = (x0 + rect_shape[1], y0 + rect_shape[0])
    return (x0, y0, x1, y1)

def moving_average_interpolation(coords, image_shape, window_size=5):
    coords = np.array(coords)
    smoothed = np.zeros_like(coords)

    # interpolate center x and center y
    cx_interp = np.convolve(((coords[:, 0] + coords[:, 2]) / 2), np.ones(window_size)/window_size, mode='same')
    cy_interp = np.convolve(((coords[:, 1] + coords[:, 3]) / 2), np.ones(window_size)/window_size, mode='same')

    # calculate width and height of the boxes
    width = scipy.stats.mode(coords[:, 2] - coords[:, 0]).mode
    height = scipy.stats.mode(coords[:, 3] - coords[:, 1]).mode

    # translate the original coords to the new interpolated center positions
    smoothed[:, 0] = np.clip((cx_interp - width / 2), 0, np.inf).astype(int)  # x0
    smoothed[:, 1] = np.clip((cy_interp - height / 2), 0, np.inf).astype(int)  # y0

    # Ensure x1 and y1 are within bounds and adjust x0 and y0 if necessary
    smoothed[:, 2] = np.clip(smoothed[:, 0] + width, 0, image_shape[1]).astype(int)  # x1
    smoothed[:, 3] = np.clip(smoothed[:, 1] + height, 0, image_shape[0]).astype(int)  # y1

    # Adjust x0 and y0 to maintain the same width and height
    smoothed[:, 0] = np.clip(smoothed[:, 2] - width, 0, smoothed[:, 2]).astype(int)  # x0
    smoothed[:, 1] = np.clip(smoothed[:, 3] - height, 0, smoothed[:, 3]).astype(int)  # y0

    return smoothed.tolist()

def compute_scaling_factors(original_shape):

    h, w = original_shape
    r_w, r_h = REFRAME_ASPECT_RATIO
    target_ratio = r_w / r_h

    if (w / h) > target_ratio:
        # Image is wider than the target aspect ratio, limit height
        fy = 1.0
        fx = (h * target_ratio) / w 
    else:
        # Image is taller than the target aspect ratio, limit width
        fx = 1.0
        fy = (w / target_ratio) / h

    return fx, fy

def compute_iou(boxA, boxB):
    # intersection
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # intersection area
    interWidth = max(0, xB - xA)
    interHeight = max(0, yB - yA)
    interArea = interWidth * interHeight

    # rect areas
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    # iou
    iou = interArea / float(boxAArea + boxBArea - interArea)

    return iou

def eval(args):
    predicted_maps = sorted(os.listdir(args.maps_pred_dir), key=lambda n: int(n.split('.')[0]))
    gt_maps = sorted(os.listdir(args.maps_gt_dir), key=lambda n: int(n.split('.')[0]))
    assert len(predicted_maps) == len(gt_maps), "number of predicted maps and gt maps do not match"

    os.makedirs(args.save_path, exist_ok=True)

    i = 0
    for f_path, sal_path in tqdm(zip(gt_maps, predicted_maps), total=len(gt_maps)):
        i+=1
        assert f_path == sal_path, "predicted map and gt map file names do not match"
        f_path = os.path.join(args.maps_gt_dir, f_path)
        sal_path = os.path.join(args.maps_pred_dir, sal_path)

        croped_points_pred = get_crop_points(sal_path, args.reduce_factor, args.reframe)
        croped_points_gt = get_crop_points(f_path, args.reduce_factor, args.reframe)
        all_crops_gt.append(croped_points_gt)
        all_crops_pred.append(croped_points_pred)


    interpolated_gt = moving_average_interpolation(all_crops_gt, VIDEO_RESOLUTION, window_size=5)
    interpolated_pred = moving_average_interpolation(all_crops_pred, VIDEO_RESOLUTION, window_size=5)
    
    ious = []
    for idx, (gt_box, pred_box) in enumerate(zip(interpolated_gt, interpolated_pred)):
        iou = compute_iou(gt_box, pred_box)
        ious.append(iou)

    print(f'Mean IoU over the video: {np.mean(ious)}')


if __name__ == "__main__":

    parser = ArgumentParser(description="Evaluate cropping based on attention maps")
    parser.add_argument("--maps_gt_dir", type=str, default='/data/JBCS_paper/ds_method_1/val/0006/maps/', help="Path to ground truth attention maps directory (jpg)")
    parser.add_argument("--maps_pred_dir", type=str, default='/data/JBCS_paper/inferences/method_1/humanb_80/0006/', help="Path to predicted attention maps directory (jpg)")
    parser.add_argument("--save-path", type=str, default='results/crop', help="output folder")
    parser.add_argument("--reduce-factor", default=0.8, type=float)
    parser.add_argument("--reframe", action="store_true", default=False)
    args = parser.parse_args()

    eval(args)
    print('done')