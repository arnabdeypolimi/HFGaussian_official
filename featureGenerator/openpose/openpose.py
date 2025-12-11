import cv2
import matplotlib.pyplot as plt
import copy
import numpy as np
import sys
import matplotlib.cm as cm
import torchvision.transforms
from scipy.ndimage.filters import gaussian_filter
import torch
import glob
import os

sys.path.append('featureGenerator/openpose/pytorch-openpose')
import math

from src import model
from src import util
from src.body import Body
from torchvision.transforms import GaussianBlur

colors = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], \
              [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], \
              [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]

import torch
import torch.nn.functional as F
from math import exp


def extract_keypoints_with_blur(heatmaps, kernel_size=5):
    """
    Apply Gaussian blur and extract keypoints from heatmaps.

    Args:
    - heatmaps (torch.Tensor): The heatmaps tensor of shape (height, width, num_keypoints).
    - sigma (float): The standard deviation for the Gaussian kernel.
    - window_size (int): The size of the window to consider for local maximum.

    Returns:
    - keypoints (torch.Tensor): The extracted keypoints of shape (num_keypoints, 2).
    """

    # Apply Gaussian blur to each heatmap
    gaussian_filter = GaussianBlur(kernel_size=11, sigma=2.0)
    blurred_heatmaps = gaussian_filter(heatmaps)
    padding = 20
    # Extract keypoints
    num_keypoints = heatmaps.size(2)
    keypoints = torch.zeros((num_keypoints, 2), dtype=torch.int32)

    for i in range(num_keypoints):
        heatmap = blurred_heatmaps[:, :, i]
        max_sum = 0
        max_point = (0, 0)

        for y in range(heatmap.size(0)):
            for x in range(heatmap.size(1)):
                window_sum = heatmap[max(0, y - padding):min(heatmap.size(0), y + padding + 1),
                             max(0, x - padding):min(heatmap.size(1), x + padding + 1)].sum()

                if window_sum > max_sum:
                    max_sum = window_sum
                    max_point = (x, y)

        keypoints[i] = torch.Tensor(max_point)

    return keypoints




def draw_bodypose(canvas, candidate, subset):
    stickwidth = 4
    # limbSeq = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], \
    #            [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], \
    #            [1, 16], [16, 18], [3, 17], [6, 18]]
    #
    keypoints = []
    for i in range(18):
        for n in range(len(subset)):
            index = int(subset[n][i])
            if index == -1:
                continue
            x, y = candidate[index][0:2]
            keypoints.append([x, y])
            cv2.circle(canvas, (int(x), int(y)), 5, colors[i], thickness=-1)
            blur_strength = (5, 5)  # The larger the numbers, the stronger the blur
            canvas = cv2.GaussianBlur(canvas, blur_strength, 0)
    return canvas, keypoints

body_estimation = Body('/home/dey/Desktop/brown/pytorch-openpose/model/body_pose_model.pth')

def generate_2d_joints(img):
     # B,G,R order
    device = img.device
    img = img.cpu().numpy()*255
    img = img.astype(np.uint8)
    candidate, subset, result_heatmaps = body_estimation(img, device)
    
    canvas = np.zeros((img.shape))
    canvas, key_points = draw_bodypose(canvas, candidate, subset)
    
    key_points = np.array(key_points)
    print(key_points.shape)
    return key_points, result_heatmaps #canvas[:, :, 1]

def generate_point_from_heatmap(heatmaps):
    all_peaks = []
    peak_counter = 0
    result_heat_map = []
    thre1 = 0.1
    thre2 = 0.05
    paf_avg = np.zeros((heatmaps.shape[0], heatmaps.shape[1], 38))
    for part in range(18):
        map_ori = heatmaps[:, :, part]
        one_heatmap = gaussian_filter(map_ori, sigma=3)
        result_heat_map += [one_heatmap]
        map_left = np.zeros(one_heatmap.shape)
        map_left[1:, :] = one_heatmap[:-1, :]
        map_right = np.zeros(one_heatmap.shape)
        map_right[:-1, :] = one_heatmap[1:, :]
        map_up = np.zeros(one_heatmap.shape)
        map_up[:, 1:] = one_heatmap[:, :-1]
        map_down = np.zeros(one_heatmap.shape)
        map_down[:, :-1] = one_heatmap[:, 1:]

        peaks_binary = np.logical_and.reduce(
            (one_heatmap >= map_left, one_heatmap >= map_right, one_heatmap >= map_up, one_heatmap >= map_down,
             one_heatmap > thre1))
        peaks = list(zip(np.nonzero(peaks_binary)[1], np.nonzero(peaks_binary)[0]))  # note reverse
        peaks_with_score = [x + (map_ori[x[1], x[0]],) for x in peaks]
        peak_id = range(peak_counter, peak_counter + len(peaks))
        peaks_with_score_and_id = [peaks_with_score[i] + (peak_id[i],) for i in range(len(peak_id))]

        all_peaks.append(peaks_with_score_and_id)
        peak_counter += len(peaks)

    # find connection in the specified sequence, center 29 is in the position 15
    limbSeq = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], \
               [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], \
               [1, 16], [16, 18], [3, 17], [6, 18]]
    # the middle joints heatmap correpondence
    mapIdx = [[31, 32], [39, 40], [33, 34], [35, 36], [41, 42], [43, 44], [19, 20], [21, 22], \
              [23, 24], [25, 26], [27, 28], [29, 30], [47, 48], [49, 50], [53, 54], [51, 52], \
              [55, 56], [37, 38], [45, 46]]

    connection_all = []
    special_k = []
    mid_num = 10

    for k in range(len(mapIdx)):
        score_mid = paf_avg[:, :, [x - 19 for x in mapIdx[k]]]
        candA = all_peaks[limbSeq[k][0] - 1]
        candB = all_peaks[limbSeq[k][1] - 1]
        nA = len(candA)
        nB = len(candB)
        indexA, indexB = limbSeq[k]
        if (nA != 0 and nB != 0):
            connection_candidate = []
            for i in range(nA):
                for j in range(nB):
                    vec = np.subtract(candB[j][:2], candA[i][:2])
                    norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1])
                    norm = max(0.001, norm)
                    vec = np.divide(vec, norm)

                    startend = list(zip(np.linspace(candA[i][0], candB[j][0], num=mid_num), \
                                        np.linspace(candA[i][1], candB[j][1], num=mid_num)))

                    vec_x = np.array([score_mid[int(round(startend[I][1])), int(round(startend[I][0])), 0] \
                                      for I in range(len(startend))])
                    vec_y = np.array([score_mid[int(round(startend[I][1])), int(round(startend[I][0])), 1] \
                                      for I in range(len(startend))])

                    score_midpts = np.multiply(vec_x, vec[0]) + np.multiply(vec_y, vec[1])
                    score_with_dist_prior = sum(score_midpts) / len(score_midpts) + min(
                        0.5 * heatmaps.shape[0] / norm - 1, 0)
                    criterion1 = len(np.nonzero(score_midpts > thre2)[0]) > 0.8 * len(score_midpts)
                    criterion2 = score_with_dist_prior > 0
                    if criterion1 and criterion2:
                        connection_candidate.append(
                            [i, j, score_with_dist_prior, score_with_dist_prior + candA[i][2] + candB[j][2]])

            connection_candidate = sorted(connection_candidate, key=lambda x: x[2], reverse=True)
            connection = np.zeros((0, 5))
            for c in range(len(connection_candidate)):
                i, j, s = connection_candidate[c][0:3]
                if (i not in connection[:, 3] and j not in connection[:, 4]):
                    connection = np.vstack([connection, [candA[i][3], candB[j][3], s, i, j]])
                    if (len(connection) >= min(nA, nB)):
                        break

            connection_all.append(connection)
        else:
            special_k.append(k)
            connection_all.append([])

    
    subset = -1 * np.ones((0, 20))
    candidate = np.array([item for sublist in all_peaks for item in sublist])

    for k in range(len(mapIdx)):
        if k not in special_k:
            partAs = connection_all[k][:, 0]
            partBs = connection_all[k][:, 1]
            indexA, indexB = np.array(limbSeq[k]) - 1

            for i in range(len(connection_all[k])):  # = 1:size(temp,1)
                found = 0
                subset_idx = [-1, -1]
                for j in range(len(subset)):  # 1:size(subset,1):
                    if subset[j][indexA] == partAs[i] or subset[j][indexB] == partBs[i]:
                        subset_idx[found] = j
                        found += 1

                if found == 1:
                    j = subset_idx[0]
                    if subset[j][indexB] != partBs[i]:
                        subset[j][indexB] = partBs[i]
                        subset[j][-1] += 1
                        subset[j][-2] += candidate[partBs[i].astype(int), 2] + connection_all[k][i][2]
                elif found == 2:  # if found 2 and disjoint, merge them
                    j1, j2 = subset_idx
                    membership = ((subset[j1] >= 0).astype(int) + (subset[j2] >= 0).astype(int))[:-2]
                    if len(np.nonzero(membership == 2)[0]) == 0:  # merge
                        subset[j1][:-2] += (subset[j2][:-2] + 1)
                        subset[j1][-2:] += subset[j2][-2:]
                        subset[j1][-2] += connection_all[k][i][2]
                        subset = np.delete(subset, j2, 0)
                    else:  # as like found == 1
                        subset[j1][indexB] = partBs[i]
                        subset[j1][-1] += 1
                        subset[j1][-2] += candidate[partBs[i].astype(int), 2] + connection_all[k][i][2]

                # if find no partA in the subset, create a new subset
                elif not found and k < 17:
                    row = -1 * np.ones(20)
                    row[indexA] = partAs[i]
                    row[indexB] = partBs[i]
                    row[-1] = 2
                    row[-2] = sum(candidate[connection_all[k][i, :2].astype(int), 2]) + connection_all[k][i][2]
                    subset = np.vstack([subset, row])
    # delete some rows of subset which has few parts occur
    deleteIdx = []
    for i in range(len(subset)):
        if subset[i][-1] < 4 or subset[i][-2] / subset[i][-1] < 0.4:
            deleteIdx.append(i)
    subset = np.delete(subset, deleteIdx, axis=0)

    return candidate, subset



def overlay_heatmap(image, heatmap, alpha=0.5):
    """
    Overlay a single heatmap channel on the image.
    """
    # Normalize the heatmap
    heatmap_normalized = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    heatmap_colored = cm.jet(heatmap_normalized.numpy())[:, :, :3]  # Use jet colormap; discard alpha channel
    overlay = (1 - alpha) * image + alpha * heatmap_colored
    return overlay

def concatenate_images(images, rows=6, cols=3):
    """
    Concatenate multiple tensor images into a grid, outputting a tensor.
    """

    
    while len(images) < rows * cols:
        images.append(torch.zeros_like(images[0]))

    # Split the list into sublists, each representing a row
    rows_of_images = [images[i * cols:(i + 1) * cols] for i in range(rows)]

    # Concatenate images in each row, then concatenate the rows
    concatenated_rows = [torch.cat((row_images[0], row_images[1], row_images[2]), dim=1) for row_images in rows_of_images]  # Horizontal concatenation
    result = torch.cat(concatenated_rows, dim=0)  # Vertical concatenation
    return result




def create_overlayed_concatenated_image(heatmaps, image):
    """
    Overlay heatmaps on the image and concatenate the results.
    """
    overlaid_images = []
    for i in range(heatmaps.shape[2]):
        heatmap_channel = heatmaps[:, :, i]
        overlaid_image = overlay_heatmap(image, heatmap_channel)
        overlaid_images.append(overlaid_image)

    # Convert list to tensor for easier handling
    overlaid_images_tensor = torch.stack(overlaid_images)
    # Concatenate images
    concatenated_image = concatenate_images(overlaid_images_tensor)

    return concatenated_image


if __name__ == "__main__":
    data_root = ''
    scene = 'female-3-casual'
    scene_infos = {}
    annots = {}
    # Camera (17)/CoreView_313_Camera_(17)_0329_2019-08-23_16-09-01.249.jpg'
    scene_info = {'ixts': [], 'exts': [], 'Ds': [], 'bbox': {}}
    scene_root = os.path.join(data_root, scene)
    annots = np.load(os.path.join(scene_root, 'annots.npy'), allow_pickle=True).item()

    scene_infos[scene] = scene_info
    annots[scene] = annots
    cam_len = annots['cams']['K'].__len__()

    for cam_id in range(cam_len):
        R = np.array(annots['cams']['R'][cam_id])
        T = np.array(annots['cams']['T'][cam_id]) / 1000.
        ext = np.concatenate((R, T), axis=1)
        bottom = np.zeros((1, 4))
        bottom[0, 3] = 1.
        ext = np.concatenate((ext, bottom))
        K = np.array(annots['cams']['K'][cam_id])
        D = np.array(annots['cams']['D'][cam_id])
        scene_info['exts'].append(ext.astype(np.float32))
        scene_info['ixts'].append(K.astype(np.float32))
        scene_info['Ds'].append(D.astype(np.float32))

    input_ratio =0.5
    for i in range(23):
        path = data_root + '/'+ scene + f'/Camera ({i+1})/*.jpg'
        ls = glob.glob(path)
        for l in ls:
            img = imageio.imread(l).astype(np.float32) / 255.

            ext, ixt, D = scene_info['exts'][i], scene_info['ixts'][i].copy(), scene_info['Ds'][i]
            img = cv2.undistort(img, ixt, D)

            if input_ratio != 1.:
                img = cv2.resize(img, None, fx=input_ratio, fy=input_ratio, interpolation=cv2.INTER_AREA)
                ixt[:2] *= input_ratio

            joints, heatmaps = generate_2d_joints(img)
            # heatmaps = torch.Tensor(np.array(heatmaps)).permute(1, 2, 0).view(-1, 18)
            heatmaps = np.transpose(heatmaps, (1, 2, 0))


