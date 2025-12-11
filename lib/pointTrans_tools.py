
# Modified from "https://github.com/qq456cvb/Point-Transformers/tree/master/models/Hengshuang"
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from time import time
import numpy as np
import torchvision
import cv2
import math
import open3d as o3d

from matplotlib import pyplot as plt



JOINT_PAIRS_MAP_ALL = {(0, 15): {'joint_names': ('Nose', 'REye')},
                           (0, 16): {'joint_names': ('Nose', 'LEye')},
                           (1, 0): {'joint_names': ('Neck', 'Nose')},
                           (1, 2): {'joint_names': ('Neck', 'RShoulder')},
                           (1, 5): {'joint_names': ('Neck', 'LShoulder')},
                           (1, 8): {'joint_names': ('Neck', 'MidHip')},
                           (2, 3): {'joint_names': ('RShoulder', 'RElbow')},
                           (3, 4): {'joint_names': ('RElbow', 'RWrist')},
                           (5, 6): {'joint_names': ('LShoulder', 'LElbow')},
                           (6, 7): {'joint_names': ('LElbow', 'LWrist')},
                           (8, 9): {'joint_names': ('MidHip', 'RHip')},
                           (8, 12): {'joint_names': ('MidHip', 'LHip')},
                           (9, 10): {'joint_names': ('RHip', 'RKnee')},
                           (10, 11): {'joint_names': ('RKnee', 'RAnkle')},
                           (12, 13): {'joint_names': ('LHip', 'LKnee')},
                           (13, 14): {'joint_names': ('LKnee', 'LAnkle')},
                           (15, 17): {'joint_names': ('REye', 'REar')},
                           (16, 18): {'joint_names': ('LEye', 'LEar')}}


# reference https://github.com/yanx27/Pointnet_Pointnet2_pytorch, modified by Yang You

def generate_sa_simdr_2d(joints, sigma=8, sx=512, sy=512, num_joints=19):
    """
    joints:  [num_joints, 2]  # [x, y] coordinates

    return => target_x, target_y
    """

    # Initialize target heatmaps
    target_x = np.zeros((num_joints, int(sx)), dtype=np.float32)
    target_y = np.zeros((num_joints, int(sy)), dtype=np.float32)

    tmp_size = sigma * 3

    # Define frame size and feature stride
    frame_size = np.array([sx, sy])
    frame_resize = np.array([sx, sy])
    feat_stride = frame_size / frame_resize

    for joint_id in range(num_joints):
        # Calculate mean positions for the Gaussian
        mu_x = int(joints[joint_id][0] / feat_stride[0] + 0.5)
        mu_y = int(joints[joint_id][1] / feat_stride[1] + 0.5)

        x = np.arange(0, int(sx), 1, np.float32)
        y = np.arange(0, int(sy), 1, np.float32)

        # Generate Gaussian heatmap for x and y coordinates
        target_x[joint_id] = (np.exp(- ((x - mu_x) ** 2) / (2 * sigma ** 2))) / (sigma * np.sqrt(np.pi * 2))
        target_y[joint_id] = (np.exp(- ((y - mu_y) ** 2) / (2 * sigma ** 2))) / (sigma * np.sqrt(np.pi * 2))

        # Normalize to [0,1]
        target_x[joint_id] = (target_x[joint_id] - target_x[joint_id].min()) / (
                target_x[joint_id].max() - target_x[joint_id].min())
        target_y[joint_id] = (target_y[joint_id] - target_y[joint_id].min()) / (
                target_y[joint_id].max() - target_y[joint_id].min())


    combined_target = np.zeros((2, num_joints, sx), dtype=np.float32)
    combined_target[0, :, :] = target_x
    combined_target[1, :, :] = target_y

    return combined_target

def save_batch_image_with_joints(batch_image, file_name, nrow=8, padding=2):
    grid = torchvision.utils.make_grid(batch_image, nrow, padding, True)

    ndarr = grid.mul(255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    ndarr = ndarr.copy()

    cv2.imwrite(file_name, ndarr)

colors = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], \
              [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], \
              [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85], [255, 0, 60], [255, 0, 120], [255, 0, 150]]

limbSeq_renderpeople = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], \
               [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], \
               [1, 16], [16, 18], [3, 17], [6, 18]]

limbSeq_zju = [[ 17, 18], [1,5], [1,2], [5,6], [6,7], [2,3], [3, 4], [5,12], [2,9], [8, 12], [8,9], [12,13], [13,14], [9,10], [10, 11], [19,21], [20,21], [14,21],[11,22],[22, 24],[22, 23]]


def plot_2D_keypoints(img, joints, w, h, background='black', dataset='renderpeople'):
    """
    Draws circles at keypoint locations on the image.

    Parameters:
    img (np.array): The input image on which to draw.
    joints (np.array): The keypoints to plot. Shape [num_joints, 2].
    w (int): The width of the canvas.
    h (int): The height of the canvas.
    background (str): The background color ('black' or other).
    dataset (str): The dataset type ('renderpeople' or 'zju').

    Returns:
    img_with_circles (np.array): The image with circles drawn at keypoints.
    """
    if background == 'black':
        canvas1 = np.zeros((w, h, 3), dtype=np.uint8)
    else:
        canvas1 = np.ones((w, h, 3), dtype=np.uint8) * 255
    canvas = img.permute(1, 2, 0).cpu().numpy()*255.
    canvas = canvas[:, :, ::-1]
    canvas = np.ascontiguousarray(canvas).astype(np.uint8)
    # Draw circles at keypoint locations
    for i, (x, y) in enumerate(joints):
        if x > 0 and y > 0:  # Only draw if the keypoint is valid
            cv2.circle(canvas, (int(x), int(y)), radius=5, color=(0, 0, 255), thickness=-1)

    return canvas

def plot_2D_skeleton(img, joints, w, h, background='black', dataset='renderpeople'):
    if background == 'black':
        canvas = np.zeros((w, h, 3), dtype=np.uint8)
    else:
        canvas = np.ones((w, h, 3), dtype=np.uint8)*255
    if dataset == 'zju':
        limbSeq = limbSeq_zju
        num_limbs = 21
    else:
        limbSeq = limbSeq_renderpeople
        num_limbs = 17
    for i in range(num_limbs):
        idx = limbSeq[i]
        if dataset == 'zju':
            X = [joints[idx[0]][1], joints[idx[1]][1]]
            Y = [joints[idx[0]][0], joints[idx[1]][0]]
        else:
            X = [joints[idx[0]-1][1], joints[idx[1]-1][1]]
            Y = [joints[idx[0]-1][0], joints[idx[1]-1][0]]
        if (X[0]+Y[0] == 0) or (X[1]+Y[1] == 0):
            continue
        mX = np.mean(X)
        mY = np.mean(Y)
        length = ((X[0] - X[1]) ** 2 + (Y[0] - Y[1]) ** 2) ** 0.5
        angle = math.degrees(math.atan2(X[0] - X[1], Y[0] - Y[1]))
        polygon = cv2.ellipse2Poly((int(mY), int(mX)), (int(length / 2), 4), int(angle), 0, 360, 1)
        cv2.fillConvexPoly(canvas, polygon, colors[i])
    img_with_circles = canvas.copy()
    return img_with_circles



def project_3d_to_2d(points, focal_length=1.0, img_size=(512, 512)):
    """
    Projects 3D points to 2D plane.
    Args:
        points: A numpy array of shape (num_joints, 3)
        focal_length: The focal length for projection
        img_size: The size of the image for scaling the projected points
    Returns:
        A numpy array of shape (num_joints, 2) containing 2D projected points
    """
    num_joints = points.shape[0]
    points_2d = np.zeros((num_joints, 2))

    for i in range(num_joints):
        x, y, z = points[i]
        points_2d[i, 0] = (focal_length * x) / z + img_size[0] // 2
        points_2d[i, 1] = (focal_length * y) / z + img_size[1] // 2

    return points_2d

def save_3d_keypoints(keypoint_pred, keypoint_gt, save_dir, separate=False):
    """
    Saves an image of 3D projections for ground truth and predictions.
    Args:
        keypoint_pred: A torch tensor of shape (B, num_joints, 3)
        keypoint_gt: A torch tensor of shape (B, num_joints, 3)
        save_dir: The directory where the image will be saved
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    if not separate:
        keypoint_gt = keypoint_gt[0].cpu().numpy()
    keypoint_pred = keypoint_pred[0].cpu().numpy()


    np.save(os.path.join(save_dir, "keypoint_pred.npy"), keypoint_pred)
    if not separate:
        np.save(os.path.join(save_dir, 'keypoint_gt.npy'), keypoint_gt)
    save_path = os.path.join(save_dir, "3d_projections.png")

    joint_pairs = list({k for k in JOINT_PAIRS_MAP_ALL.keys()})
    # Create a 3D coordinate frame
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.5, origin=[-0.5, -0.5, -0.5])

    # Create Open3D point cloud objects
    if not separate:
        pc1 = o3d.geometry.PointCloud()
    pc2 = o3d.geometry.PointCloud()

    # Create an Open3D LineSet object for the skeleton

    # Convert points to Open3D format
    if not separate:
        pc1.points = o3d.utility.Vector3dVector(keypoint_gt)
    pc2.points = o3d.utility.Vector3dVector(keypoint_pred)
    if not separate:
        sk1 = o3d.geometry.LineSet()
        sk1.points = pc1.points
        sk1.lines = o3d.utility.Vector2iVector(joint_pairs)
    sk2 = o3d.geometry.LineSet()
    sk2.points = pc2.points
    sk2.lines = o3d.utility.Vector2iVector(joint_pairs)

    # Set the colors of the point clouds
    if not separate:
        pc1.paint_uniform_color([0, 0, 1])  # Red color for the first point cloud
    pc2.paint_uniform_color([0, 1, 0])  # Green color for the second point cloud
    # Define a 90 degree rotation around the y-axis
    rotation_matrix = o3d.geometry.get_rotation_matrix_from_xyz((0, -np.pi / 2, 0))

    # Apply the rotation to the point clouds and skeletons
    if not separate:
        pc1.rotate(rotation_matrix, center=(0, 0, 0))
        sk1.rotate(rotation_matrix, center=(0, 0, 0))
    pc2.rotate(rotation_matrix, center=(0, 0, 0))
    sk2.rotate(rotation_matrix, center=(0, 0, 0))
    coordinate_frame.rotate(rotation_matrix, center=(0, 0, 0))
    # Create a visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=512, height=512)

    # Add the point clouds and the coordinate frame to the visualizer
    if not separate:
        vis.add_geometry(sk1)
        vis.add_geometry(pc1)
    vis.add_geometry(sk2)
    vis.add_geometry(pc2)
    vis.add_geometry(coordinate_frame)

    # Render the point clouds
    vis.poll_events()
    vis.update_renderer()
    
    image = vis.capture_screen_float_buffer(do_render=True)
    vis.destroy_window()

    # Convert the float buffer to a numpy array
    img_array = np.asarray(image)
    img_array = (img_array * 255).astype(np.uint8)
    #save the image
    cv2.imwrite(save_path, img_array)
    print(f"Image saved to {save_path}")


def save_debug_images(data, joints_pred, save_dir, sx=512, sy=512):
    B = data.shape[0]
    batch_image = np.zeros([B, sy, sx, 3])

    for i in range(B):
        image_cam_accumulate = data[i]
        batch_image[i] = plot_2D_keypoints(image_cam_accumulate, joints_pred[i], sy, sx, background='black', dataset='renderpeople') #show_skeleton(image_cam_accumulate, joints_pred[i, :, 0], joints_pred[i, :, 1])

    batch_image = torch.from_numpy(batch_image).permute(0, 3, 1, 2)

    save_batch_image_with_joints(batch_image, save_dir + '.jpg')


def calc_dists(preds, target, normalize):
    preds = preds.astype(np.float32)
    target = target.astype(np.float32)
    dists = np.zeros((preds.shape[1], preds.shape[0]))
    for n in range(preds.shape[0]):
        for c in range(preds.shape[1]):
            if target[n, c, 0] > 1 and target[n, c, 1] > 1:
                normed_preds = preds[n, c, :] / normalize[n]
                normed_targets = target[n, c, :] / normalize[n]
                dists[c, n] = np.linalg.norm(normed_preds - normed_targets)
            else:
                dists[c, n] = -1
    return dists


def dist_acc(dists, thr=0.5):
    """ Return percentage below threshold while ignoring values with a -1 """
    # dist => [batch,]
    dist_cal = np.not_equal(dists, -1)
    num_dist_cal = dist_cal.sum()
    if num_dist_cal > 0:
        return np.less(dists[dist_cal], thr).sum() * 1.0 / num_dist_cal
    else:
        return -1
def accuracy(output, target, hm_type='sa-simdr', thr=0.5, sx=512, sy=512):
    """
    Calculate accuracy according to PCK,
    but uses ground truth heatmap rather than x,y locations
    First value to be returned is average accuracy across 'idxs',
    followed by individual accuracies
    "https://github.com/leeyegy/SimDR"
    """
    idx = list(range(output.shape[1]))
    norm = 1.0
    if hm_type == 'sa-simdr':
        pred = output
        target = target
        h = sy
        w = sx
        norm = np.ones((pred.shape[0], 2)) * np.array([h, w]) / 10
    # dists => [batch, 13]
    dists = calc_dists(pred, target, norm)

    acc = np.zeros((len(idx) + 1))
    avg_acc = 0
    cnt = 0

    for i in range(len(idx)):
        acc[i + 1] = dist_acc(dists[idx[i]], thr)
        if acc[i + 1] >= 0:
            avg_acc = avg_acc + acc[i + 1]
            cnt += 1

    avg_acc = avg_acc / cnt if cnt != 0 else 0
    if cnt != 0:
        acc[0] = avg_acc
    return acc, avg_acc, cnt, pred

def decode_batch_sa_simdr(output_x, output_y):

    max_val_x, preds_x = output_x.max(2, keepdim=True)
    max_val_y, preds_y = output_y.max(2, keepdim=True)

    output = torch.ones([output_x.size(0), preds_x.size(1), 2])
    output[:, :, 0] = torch.squeeze(preds_x)
    output[:, :, 1] = torch.squeeze(preds_y)

    output = output.cpu().numpy()
    preds = output.copy()

    return preds

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    return torch.sum((src[:, :, None] - dst[:, None]) ** 2, dim=-1)


def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S, [K]]
    Return:
        new_points:, indexed points data, [B, S, [K], C]
    """
    raw_size = idx.size()
    idx = idx.reshape(raw_size[0], -1)
    res = torch.gather(points, 1, idx[..., None].expand(-1, -1, points.size(-1)))
    return res.reshape(*raw_size, -1)


def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        distance = torch.min(distance, dist)
        farthest = torch.max(distance, -1)[1]
    return centroids


def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


def sample_and_group(npoint, radius, nsample, xyz, points, returnfps=False, knn=False):
    """
    Input:
        npoint:
        radius:
        nsample:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, npoint, nsample, 3]
        new_points: sampled points data, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = npoint

    fps_idx = farthest_point_sample(xyz, npoint)  # [B, npoint]
    torch.cuda.empty_cache()
    new_xyz = index_points(xyz, fps_idx)
    torch.cuda.empty_cache()
    if knn:
        dists = square_distance(new_xyz, xyz)  # B x npoint x N
        idx = dists.argsort()[:, :, :nsample]  # B x npoint x K
    else:
        idx = query_ball_point(radius, nsample, xyz, new_xyz)
    torch.cuda.empty_cache()
    grouped_xyz = index_points(xyz, idx) # [B, npoint, nsample, C]
    torch.cuda.empty_cache()
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)
    torch.cuda.empty_cache()

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)  # [B, npoint, nsample, C+D]
    else:
        new_points = grouped_xyz_norm
    if returnfps:
        return new_xyz, new_points, grouped_xyz, fps_idx
    else:
        return new_xyz, new_points


def sample_and_group_all(xyz, points):
    """
    Input:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, 1, 3]
        new_points: sampled points data, [B, 1, N, 3+D]
    """
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)
    grouped_xyz = xyz.view(B, 1, N, C)
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points


class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all, knn=False):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.knn = knn
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, N, C]
            points: input points data, [B, N, C]
        Return:
            new_xyz: sampled points position data, [B, S, C]
            new_points_concat: sample points feature data, [B, S, D']
        """
        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points, knn=self.knn)
        # new_xyz: sampled points position data, [B, npoint, C]
        # new_points: sampled points data, [B, npoint, nsample, C+D]
        new_points = new_points.permute(0, 3, 2, 1) # [B, C+D, nsample,npoint]
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points =  F.relu(bn(conv(new_points)))

        new_points = torch.max(new_points, 2)[0].transpose(1, 2)
        return new_xyz, new_points


class TransformerBlock(nn.Module):
    def __init__(self, d_points, d_model, k) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_points, d_model)
        self.fc2 = nn.Linear(d_model, d_points)
        self.fc_delta = nn.Sequential(
            nn.Linear(3, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        self.fc_gamma = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        self.w_qs = nn.Linear(d_model, d_model, bias=False)
        self.w_ks = nn.Linear(d_model, d_model, bias=False)
        self.w_vs = nn.Linear(d_model, d_model, bias=False)
        self.k = k

    # xyz: b x n x 3, features: b x n x f
    def forward(self, xyz, features):
        dists = square_distance(xyz, xyz)
        knn_idx = dists.argsort()[:, :, :self.k]  # b x n x k
        knn_xyz = index_points(xyz, knn_idx)

        pre = features
        x = self.fc1(features)
        q, k, v = self.w_qs(x), index_points(self.w_ks(x), knn_idx), index_points(self.w_vs(x), knn_idx)

        pos_enc = self.fc_delta(xyz[:, :, None] - knn_xyz)  # b x n x k x f

        attn = self.fc_gamma(q[:, :, None] - k + pos_enc)
        attn = F.softmax(attn / np.sqrt(k.size(-1)), dim=-2)  # b x n x k x f

        res = torch.einsum('bmnf,bmnf->bmf', attn, v + pos_enc)
        res = self.fc2(res) + pre
        return res, attn


import torch
import torch.nn.functional as F

def generate_sa_simdr_2d_torch(joints_batch, sigma=8, sx=512, sy=512, num_joints=19):
    """
    joints_batch:  [batch_size, num_joints, 2]  # [x, y] coordinates for each joint in the batch

    return => combined_target_batch
    """

    batch_size = joints_batch.shape[0]

    # Initialize target heatmaps
    target_x = torch.zeros((batch_size, num_joints, int(sx)), dtype=torch.float32).to(joints_batch.device)
    target_y = torch.zeros((batch_size, num_joints, int(sy)), dtype=torch.float32).to(joints_batch.device)

    tmp_size = sigma * 3

    # Define frame size and feature stride
    frame_size = torch.tensor([sx, sy], dtype=torch.float32)
    frame_resize = torch.tensor([sx, sy], dtype=torch.float32)
    feat_stride = frame_size / frame_resize

    for b in range(batch_size):
        for joint_id in range(num_joints):
            # Calculate mean positions for the Gaussian
            mu_x = int(joints_batch[b, joint_id, 0] / feat_stride[0] + 0.5)
            mu_y = int(joints_batch[b, joint_id, 1] / feat_stride[1] + 0.5)

            x = torch.arange(0, int(sx), 1, dtype=torch.float32)
            y = torch.arange(0, int(sy), 1, dtype=torch.float32)

            # Generate Gaussian heatmap for x and y coordinates
            target_x[b, joint_id] = torch.exp(- ((x - mu_x) ** 2) / (2 * sigma ** 2)) / (sigma * torch.sqrt(torch.tensor(2 * torch.pi)))
            target_y[b, joint_id] = torch.exp(- ((y - mu_y) ** 2) / (2 * sigma ** 2)) / (sigma * torch.sqrt(torch.tensor(2 * torch.pi)))

            # Normalize to [0,1]
            target_x[b, joint_id] = (target_x[b, joint_id] - target_x[b, joint_id].min()) / (target_x[b, joint_id].max() - target_x[b, joint_id].min())
            target_y[b, joint_id] = (target_y[b, joint_id] - target_y[b, joint_id].min()) / (target_y[b, joint_id].max() - target_y[b, joint_id].min())

    combined_target_batch = torch.cat((target_x.unsqueeze(1), target_y.unsqueeze(1)), dim=1)

    return combined_target_batch


def get_keypoints_from_heatmaps(combined_target_batch):
    """
    combined_target_batch: [batch_size, 2, num_joints, sx]

    return => keypoints_batch: [batch_size, num_joints, 2]
    """
    batch_size, _, num_joints, sx = combined_target_batch.shape

    # Extract the x and y heatmaps
    target_x = combined_target_batch[:, 0, :, :]
    target_y = combined_target_batch[:, 1, :, :]

    # Initialize the keypoints tensor
    keypoints_batch = torch.zeros((batch_size, num_joints, 2), dtype=torch.float32)

    for b in range(batch_size):
        for joint_id in range(num_joints):
            # Find the index of the maximum value in the heatmaps
            max_x = torch.argmax(target_x[b, joint_id])
            max_y = torch.argmax(target_y[b, joint_id])

            keypoints_batch[b, joint_id, 0] = max_x
            keypoints_batch[b, joint_id, 1] = max_y

    return keypoints_batch


