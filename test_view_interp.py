from __future__ import print_function, division

import argparse
import logging
import time

import numpy as np
import cv2
import os
from pathlib import Path
from tqdm import tqdm
from lib.pointnet import Pose_PointNet
from lib.DGCNN import Pose_DGCNN as DGCNN
from lib.human_loader import StereoHumanDataset
from lib.network import RtStereoHumanModel, FeatureMLP
from lib.pose_model import Pose_model
from lib.pointTrans import Pose_PointTransformer
from lib.poseregression import PoseRegressionNetwork
from lib.pointTrans_tools import accuracy, get_keypoints_from_heatmaps, save_debug_images, generate_sa_simdr_2d_torch
from config.stereo_human_config import ConfigStereoHuman as config
from lib.utils import get_novel_calib
from lib.GaussianRender import pts2render
import open3d as o3d
from lib.pointTrans_tools import JOINT_PAIRS_MAP_ALL
import torch
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def get_skeleton_img(keypoints_pred):
    joint_pairs = list({k for k in JOINT_PAIRS_MAP_ALL.keys()})

    # Create Open3D point cloud objects
    pc1 = o3d.geometry.PointCloud()
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.5, origin=[-0.5, -0.5, -0.5])

    # Create an Open3D LineSet object for the skeleton

    # Convert points to Open3D format
    pc1.points = o3d.utility.Vector3dVector(keypoints_pred)
    sk1 = o3d.geometry.LineSet()
    sk1.points = pc1.points
    sk1.lines = o3d.utility.Vector2iVector(joint_pairs)

    # Set the colors of the point clouds
    pc1.paint_uniform_color([1, 0, 0])  # Red color for the first point cloud
    # Define a 90 degree rotation around the y-axis
    rotation_matrix = o3d.geometry.get_rotation_matrix_from_xyz((0, np.pi / 2, 0))

    # Apply the rotation to the point clouds and skeletons
    pc1.rotate(rotation_matrix, center=(0, 0, 0))
    sk1.rotate(rotation_matrix, center=(0, 0, 0))
    coordinate_frame.rotate(rotation_matrix, center=(0, 0, 0))
    # Create a visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=512, height=512)

    # Add the point clouds and the coordinate frame to the visualizer
    vis.add_geometry(sk1)
    vis.add_geometry(pc1)
    vis.add_geometry(coordinate_frame)

    # Render the point clouds
    vis.poll_events()
    vis.update_renderer()

    # Capture the screen image as a float buffer
    image = vis.capture_screen_float_buffer(do_render=True)
    vis.destroy_window()

    # Convert the float buffer to a numpy array
    img_array = np.asarray(image)
    img_array = (img_array * 255).astype(np.uint8)

    return img_array


class StereoHumanRender:
    def __init__(self, cfg_file, phase):
        self.cfg = cfg_file
        self.bs = self.cfg.batch_size
        self.joint_type = self.cfg.pose_point.joint_type
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RtStereoHumanModel(self.cfg, with_gs_render=True)
        self.feature_mlp = FeatureMLP()
        # self.pose_point = Pose_PointTransformer(cfg.pose_point)
        # self.pose_point = Pose_PointNet(cfg.pose_point)
        # self.pose_point = DGCNN(cfg.pose_point)
        self.pose_point = Pose_model(cfg.pose_point)
        # self.pose_point = PoseRegressionNetwork(num_keypoints=19)
        self.dataset = StereoHumanDataset(self.cfg.dataset, phase=phase)

        self.model.to(self.device)
        self.feature_mlp.to(self.device)
        self.pose_point.to(self.device)

        if self.cfg.restore_ckpt:
            self.load_ckpt(self.cfg.restore_ckpt)
        self.model.eval()
        self.feature_mlp.eval()
        self.pose_point.eval()

    def infer_static(self, view_select, novel_view_nums):
        total_samples = len(os.listdir(os.path.join(self.cfg.dataset.test_data_root, 'img')))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Video codec
        # Initialize the video writer for each input image
        video_filename = self.cfg.test_out_path + '/pose_model_video.mp4'
        feature_filename = self.cfg.test_out_path + '/pose_model_feature.mp4'
        skeleton_path = self.cfg.test_out_path + '/pose_model_skeleton.mp4'
        video_writer = cv2.VideoWriter(video_filename, fourcc, 5.0,(512, 512))  # Adjust frame rate and frame size
        feature_writer = cv2.VideoWriter(feature_filename, fourcc, 5.0,(512, 512))  # Adjust frame rate and frame size
        skeleton_writer = cv2.VideoWriter(skeleton_path, fourcc, 5.0,(512, 512))  # Adjust frame rate and frame size
        total_time = 0
        pose_time = []
        mlp_time = []
        gps_time = []
        raster_time = []
        for idx in tqdm(range(total_samples)):
            item = self.dataset.get_test_item(idx, source_id=view_select)
            data = self.fetch_data(item)
            for i in range(novel_view_nums):
                ratio_tmp = (i+0.5)*(1/novel_view_nums)
                data_i = get_novel_calib(data, self.cfg.dataset, ratio=ratio_tmp, intr_key='intr_ori', extr_key='extr_ori')
                start_time = time.time()
                with torch.no_grad():
                    s1= time.time()
                    data_i, _, _ = self.model(data_i, is_train=False)
                    e1 = time.time()
                    s2 = time.time()
                    data_i, point_xyz = pts2render(data_i, bg_color=self.cfg.dataset.bg_color)
                    e2 = time.time()
                    if self.joint_type == '2D':
                        pred_x, pred_y = self.pose_point(point_xyz)
                        gt_keypoints_2d = data_i['novel_view']['keypoint_2d']
                    else:
                        s3 = time.time()
                        pred_3d_keypoints = self.pose_point(point_xyz)
                        e3 = time.time()

                    render_novel = data_i['novel_view']['img_pred']
                    bs, C, H, W = render_novel.shape
                    novel_rgb = render_novel[:, :3, :, :]
                    s4 = time.time()
                    predicted = self.feature_mlp(render_novel[:, 3:, :, :].permute(0, 2, 3, 1).view(bs, -1, C-3))
                    e4 = time.time()
                    predicted = predicted.view(bs, H, W, 3).permute(0, 3, 1, 2)
                    novel_feature = predicted

                end_time = time.time()  # End time
                total_time += end_time - start_time
                gps_time.append(e1-s1)
                mlp_time.append(e4-s4)
                pose_time.append(e3-s3)
                raster_time.append(e2-s2)
                predicted = torch.cat((novel_rgb, novel_feature), dim=1)

                render_novel = self.tensor2np(predicted)
                skeleton_pred = get_skeleton_img(pred_3d_keypoints[0].cpu().numpy())

                video_writer.write(render_novel[:, :, 3:])  # Write frame to video
                feature_writer.write(render_novel[:, :, :3])
                skeleton_writer.write(skeleton_pred)

        video_writer.release()
        feature_writer.release()
        skeleton_writer.release()
        avg_time_per_frame = total_time / (total_samples*novel_view_nums)
        fps = 1.0 / avg_time_per_frame if avg_time_per_frame > 0 else 0
        print(f"Average FPS: {fps}")
        print(f"Average GPS time: {np.mean(gps_time)}")
        print(f"Average MLP time: {np.mean(mlp_time)}")
        print(f"Average Pose time: {np.mean(pose_time)}")
        print(f"Average Raster time: {np.mean(raster_time)}")

    def tensor2np(self, img_tensor):
        img_np = img_tensor.permute(0, 2, 3, 1)[0].detach().cpu().numpy()
        img_np = img_np * 255
        img_np = img_np[:, :, ::-1].astype(np.uint8)
        return img_np

    def fetch_data(self, data):
        for view in ['lmain', 'rmain']:
            for item in data[view].keys():
                data[view][item] = data[view][item].cuda().unsqueeze(0)
        return data

    def load_ckpt(self, load_path):
        assert os.path.exists(load_path)
        logging.info(f"Loading checkpoint from {load_path} ...")
        ckpt = torch.load(load_path, map_location='cuda')
        self.model.load_state_dict(ckpt['network'], strict=True)
        self.feature_mlp.load_state_dict(ckpt['feature_mlp'], strict=True)
        self.pose_point.load_state_dict(ckpt['pose_point'], strict=True)
        logging.info(f"Parameter loading done")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s')
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_data_root', type=str, required=True)
    parser.add_argument('--ckpt_path', type=str, required=True)
    parser.add_argument('--novel_view_nums', type=int, default=5)
    arg = parser.parse_args()

    cfg = config()
    cfg_for_train = os.path.join('./config', 'stage2.yaml')
    cfg.load(cfg_for_train)
    cfg = cfg.get_cfg()

    cfg.defrost()
    cfg.batch_size = 1
    cfg.dataset.test_data_root = arg.test_data_root
    cfg.dataset.use_processed_data = False
    cfg.restore_ckpt = arg.ckpt_path
    cfg.test_out_path = './interp_out'
    Path(cfg.test_out_path).mkdir(exist_ok=True, parents=True)
    cfg.freeze()

    render = StereoHumanRender(cfg, phase='test')
    render.infer_static(view_select=[0, 1], novel_view_nums=arg.novel_view_nums)
