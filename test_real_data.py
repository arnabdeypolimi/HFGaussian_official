from __future__ import print_function, division

import argparse
import logging
import numpy as np
import cv2
import os
from pathlib import Path
from tqdm import tqdm
from lib.real_human_loader import StereoHumanDataset
from lib.network import RtStereoHumanModel
from config.stereo_human_config import ConfigStereoHuman as config
from lib.utils import get_novel_calib
from lib.GaussianRender import pts2render
import torch
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from lib.network import FeatureMLP
from lib.pose_model import Pose_model
from lib.pointTrans import Pose_PointTransformer
from lib.poseregression import PoseRegressionNetwork
from lib.pointTrans_tools import accuracy, get_keypoints_from_heatmaps, save_debug_images, generate_sa_simdr_2d_torch, save_3d_keypoints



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
        self.dataset = StereoHumanDataset(self.cfg.dataset, phase=phase)
        self.model.to(self.device)
        self.feature_mlp.to(self.device)
        self.pose_point.to(self.device)
        if self.cfg.restore_ckpt:
            self.load_ckpt(self.cfg.restore_ckpt)
        self.model.eval()
        self.feature_mlp.eval()
        self.pose_point.eval()

    def infer_seqence(self, view_select, ratio=0.5):
        total_frames = len(os.listdir(os.path.join(self.cfg.dataset.test_data_root, 'img')))
        for idx in tqdm(range(total_frames)):
            item = self.dataset.get_test_item(idx, source_id=view_select)
            data = self.fetch_data(item)
            data = get_novel_calib(data, self.cfg.dataset, ratio=ratio, intr_key='intr_ori', extr_key='extr_ori')
            with torch.no_grad():
                data, _, _ = self.model(data, is_train=False)
                data, point_xyz = pts2render(data, bg_color=self.cfg.dataset.bg_color)
                if self.joint_type == '2D':
                    pred_x, pred_y = self.pose_point(point_xyz)
                else:
                    pred_3d_keypoints = self.pose_point(point_xyz)

            render_novel = data['novel_view']['img_pred']
            bs, C, H, W = render_novel.shape
            novel_rgb = render_novel[:, :3, :, :]
            predicted = self.feature_mlp(render_novel[:, 3:, :, :].permute(0, 2, 3, 1).view(bs, -1, C - 3))
            predicted = predicted.view(bs, H, W, 3).permute(0, 3, 1, 2)
            novel_feature = predicted[:, :, :, :]
            if self.joint_type == '2D':
                pred_batch = torch.cat((pred_x.unsqueeze(1), pred_y.unsqueeze(1)), dim=1)
                decode_batch_pred = get_keypoints_from_heatmaps(pred_batch).cpu().numpy()

            if self.joint_type == '2D':
                save_dir = '%s/%s_' % (cfg.record.show_path, self.total_steps)
                save_debug_images(render_novel[:, :3, :, :], decode_batch_pred, save_dir + str(idx) + '_pred')
            else:
                gt_keypoints_3d = torch.zeros_like(pred_3d_keypoints)
                save_3d_keypoints(pred_3d_keypoints, gt_keypoints_3d,
                                  self.cfg.test_out_path + '/%s_3d_keypoints' % (data['name']), True)

            predicted = torch.cat((novel_rgb, novel_feature), dim=1)

            tmp_novel = predicted[0].detach()
            tmp_novel *= 255
            tmp_novel = tmp_novel.permute(1, 2, 0).cpu().numpy()
            tmp_img_name = self.cfg.test_out_path + '/%s_novel.jpg' % (data['name'])
            tmp_rgb = tmp_novel[:, :, :3][:, :, ::-1].astype(np.uint8)
            tmp_feature = tmp_novel[:, :, 3:][:, :, ::-1].astype(np.uint8)
            cv2.imwrite(tmp_img_name, tmp_rgb)
            cv2.imwrite(tmp_img_name.replace('.jpg', '_feature.jpg'), tmp_feature)

            # cv2.imwrite(self.cfg.test_out_path + '/%s_novel.jpg' % (data['name']), render_novel)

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
    parser.add_argument('--src_view', type=int, nargs='+', required=True)
    parser.add_argument('--ratio', type=float, default=0.5)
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
    cfg.test_out_path = './test_out'
    Path(cfg.test_out_path).mkdir(exist_ok=True, parents=True)
    cfg.freeze()

    render = StereoHumanRender(cfg, phase='test')
    render.infer_seqence(view_select=arg.src_view, ratio=arg.ratio)
