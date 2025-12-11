from __future__ import print_function, division

import logging

import numpy as np
import cv2
import os
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

from lib.human_loader import StereoHumanDataset
from lib.network import RtStereoHumanModel, FeatureMLP
from config.stereo_human_config import ConfigStereoHuman as config
from lib.train_recoder import Logger, file_backup
from lib.GaussianRender import pts2render
from lib.loss import l1_loss, ssim, psnr
from lib.loss import KLDiscretLoss, MPJPE
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from lib.pointTrans import Pose_PointTransformer
from lib.pointTrans_tools import accuracy, get_keypoints_from_heatmaps, save_debug_images, generate_sa_simdr_2d_torch, save_3d_keypoints
import warnings
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError
from lib.pointnet import Pose_PointNet
from lib.DGCNN import Pose_DGCNN as DGCNN
from lib.pose_model import Pose_model
from lib.poseregression import PoseRegressionNetwork
from lib.pointnet_og import PointNet
warnings.filterwarnings("ignore", category=UserWarning)


class Trainer:
    def __init__(self, cfg_file):
        self.cfg = cfg_file
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RtStereoHumanModel(self.cfg, with_gs_render=True)
        self.feature_mlp = FeatureMLP()
        self.joint_type = self.cfg.pose_point.joint_type
        if cfg.pose_point.network == 'PointTrans':
            self.pose_point = Pose_PointTransformer(cfg.pose_point)
            print("Using Pose_PointTransformer")
        elif cfg.pose_point.network == 'PointNet':
            self.pose_point = Pose_PointNet(cfg.pose_point)
            print("Using PointNet")
        elif cfg.pose_point.network == 'PointNet_og':
            self.pose_point = PointNet(cfg.pose_point)
            print("Using PointNet_og")
        elif cfg.pose_point.network == 'pose_model':
            self.pose_point = Pose_model(cfg.pose_point)
            print("Using Pose_model")
        elif cfg.pose_point.network == 'DGCNN':
            self.pose_point = DGCNN(cfg.pose_point)
            print("Using DGCNN")
        else:
            self.pose_point = PoseRegressionNetwork(num_keypoints=19)
            print("Using PoseRegressionNetwork")
        self.criterion = KLDiscretLoss()
        self.train_set = StereoHumanDataset(self.cfg.dataset, phase='train')
        self.train_loader = DataLoader(self.train_set, batch_size=self.cfg.batch_size, shuffle=True,
                                       num_workers=self.cfg.batch_size*2, pin_memory=True)
        self.train_iterator = iter(self.train_loader)
        self.val_set = StereoHumanDataset(self.cfg.dataset, phase='val')
        self.val_loader = DataLoader(self.val_set, batch_size=2, shuffle=False, num_workers=4, pin_memory=True)
        self.len_val = int(len(self.val_loader) / self.val_set.val_boost)  # real length of val set
        self.val_iterator = iter(self.val_loader)
        # self.optimizer = optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.wdecay, eps=1e-8)
        self.optimizer = optim.AdamW(list(self.model.parameters()) + list(self.feature_mlp.parameters()) + list(self.pose_point.parameters()), lr=self.cfg.lr, weight_decay=self.cfg.wdecay, eps=1e-8)
        self.scheduler = optim.lr_scheduler.OneCycleLR(self.optimizer, self.cfg.lr, self.cfg.num_steps + 100,
                                                       pct_start=0.01, cycle_momentum=False, anneal_strategy='linear')

        self.logger = Logger(self.scheduler, cfg.record)
        self.total_steps = 0

        self.model.to(self.device)
        self.feature_mlp.to(self.device)
        self.pose_point.to(self.device)
        if self.cfg.restore_ckpt:
            self.load_ckpt(self.cfg.restore_ckpt)
        elif self.cfg.stage1_ckpt:
            logging.info(f"Using checkpoint from stage1")
            self.load_ckpt(self.cfg.stage1_ckpt, load_optimizer=False, strict=False, stage='stage1')
        self.model.train()
        self.model.raft_stereo.freeze_bn()
        self.scaler = GradScaler(enabled=self.cfg.raft.mixed_precision)
        self.feature_mlp.train()
        self.pose_point.train()
        self.ssim_loss = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.L1_loss = MeanAbsoluteError().to(self.device)
        self.L2_loss = MeanSquaredError().to(self.device)
        self.psnr = PeakSignalNoiseRatio().to(self.device)
        self.mpjpe = MPJPE().to(self.device)


    def train(self):
        for _ in tqdm(range(self.total_steps, self.cfg.num_steps)):
            self.optimizer.zero_grad()
            data = self.fetch_data(phase='train')

            #  Raft Stereo + GS Regresser
            data, flow_loss, metrics = self.model(data, is_train=True)
            #  Gaussian Render
            data, point_xyz = pts2render(data, bg_color=self.cfg.dataset.bg_color, num_points=self.cfg.pose_point.num_points)

            if self.joint_type == '2D':
                pred_x, pred_y = self.pose_point(point_xyz)
                gt_keypoints_2d = data['novel_view']['keypoints_2d'].cuda()  # [bs, 19, 2]
            else:
                pred_3d_keypoints = self.pose_point(point_xyz)
                gt_keypoints_3d = data['novel_view']['keypoints_3d'].cuda()  # [bs, 19, 3]

            render_novel = data['novel_view']['img_pred']
            gt_novel = data['novel_view']['img'].cuda()
            gt_feat_novel = data['novel_view']['feature'].cuda()


            bs, C, H, W = render_novel.shape
            novel_rgb = render_novel[:, :3, :, :]
            predicted = self.feature_mlp(render_novel[:, 3:, :, :].permute(0, 2, 3, 1).view(bs, -1, C-3))
            predicted = predicted.view(bs, H, W, 3).permute(0, 3, 1, 2)
            # novel_rgb = predicted[:, :3, :, :]
            novel_feature = predicted[:, :, :, :]

            if self.joint_type == '2D':
                gt_keypoints_2d_batch = generate_sa_simdr_2d_torch(gt_keypoints_2d, sigma=8, sx=512, sy=512, num_joints=19)
                joint_loss = self.criterion(pred_x, pred_y, gt_keypoints_2d_batch[:, 0], gt_keypoints_2d_batch[:, 1])
            else:
                # joint_loss = l1_loss(pred_3d_keypoints, gt_keypoints_3d)
                joint_loss = self.L2_loss(pred_3d_keypoints, gt_keypoints_3d)

            # Ll1 = l1_loss(novel_rgb, gt_novel)
            Ll1 = self.L1_loss(novel_rgb, gt_novel)
            # Ll1_feat = l1_loss(novel_feature, gt_feat_novel)
            Ll1_feat = self.L1_loss(novel_feature, gt_feat_novel)
            # Lssim = 1.0 - ssim(novel_rgb, gt_novel)
            Lssim = 1.0 - self.ssim_loss(novel_rgb, gt_novel) # bs, 3, H, W
            loss = 1.0 * flow_loss + 1.6 * Ll1 + 0.4 * Lssim + 1.0 * Ll1_feat + 1.0 * joint_loss
            if self.total_steps and self.total_steps % self.cfg.record.loss_freq == 0:
                self.logger.writer.add_scalar(f'lr', self.optimizer.param_groups[0]['lr'], self.total_steps)
                self.save_ckpt(save_path=Path('%s/%s_latest.pth' % (cfg.record.ckpt_path, cfg.name)), show_log=False)
            metrics.update({
                'l1': Ll1.item(),
                'l1_feat': Ll1_feat.item(),
                'ssim': Lssim.item(),
                'joint_loss': joint_loss.item(),
            })
            self.logger.push(metrics)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(list(self.model.parameters()) + list(self.feature_mlp.parameters()) + list(self.pose_point.parameters()), 1.0)

            self.scaler.step(self.optimizer)
            self.scheduler.step()
            self.scaler.update()

            if self.total_steps and self.total_steps % self.cfg.record.eval_freq == 0:
                self.model.eval()
                self.pose_point.eval()
                self.feature_mlp.eval()
                self.run_eval()
                self.model.train()
                self.pose_point.train()
                self.feature_mlp.train()
                self.model.raft_stereo.freeze_bn()

            self.total_steps += 1

        print("FINISHED TRAINING")
        self.logger.close()
        self.save_ckpt(save_path=Path('%s/%s_final.pth' % (cfg.record.ckpt_path, cfg.name)))

    def run_eval(self):
        logging.info(f"Doing validation ...")
        torch.cuda.empty_cache()
        epe_list, one_pix_list, psnr_list, mpjpe_list = [], [], [], []
        show_idx = np.random.choice(list(range(self.len_val)), 1)
        for idx in range(self.len_val):
            data = self.fetch_data(phase='val')
            with torch.no_grad():
                data, _, _ = self.model(data, is_train=False)
                data, point_xyz = pts2render(data, bg_color=self.cfg.dataset.bg_color, num_points=self.cfg.pose_point.num_points)

                if self.joint_type == '2D':
                    pred_x, pred_y = self.pose_point(point_xyz)
                    gt_keypoints_2d = data['novel_view']['keypoints_2d'].cuda()
                    gt_keypoints_2d_batch = generate_sa_simdr_2d_torch(gt_keypoints_2d, sigma=8, sx=512, sy=512,
                                                                       num_joints=19)
                else:
                    pred_3d_keypoints = self.pose_point(point_xyz)
                    gt_keypoints_3d = data['novel_view']['keypoints_3d'].cuda()

                render_novel = data['novel_view']['img_pred']
                gt_novel = data['novel_view']['img'].cuda()
                gt_feat_novel = data['novel_view']['feature'].cuda()


                bs, C, H, W = render_novel.shape
                novel_rgb = render_novel[:, :3, :, :]
                predicted = self.feature_mlp(render_novel[:, 3:, :, :].permute(0, 2, 3, 1).view(bs, -1, C-3))
                predicted = predicted.view(bs, H, W, 3).permute(0, 3, 1, 2)
                # novel_rgb = predicted[:, :3, :, :]
                novel_feature = predicted[:, :, :, :]

                if self.joint_type == '2D':
                    pred_batch = torch.cat((pred_x.unsqueeze(1), pred_y.unsqueeze(1)), dim=1)
                    decode_batch_pred = get_keypoints_from_heatmaps(pred_batch).cpu().numpy()
                    decode_batch_label = get_keypoints_from_heatmaps(gt_keypoints_2d_batch).cpu().numpy()
                    acc, avg_acc, cnt, pred = accuracy(decode_batch_pred, decode_batch_label, hm_type='sa-simdr', thr=0.5)

                if idx == show_idx:
                    if self.joint_type == '2D':
                        print(f'acc: {acc}, avg_acc: {avg_acc}, cnt: {cnt}')
                        save_dir = '%s/%s_' % (cfg.record.show_path, self.total_steps)
                        save_debug_images(render_novel[:, :3, :, :], decode_batch_pred, save_dir+'_pred')
                        save_debug_images(render_novel[:, :3, :, :], decode_batch_label, save_dir+'_gt')
                    else:
                        mpjpe_loss = self.mpjpe(pred_3d_keypoints, gt_keypoints_3d)
                        mpjpe_list.append(mpjpe_loss.item())
                        print(f'joint_loss: {self.L2_loss(pred_3d_keypoints, gt_keypoints_3d)}')
                        print(f'mpjpe_loss: {mpjpe_loss}')
                        save_3d_keypoints(pred_3d_keypoints, gt_keypoints_3d, '%s/%s_3d_keypoints' % (cfg.record.show_path, self.total_steps))
                    #


                # psnr_value = psnr(novel_rgb, gt_novel).mean().double() # TODO: only for rgb channels
                psnr_value = self.psnr(novel_rgb, gt_novel)
                psnr_list.append(psnr_value.item())

                predicted = torch.cat((novel_rgb, novel_feature), dim=1)
                if idx == show_idx:
                    tmp_novel = predicted[0].detach()
                    tmp_novel *= 255
                    tmp_novel = tmp_novel.permute(1, 2, 0).cpu().numpy()
                    tmp_img_name = '%s/%s.jpg' % (cfg.record.show_path, self.total_steps)
                    tmp_rgb = tmp_novel[:, :, :3][:, :, ::-1].astype(np.uint8)
                    tmp_feature = tmp_novel[:, :, 3:][:, :, ::-1].astype(np.uint8)
                    cv2.imwrite(tmp_img_name, tmp_rgb)
                    cv2.imwrite(tmp_img_name.replace('.jpg', '_feature.jpg'), tmp_feature)

                for view in ['lmain', 'rmain']:
                    valid = (data[view]['valid'] >= 0.5)
                    epe = torch.sum((data[view]['flow'] - data[view]['flow_pred']) ** 2, dim=1).sqrt()
                    epe = epe.view(-1)[valid.view(-1)]
                    one_pix = (epe < 1)
                    epe_list.append(epe.mean().item())
                    one_pix_list.append(one_pix.float().mean().item())

        val_epe = np.round(np.mean(np.array(epe_list)), 4)
        val_one_pix = np.round(np.mean(np.array(one_pix_list)), 4)
        val_psnr = np.round(np.mean(np.array(psnr_list)), 4)
        val_mpjpe = np.round(np.mean(np.array(mpjpe_list)), 4)
        logging.info(f"Validation Metrics ({self.total_steps}): epe {val_epe}, 1pix {val_one_pix}, psnr {val_psnr}, mpjpe {val_mpjpe}")
        self.logger.write_dict({'val_epe': val_epe, 'val_1pix': val_one_pix, 'val_psnr': val_psnr, 'val_mpjpe': val_mpjpe}, write_step=self.total_steps)
        torch.cuda.empty_cache()

    def fetch_data(self, phase):
        if phase == 'train':
            try:
                data = next(self.train_iterator)
            except:
                self.train_iterator = iter(self.train_loader)
                data = next(self.train_iterator)
        elif phase == 'val':
            try:
                data = next(self.val_iterator)
            except:
                self.val_iterator = iter(self.val_loader)
                data = next(self.val_iterator)

        for view in ['lmain', 'rmain']:
            for item in data[view].keys():
                data[view][item] = data[view][item].cuda()
        return data

    def load_ckpt(self, load_path, load_optimizer=True, strict=True, stage='stage2'):
        assert os.path.exists(load_path)
        logging.info(f"Loading checkpoint from {load_path} ...")
        ckpt = torch.load(load_path, map_location='cuda')
        self.model.load_state_dict(ckpt['network'], strict=strict)
        if stage == 'stage2':
            self.feature_mlp.load_state_dict(ckpt['feature_mlp'], strict=strict)
            self.pose_point.load_state_dict(ckpt['pose_point'], strict=strict)
        logging.info(f"Parameter loading done")
        if load_optimizer:
            self.total_steps = ckpt['total_steps'] + 1
            self.logger.total_steps = self.total_steps
            self.optimizer.load_state_dict(ckpt['optimizer'])
            self.scheduler.load_state_dict(ckpt['scheduler'])
            logging.info(f"Optimizer loading done")

    def save_ckpt(self, save_path, show_log=True):
        if show_log:
            logging.info(f"Save checkpoint to {save_path} ...")
        torch.save({
            'total_steps': self.total_steps,
            'network': self.model.state_dict(),
            'feature_mlp': self.feature_mlp.state_dict(),
            'pose_point': self.pose_point.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict()
        }, save_path)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s')

    cfg = config()
    cfg.load("config/stage2.yaml")
    cfg = cfg.get_cfg()

    cfg.defrost()
    dt = datetime.today()
    cfg.exp_name = '%s_%s%s' % (cfg.name, str(dt.month).zfill(2), str(dt.day).zfill(2))
    cfg.record.ckpt_path = "experiments/%s/ckpt" % cfg.exp_name
    cfg.record.show_path = "experiments/%s/show" % cfg.exp_name
    cfg.record.logs_path = "experiments/%s/logs" % cfg.exp_name
    cfg.record.file_path = "experiments/%s/file" % cfg.exp_name
    cfg.freeze()

    for path in [cfg.record.ckpt_path, cfg.record.show_path, cfg.record.logs_path, cfg.record.file_path]:
        Path(path).mkdir(exist_ok=True, parents=True)

    file_backup(cfg.record.file_path, cfg, train_script=os.path.basename(__file__))

    torch.manual_seed(1314)
    np.random.seed(1314)

    trainer = Trainer(cfg)
    trainer.train()
