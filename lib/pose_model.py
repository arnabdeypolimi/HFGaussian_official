# Modified from "https://github.com/WangYueFt/dgcnn"

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Variable

def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(x, k=20, idx=None, cudanum=0):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)
    if cudanum == 0:
        device = torch.device('cuda:0')
    elif cudanum == 1:
        device = torch.device('cuda:1')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    return feature


class STN3d(nn.Module):
    def __init__(self, channel):
        super(STN3d, self).__init__()
        self.conv1 = torch.nn.Conv1d(channel, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 9)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        iden = Variable(torch.from_numpy(np.array([1, 0, 0, 0, 1, 0, 0, 0, 1]).astype(np.float32))).view(1, 9).repeat(
            batchsize, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, 3, 3)
        return x



# EdgeConv Layer definition
class EdgeConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, k=20):
        super(EdgeConvLayer, self).__init__()
        self.k = k
        # self.conv = nn.Sequential(
        #     nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
        #     nn.BatchNorm2d(out_channels),
        #     nn.ReLU()
        # )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv = nn.Sequential(nn.Conv2d(in_channels*2, out_channels, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))

    def forward(self, x):

        x = get_graph_feature(x, k=self.k)
        x = self.conv(x)
        x = x.max(dim=-1, keepdim=False)[0]
        return x


class PointNet(nn.Module):
    def __init__(self):
        super(PointNet, self).__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.fc1 = nn.Linear(256, 512)
        self.fc2 = nn.Linear(512, 1024)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.max(x, 2)[0]  # Global max pooling
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# DGCNN feature extractor
class DGCNN(nn.Module):
    def __init__(self):
        super(DGCNN, self).__init__()
        self.edge_conv1 = EdgeConvLayer(3, 64)
        self.edge_conv2 = EdgeConvLayer(64, 128)
        self.edge_conv3 = EdgeConvLayer(128, 256)
        self.bn1 = nn.BatchNorm1d(1024)
        self.conv1 = nn.Sequential(nn.Conv1d(448, 1024, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))


    def forward(self, x):
        x = x.permute(0, 2, 1)
        x1 = self.edge_conv1(x)
        x2 = self.edge_conv2(x1)
        x3 = self.edge_conv3(x2)
        x4 = torch.cat((x1, x2, x3), dim=1)
        x4 = self.conv1(x4)
        return x4


# Combined model for 3D pose estimation
class Pose_model(nn.Module):
    def __init__(self, args):
        super(Pose_model, self).__init__()
        self.args = args
        self.k = 20     # Num of nearest neighbors to use
        self.cuda_num = 0
        self.sizeH = args.sensor_sizeH
        self.sizeW = args.sensor_sizeW
        self.num_joints = args.num_joints
        self.joint_type = args.joint_type
        self.pointnet = PointNet()
        self.dgcnn = DGCNN()
        self.fc1 = nn.Linear(2048, self.num_joints * 128)  # Adjust input size as needed
        self.bn7 = nn.BatchNorm1d(self.num_joints * 128)
        self.dp2 = nn.Dropout(p=0.1)
        # self.fc2 = nn.Linear(512, 256)
        # self.fc3 = nn.Linear(256, 57)  # 19 keypoints * 3 coordinates
        if self.joint_type == '2D':
            self.mlp_head_x = nn.Linear(128, self.sizeW)
            self.mlp_head_y = nn.Linear(128, self.sizeH)
        else:
            self.mlp_head_points = nn.Linear(128, 64)
            self.mlp_head_points2 = nn.Linear(64, 3)

    def forward(self, x):
        batch_size = x.size(0)
        global_features = self.pointnet(x)
        local_features = self.dgcnn(x)
        global_features = global_features.unsqueeze(2).repeat(1, 1, local_features.size(2))
        features = torch.cat([global_features, local_features], dim=1)
        x = torch.max(features, 2)[0]  # Global max pooling
        x = F.leaky_relu(self.bn7(self.fc1(x)), negative_slope=0.2)
        x = self.dp2(x)
        x = x.view(batch_size, self.num_joints, -1)
        assert x.is_contiguous()
        if self.joint_type == '2D':
            pred_x = self.mlp_head_x(x)
            pred_y = self.mlp_head_y(x)
            return pred_x, pred_y
        else:
            points_out = nn.functional.relu(self.mlp_head_points(x))
            points_out = self.mlp_head_points2(points_out)
            return points_out



if __name__ == '__main__':
    import argparse
    from torch.autograd import Variable
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.sensor_sizeH = 256
    args.sensor_sizeW = 256
    args.num_joints = 19
    args.joint_type = '3D'
    model = Pose_model(args)
    model = model.cuda()
    # print(model)

    input = torch.randn(4, 2048, 3).cuda()
    output = model(input)
    print(output.size())
    print(output)
