import glob
from openpose import generate_2d_joints
from PIL import Image
from torchvision import transforms as T
import numpy as np
import argparse
from tqdm import tqdm
import os
import natsort
import imageio
import cv2
transform = T.ToTensor()

def generate_heatmaps(img_path, save_path):
    im = Image.open(img_path)
    im = transform(im).permute(1, 2, 0)
    joints, heatmaps = generate_2d_joints(im)
    heatmaps = np.asarray(heatmaps).transpose(1, 2, 0)
    np.savez_compressed(save_path, heatmaps=heatmaps, joints=joints)
    print(f"Saved heatmaps to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_path", type=str, default="/path/to/img.jpg")
    parser.add_argument("--save_path", type=str, default="/path/to/save.npz")
    args = parser.parse_args()
    img_path = args.img_path
    save_path = args.save_path
    generate_heatmaps(img_path, save_path)

