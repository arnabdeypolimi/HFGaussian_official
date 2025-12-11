
import glob
from PIL import Image
from torchvision import transforms as T
import numpy as np
from tqdm import tqdm
import os
import natsort
import imageio
import cv2
import shlex
import shutil
import concurrent.futures

transform = T.ToTensor()

def process_image(img, gpu_id):
    save_path = img.replace('.jpg', '.npz')
    if os.path.exists(save_path):
        os.remove(save_path)
    safe_img = shlex.quote(img)
    safe_save = shlex.quote(save_path)
    cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} python create_heatmap.py --img_path {safe_img}  --save_path {safe_save}"
    os.system(cmd)


def main():
    path = "/render_data/"
    list_ = ['rectified_local/train', 'rectified_local/val']
    paths = []
    for l in list_:
        scene_name = os.path.join(path, l)

        temp = glob.glob(scene_name + '/img/*/*.jpg')
        paths.extend(temp)

    # Use ThreadPoolExecutor to process images in parallel
    num_gpus = 2
    gpu_ids = [1 for i in range(len(paths))]

    # Use ThreadPoolExecutor to process images in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        list(tqdm(executor.map(process_image, paths, gpu_ids), total=len(paths)))


if __name__ == "__main__":
    main()