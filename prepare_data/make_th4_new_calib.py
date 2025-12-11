import os
import glob
import cv2
import json
import numpy as np
import smplx
import torch

KEYPOINT_PARTS = {'pelvis': 'body',
                  'left_hip': 'body',
                  'right_hip': 'body',
                  'spine1': 'body',
                  'left_knee': 'body',
                  'right_knee': 'body',
                  'spine2': 'body',
                  'left_ankle': 'body',
                  'right_ankle': 'body',
                  'spine3': 'body',
                  'left_foot': 'body',
                  'right_foot': 'body',
                  'neck': 'body,flame',
                  'left_collar': 'body',
                  'right_collar': 'body',
                  'head': 'body,head,flame',
                  'left_shoulder': 'body',
                  'right_shoulder': 'body',
                  'left_elbow': 'body',
                  'right_elbow': 'body',
                  'left_wrist': 'body,hand',
                  'right_wrist': 'body,hand',
                  'jaw': 'body,head,flame',
                  'left_eye_smplx': 'body,head,flame',
                  'right_eye_smplx': 'body,head,flame',
                  'left_index1': 'hand',
                  'left_index2': 'hand',
                  'left_index3': 'hand',
                  'left_middle1': 'hand',
                  'left_middle2': 'hand',
                  'left_middle3': 'hand',
                  'left_pinky1': 'hand',
                  'left_pinky2': 'hand',
                  'left_pinky3': 'hand',
                  'left_ring1': 'hand',
                  'left_ring2': 'hand',
                  'left_ring3': 'hand',
                  'left_thumb1': 'hand',
                  'left_thumb2': 'hand',
                  'left_thumb3': 'hand',
                  'right_index1': 'hand',
                  'right_index2': 'hand',
                  'right_index3': 'hand',
                  'right_middle1': 'hand',
                  'right_middle2': 'hand',
                  'right_middle3': 'hand',
                  'right_pinky1': 'hand',
                  'right_pinky2': 'hand',
                  'right_pinky3': 'hand',
                  'right_ring1': 'hand',
                  'right_ring2': 'hand',
                  'right_ring3': 'hand',
                  'right_thumb1': 'hand',
                  'right_thumb2': 'hand',
                  'right_thumb3': 'hand',
                  'nose': 'body,head',
                  'right_eye': 'body,head',
                  'left_eye': 'body,head',
                  'right_ear': 'body,head',
                  'left_ear': 'body,head',
                  'left_big_toe': 'body',
                  'left_small_toe': 'body',
                  'left_heel': 'body',
                  'right_big_toe': 'body',
                  'right_small_toe': 'body',
                  'right_heel': 'body',
                  'left_thumb': 'hand',
                  'left_index': 'hand',
                  'left_middle': 'hand',
                  'left_ring': 'hand',
                  'left_pinky': 'hand',
                  'right_thumb': 'hand',
                  'right_index': 'hand',
                  'right_middle': 'hand',
                  'right_ring': 'hand',
                  'right_pinky': 'hand',
                  'right_eye_brow1': 'face,head,flame',
                  'right_eye_brow2': 'face,head,flame',
                  'right_eye_brow3': 'face,head,flame',
                  'right_eye_brow4': 'face,head,flame',
                  'right_eye_brow5': 'face,head,flame',
                  'left_eye_brow5': 'face,head,flame',
                  'left_eye_brow4': 'face,head,flame',
                  'left_eye_brow3': 'face,head,flame',
                  'left_eye_brow2': 'face,head,flame',
                  'left_eye_brow1': 'face,head,flame',
                  'nose1': 'face,head,flame',
                  'nose2': 'face,head,flame',
                  'nose3': 'face,head,flame',
                  'nose4': 'face,head,flame',
                  'right_nose_2': 'face,head,flame',
                  'right_nose_1': 'face,head,flame',
                  'nose_middle': 'face,head,flame',
                  'left_nose_1': 'face,head,flame',
                  'left_nose_2': 'face,head,flame',
                  'right_eye1': 'face,head,flame',
                  'right_eye2': 'face,head,flame',
                  'right_eye3': 'face,head,flame',
                  'right_eye4': 'face,head,flame',
                  'right_eye5': 'face,head,flame',
                  'right_eye6': 'face,head,flame',
                  'left_eye4': 'face,head,flame',
                  'left_eye3': 'face,head,flame',
                  'left_eye2': 'face,head,flame',
                  'left_eye1': 'face,head,flame',
                  'left_eye6': 'face,head,flame',
                  'left_eye5': 'face,head,flame',
                  'right_mouth_1': 'face,head,flame',
                  'right_mouth_2': 'face,head,flame',
                  'right_mouth_3': 'face,head,flame',
                  'mouth_top': 'face,head,flame',
                  'left_mouth_3': 'face,head,flame',
                  'left_mouth_2': 'face,head,flame',
                  'left_mouth_1': 'face,head,flame',
                  'left_mouth_5': 'face,head,flame',
                  'left_mouth_4': 'face,head,flame',
                  'mouth_bottom': 'face,head,flame',
                  'right_mouth_4': 'face,head,flame',
                  'right_mouth_5': 'face,head,flame',
                  'right_lip_1': 'face,head,flame',
                  'right_lip_2': 'face,head,flame',
                  'lip_top': 'face,head,flame',
                  'left_lip_2': 'face,head,flame',
                  'left_lip_1': 'face,head,flame',
                  'left_lip_3': 'face,head,flame',
                  'lip_bottom': 'face,head,flame',
                  'right_lip_3': 'face,head,flame',
                  'right_contour_1': 'face,head,flame',
                  'right_contour_2': 'face,head,flame',
                  'right_contour_3': 'face,head,flame',
                  'right_contour_4': 'face,head,flame',
                  'right_contour_5': 'face,head,flame',
                  'right_contour_6': 'face,head,flame',
                  'right_contour_7': 'face,head,flame',
                  'right_contour_8': 'face,head,flame',
                  'contour_middle': 'face,head,flame',
                  'left_contour_8': 'face,head,flame',
                  'left_contour_7': 'face,head,flame',
                  'left_contour_6': 'face,head,flame',
                  'left_contour_5': 'face,head,flame',
                  'left_contour_4': 'face,head,flame',
                  'left_contour_3': 'face,head,flame',
                  'left_contour_2': 'face,head,flame',
                  'left_contour_1': 'face,head,flame'}

OPENPOSE_JOINTS = [
    'nose', 'neck',
    'right_shoulder', 'right_elbow', 'right_wrist',
    'left_shoulder', 'left_elbow', 'left_wrist',
    'pelvis',
    'right_hip', 'right_knee', 'right_ankle',
    'left_hip', 'left_knee', 'left_ankle',
    'right_eye', 'left_eye', 'right_ear', 'left_ear',
    'left_wrist',
    'left_thumb1', 'left_thumb2', 'left_thumb3', 'left_thumb',
    'left_index1', 'left_index2', 'left_index3', 'left_index',
    'left_middle1', 'left_middle2', 'left_middle3', 'left_middle',
    'left_ring1', 'left_ring2', 'left_ring3', 'left_ring',
    'left_pinky1', 'left_pinky2', 'left_pinky3', 'left_pinky',
    'right_wrist',
    'right_thumb1', 'right_thumb2', 'right_thumb3', 'right_thumb',
    'right_index1', 'right_index2', 'right_index3', 'right_index',
    'right_middle1', 'right_middle2', 'right_middle3', 'right_middle',
    'right_ring1', 'right_ring2', 'right_ring3', 'right_ring',
    'right_pinky1', 'right_pinky2', 'right_pinky3', 'right_pinky',
    # Face contour
    'right_contour_1',
    'right_contour_2',
    'right_contour_3',
    'right_contour_4',
    'right_contour_5',
    'right_contour_6',
    'right_contour_7',
    'right_contour_8',
    'contour_middle',
    'left_contour_8',
    'left_contour_7',
    'left_contour_6',
    'left_contour_5',
    'left_contour_4',
    'left_contour_3',
    'left_contour_2',
    'left_contour_1',
    # Eye brows
    'right_eye_brow1',
    'right_eye_brow2',
    'right_eye_brow3',
    'right_eye_brow4',
    'right_eye_brow5',
    'left_eye_brow5',
    'left_eye_brow4',
    'left_eye_brow3',
    'left_eye_brow2',
    'left_eye_brow1',
    'nose1',
    'nose2',
    'nose3',
    'nose4',
    'right_nose_2',
    'right_nose_1',
    'nose_middle',
    'left_nose_1',
    'left_nose_2',
    'right_eye1',
    'right_eye2',
    'right_eye3',
    'right_eye4',
    'right_eye5',
    'right_eye6',
    'left_eye4',
    'left_eye3',
    'left_eye2',
    'left_eye1',
    'left_eye6',
    'left_eye5',
    'right_mouth_1',
    'right_mouth_2',
    'right_mouth_3',
    'mouth_top',
    'left_mouth_3',
    'left_mouth_2',
    'left_mouth_1',
    'left_mouth_5',  # 59 in OpenPose output
    'left_mouth_4',  # 58 in OpenPose output
    'mouth_bottom',
    'right_mouth_4',
    'right_mouth_5',
    'right_lip_1',
    'right_lip_2',
    'lip_top',
    'left_lip_2',
    'left_lip_1',
    'left_lip_3',
    'lip_bottom',
    'right_lip_3',
]


def get_part_idxs():
    #'openpose19':
    mapping = {}
    dset_keyp_names = OPENPOSE_JOINTS[:19]
    # for idx, name in enumerate(KEYPOINT_NAMES):
    #     if name in dset_keyp_names:
    #         mapping[idx] = dset_keyp_names.index(name)

    for idx, name in enumerate(dset_keyp_names):
        if name in KEYPOINT_PARTS:
            mapping[idx] = list(KEYPOINT_PARTS.keys()).index(name)

    # model_keyps_idxs = np.array(list(mapping.keys()), dtype=np.int64)
    dset_keyps_idxs = np.array(list(mapping.values()), dtype=np.int64)
    return dset_keyps_idxs


def extract_position_from_extrinsic(extrinsic):
    # Extract the rotation matrix (first 3x3 part of the extrinsic matrix)
    rotation_transposed = extrinsic[:3, :3]
    # The original rotation matrix is the transpose of what's in the extrinsic matrix
    # rotation = np.transpose(rotation_transposed)

    # Extract the translated position vector (last column of the extrinsic matrix)
    translated_pos = extrinsic[:3, 3]
    # Reverse the translation to get the original position vector
    # Multiply by -1 because the extrinsic translation is -rotation @ original_pos
    original_pos = np.linalg.inv(-rotation_transposed) @ translated_pos
    return original_pos


def extract_rotation_from_extrinsic(extrinsic):
    # Extract the transposed rotation matrix (first 3x3 part of the extrinsic matrix)
    rotation_transposed = extrinsic[:3, :3]

    # The original rotation matrix is the transpose of what's in the extrinsic matrix
    original_rotation = np.transpose(rotation_transposed)

    return original_rotation


def project_keypoints_3d_to_2d(keypoints, intrinsic, extrinsic):
    # untrans_pos
    pos = extract_position_from_extrinsic(extrinsic)
    #pos = np.array([-0.257384, 1.128346, 1.963741])
    #print("pos", pos)
    trans = extract_rotation_from_extrinsic(extrinsic)
    #trans = np.array([[0.991520, -0.018086, 0.128692], [0.000000, -0.990268, -0.139173], [0.129957, 0.137993, -0.981870]])
    #print("trans", trans)
    #print(keypoints.shape, pos.shape)
    untrans_pos = np.linalg.inv(trans[np.newaxis, :]) @ (keypoints - pos[np.newaxis, :])[:, :, np.newaxis]
    #print(untrans_pos.shape)
    #exit()
    # uncook
    pos = intrinsic[np.newaxis, :] @ untrans_pos
    pos = pos[:, :, 0]
    #print(pos.shape)
    pos[:, 0] = pos[:, 0] / abs(pos[:, 2])
    pos[:, 1] = pos[:, 1] / abs(pos[:, 2])
    #print(pos.shape)
    # Return only the x and y coordinates, now normalized
    return pos[:, 0:2]


def extract_and_merge_image_ids(img_file_path, msk_file_path):
    # Function to extract the xxx from xxx.jpg
    def extract_id(file_path):
        with open(file_path, 'r') as file:
            return [line.strip().split('\\')[-1].replace('.jpg', '') for line in file]

    # Extract IDs from both files
    img_list = extract_id(img_file_path)
    msk_list = extract_id(msk_file_path)

    #print(np.unique(img_list))
    #print(np.unique(msk_list))
    # Merge the lists and remove duplicates
    merged_list = list(set(img_list + msk_list))
    
    return merged_list


def main():



    # 2500, 5060, 3110
    for time_step in range(0, 3110, 1):
    

        root = os.path.join("/", "projects", "MAD3D", "user", "subject02")
        imgs_path = os.path.join(root, "images")
        masks_path = os.path.join(root, "masks")
        
        miss = extract_and_merge_image_ids(os.path.join(root, "missing_img_files.txt"), os.path.join(root, "missing_msk_files.txt"))

        #print(miss)
        #exit()

        dst_root = os.path.join("/", "projects", "MAD3D", "user", "th4_data_s02")
        os.makedirs(dst_root, exist_ok=True)

        # load json
        with open(os.path.join(root, "calibration2.json"), 'r') as file:
            trans = json.load(file)
        with open(os.path.join(root, "rotation_matrix.json"), 'r') as file:
            rot = np.array(json.load(file))
        #print(rot)
        #exit()
        #print(trans.keys())

        Is = []
        Es = []

        for i in range(24):
            cam = trans[f"cam{i:02d}"]
            I = np.array(cam['K']).reshape(3, 3)
            I[0, 0] *= 512./1150.
            I[1, 1] *= 512./1150.
            I[0, 2] *= 512./1150.
            I[1, 2] *= 512./1150.
            Is.append(I)
            #print(I)
            E = np.zeros((3, 4))
            E[:3, :3] = np.array(cam['R']).reshape(3, 3)
            E[:3, 3:4] = np.array(cam['T']).reshape(3, 1) * 2.0 / 3.35
            Es.append(E)

        if f"{time_step:08d}" in miss:
            print(time_step)
            continue

        # initialize smpl model
        model_path = os.path.join("/", "projects", "MAD3D", "user", "sample", "models", "smplx")
        smpl = smplx.SMPLX(model_path=model_path, gender='neutral', use_pca=False, num_pca_comps=45, flat_hand_mean=True, batch_size=1)

        # load smpl data
        smpl_data = np.load(os.path.join(root, 'smpl_params.npz'), allow_pickle=True)
        smpl_data = dict(smpl_data)
        smpl_data = {k:torch.from_numpy(v.astype(np.float32)) for k,v in smpl_data.items()}
        #print(smpl_data)
        #exit()
        #smpl_data['transl'][time_step] = smpl_data['transl'][time_step] * 2.0 / 3.35

        smpl_out = smpl.forward(
            global_orient=smpl_data['global_orient'][time_step].unsqueeze(0), 
            transl=smpl_data['transl'][time_step].unsqueeze(0), #* 2.0 / 3.35, 
            body_pose=smpl_data['body_pose'][time_step].unsqueeze(0), 
            jaw_pose=smpl_data['jaw_pose'][time_step].unsqueeze(0), 
            betas=smpl_data['betas'][0].unsqueeze(0), 
            expression=smpl_data['expression'][time_step].unsqueeze(0), 
            left_hand_pose=smpl_data['left_hand_pose'][time_step].unsqueeze(0), 
            right_hand_pose=smpl_data['right_hand_pose'][time_step].unsqueeze(0), 
        )

    

        BODY_IDXS = get_part_idxs()
        keypoints3d = smpl_out.joints.squeeze(0).detach().numpy()[BODY_IDXS] * 2.0 / 3.35
        keypoints3d = (rot @ keypoints3d.T).T
        #print(keypoints3d)

        #exit()

        for i in range(0, 24, 3):

            # specify camera
            src1 = os.path.join(imgs_path, f"cam{i:02d}")
            #src2 = os.path.join(imgs_path, f"cam{i+3:02d}")
            src2 = os.path.join(imgs_path, f"cam{i+2:02d}")
            tar1 = os.path.join(imgs_path, f"cam{i+1:02d}")
            print("group")
            print(src1)
            print(src2)
            print(tar1)

            # load images
            img_n = f"{time_step:08d}.jpg"
            src1_image_p = os.path.join(src1, img_n)
            src2_image_p = os.path.join(src2, img_n)
            tar1_image_p = os.path.join(tar1, img_n)

            msrc1 = os.path.join(masks_path, f"cam{i:02d}")
            #msrc2 = os.path.join(masks_path, f"cam{i+3:02d}")
            msrc2 = os.path.join(masks_path, f"cam{i+2:02d}")
            mtar1 = os.path.join(masks_path, f"cam{i+1:02d}")

            mask_n = f"{time_step:08d}.jpg"
            src1_mask_p = os.path.join(msrc1, mask_n)
            src2_mask_p = os.path.join(msrc2, mask_n)
            tar1_mask_p = os.path.join(mtar1, mask_n)

            src1_mask = cv2.imread(src1_mask_p)[:, :1150, :]/255.
            src2_mask = cv2.imread(src2_mask_p)[:, :1150, :]/255.
            tar1_mask = cv2.imread(tar1_mask_p)[:, :1150, :]/255.


            src1_image = cv2.imread(src1_image_p)[:, :1150, :]
            src2_image = cv2.imread(src2_image_p)[:, :1150, :]
            tar1_image = cv2.imread(tar1_image_p)[:, :1150, :]

            src1_mask[src1_mask>=0.66] = 1
            src1_mask[src1_mask<0.66] = 0
            src1_image *= src1_mask.astype(np.uint8)
            src2_mask[src2_mask>=0.66] = 1
            src2_mask[src2_mask<0.66] = 0
            src2_image *= src2_mask.astype(np.uint8)
            tar1_mask[tar1_mask>=0.66] = 1
            tar1_mask[tar1_mask<0.66] = 0
            tar1_image *= tar1_mask.astype(np.uint8)

            src1_image = cv2.resize(src1_image, (512, 512), interpolation=cv2.INTER_CUBIC)
            src2_image = cv2.resize(src2_image, (512, 512), interpolation=cv2.INTER_CUBIC)
            tar1_image = cv2.resize(tar1_image, (512, 512), interpolation=cv2.INTER_CUBIC)

            #folder = f"{i:02d}_{i+3:02d}_{i+1:02d}_{time_step:08d}"
            folder = f"{i:02d}_{i+2:02d}_{i+1:02d}_{time_step:08d}"

            img_folder = os.path.join(dst_root, "val", "img", folder)
            os.makedirs(img_folder, exist_ok=True)
            cv2.imwrite(os.path.join(img_folder, "0.jpg"), src1_image)
            cv2.imwrite(os.path.join(img_folder, "1.jpg"), src2_image)
            cv2.imwrite(os.path.join(img_folder, "2.jpg"), tar1_image)


            #cv2.imwrite(os.path.join(img_folder, "0densepose.0001.png"), np.zeros((512, 512, 3)))
            #cv2.imwrite(os.path.join(img_folder, "1densepose.0001.png"), np.zeros((512, 512, 3)))
            #cv2.imwrite(os.path.join(img_folder, "2densepose.0001.png"), np.zeros((512, 512, 3)))

            # load masks
            src1 = os.path.join(masks_path, f"cam{i:02d}")
            #src2 = os.path.join(masks_path, f"cam{i+3:02d}")
            src2 = os.path.join(masks_path, f"cam{i+2:02d}")
            tar1 = os.path.join(masks_path, f"cam{i+1:02d}")

            mask_n = f"{time_step:08d}.jpg"
            src1_mask_p = os.path.join(src1, mask_n)
            src2_mask_p = os.path.join(src2, mask_n)
            tar1_mask_p = os.path.join(tar1, mask_n)

            src1_mask = cv2.imread(src1_mask_p)[:, :1150, :]
            src2_mask = cv2.imread(src2_mask_p)[:, :1150, :]
            tar1_mask = cv2.imread(tar1_mask_p)[:, :1150, :]

            src1_mask = cv2.resize(src1_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
            src2_mask = cv2.resize(src2_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
            tar1_mask = cv2.resize(tar1_mask, (512, 512), interpolation=cv2.INTER_NEAREST)

            #folder = f"{i:02d}_{i+3:02d}_{i+1:02d}_{time_step:08d}"
            folder = f"{i:02d}_{i+2:02d}_{i+1:02d}_{time_step:08d}"

            mask_folder = os.path.join(dst_root, "val", "mask", folder)
            os.makedirs(mask_folder, exist_ok=True)
            cv2.imwrite(os.path.join(mask_folder, "0.png"), src1_mask)
            cv2.imwrite(os.path.join(mask_folder, "1.png"), src2_mask)
            cv2.imwrite(os.path.join(mask_folder, "2.png"), tar1_mask)

            # save E and I
            #folder = f"{i:02d}_{i+3:02d}_{i+1:02d}_{time_step:08d}"
            folder = f"{i:02d}_{i+2:02d}_{i+1:02d}_{time_step:08d}"

            parm_folder = os.path.join(dst_root, "val", "parm", folder)
            os.makedirs(parm_folder, exist_ok=True)
            np.save(os.path.join(parm_folder, "0_intrinsic.npy"), Is[i])
            #np.save(os.path.join(parm_folder, "1_intrinsic.npy"), Is[i+3])
            np.save(os.path.join(parm_folder, "1_intrinsic.npy"), Is[i+2])
            np.save(os.path.join(parm_folder, "2_intrinsic.npy"), Is[i+1])

            np.save(os.path.join(parm_folder, "0_extrinsic.npy"), Es[i])
            #np.save(os.path.join(parm_folder, "1_extrinsic.npy"), Es[i+3])
            np.save(os.path.join(parm_folder, "1_extrinsic.npy"), Es[i+2])
            np.save(os.path.join(parm_folder, "2_extrinsic.npy"), Es[i+1])



            # dummy pose
            #folder = f"{i:02d}_{i+3:02d}_{i+1:02d}_{time_step:08d}"
            folder = f"{i:02d}_{i+2:02d}_{i+1:02d}_{time_step:08d}"
            #Es[i][:, -1] /= (2.0 / 3.35)
            #Es[i+2][:, -1] /= (2.0 / 3.35)
            #Es[i+1][:, -1] /= (2.0 / 3.35)
            #print(keypoints3d)
            src1_k2d = project_keypoints_3d_to_2d(keypoints3d, Is[i], Es[i])
            src2_k2d = project_keypoints_3d_to_2d(keypoints3d, Is[i+2], Es[i+2])
            tar1_k2d = project_keypoints_3d_to_2d(keypoints3d, Is[i+1], Es[i+1])
            #print(keypoints3d)
            key_folder = os.path.join(dst_root, "val", "keypoints_2d", folder)
            os.makedirs(key_folder, exist_ok=True)
            dummy = np.zeros((19, 2))
            np.save(os.path.join(key_folder, "0_keypoints_2d.npy"), src1_k2d)#dummy)
            np.save(os.path.join(key_folder, "1_keypoints_2d.npy"), src2_k2d)#dummy)
            np.save(os.path.join(key_folder, "2_keypoints_2d.npy"), tar1_k2d)#dummy)

            # Plot each UV coordinate as a dot on the image
            for coord in src1_k2d:
                x, y = int(coord[0]), int(coord[1])
                cv2.circle(src1_image, (x, y), 5, (0, 255, 0), -1)

            # Plot each UV coordinate as a dot on the image
            for coord in src2_k2d:
                x, y = int(coord[0]), int(coord[1])
                cv2.circle(src2_image, (x, y), 5, (0, 255, 0), -1)

            # Plot each UV coordinate as a dot on the image
            for coord in tar1_k2d:
                x, y = int(coord[0]), int(coord[1])
                cv2.circle(tar1_image, (x, y), 5, (0, 255, 0), -1)
            # Display the image
            #cv2.imshow('UV Coordinates', src1_image)



            dummy = {'joint_lebel': np.zeros((2, 19, 512))}
            np.savez(os.path.join(key_folder, "0_keypoints_2d_labels.npz"), dummy)
            np.savez(os.path.join(key_folder, "1_keypoints_2d_labels.npz"), dummy)
            np.savez(os.path.join(key_folder, "2_keypoints_2d_labels.npz"), dummy)

            # dummy pose
            #folder = f"{i:02d}_{i+3:02d}_{i+1:02d}_{time_step:08d}"
            folder = f"{i:02d}_{i+2:02d}_{i+1:02d}_{time_step:08d}"

            key_folder = os.path.join(dst_root, "val", "keypoints_3d", folder)
            os.makedirs(key_folder, exist_ok=True)
            dummy = np.zeros((19, 3))
            np.save(os.path.join(key_folder, "0_keypoints_3d.npy"), keypoints3d)#dummy)
            np.save(os.path.join(key_folder, "1_keypoints_3d.npy"), keypoints3d)#dummy)
            np.save(os.path.join(key_folder, "2_keypoints_3d.npy"), keypoints3d)#dummy)


            cv2.imwrite(os.path.join(key_folder, "0_keypoints_3d.png"), src1_image)
            cv2.imwrite(os.path.join(key_folder, "1_keypoints_3d.png"), src2_image)
            cv2.imwrite(os.path.join(key_folder, "2_keypoints_3d.png"), tar1_image)

if __name__=="__main__":
    main()
