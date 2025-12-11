import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import cv2

def visualize_3d_keypoints(keypoints_3d):
    # Create an Open3D point cloud object
    point_cloud = o3d.geometry.PointCloud()

    # Convert keypoints to Open3D format
    point_cloud.points = o3d.utility.Vector3dVector(keypoints_3d)

    # Create a visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # Add the point cloud to the visualizer
    vis.add_geometry(point_cloud)

    # Render the point cloud
    vis.run()
    vis.destroy_window()

def visualize_2d_keypoints(image_path, keypoints_2d):
    # Read the image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Plot the image
    plt.imshow(image)

    # Plot the keypoints
    keypoints_2d = np.array(keypoints_2d)
    plt.scatter(keypoints_2d[:, 0], keypoints_2d[:, 1], c='r', marker='o', s=3)

    # Show the plot
    plt.show()

def load_keypoints_3d(file_path):
    return np.load(file_path)

def load_keypoints_2d(file_path):
    return np.load(file_path)

def main(image_path, keypoints_3d_path, keypoints_2d_path):
    # Load 3D keypoints
    keypoints_3d = load_keypoints_3d(keypoints_3d_path)
    # Load 2D keypoints
    keypoints_2d = load_keypoints_2d(keypoints_2d_path)

    # Visualize 3D keypoints
    visualize_3d_keypoints(keypoints_3d)

    # Visualize 2D keypoints on the image
    visualize_2d_keypoints(image_path, keypoints_2d)

import open3d as o3d
import numpy as np

def visualize_two_point_clouds(point_cloud1, point_cloud2, joint_pairs):
    # Create a 3D coordinate frame
    # coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    #     size=1, origin=[0, 0, 0])



    # Create Open3D point cloud objects
    pc1 = o3d.geometry.PointCloud()
    pc2 = o3d.geometry.PointCloud()

    # Create an Open3D LineSet object for the skeleton



    # Convert points to Open3D format
    pc1.points = o3d.utility.Vector3dVector(point_cloud1)
    pc2.points = o3d.utility.Vector3dVector(point_cloud2)
    sk1 = o3d.geometry.LineSet()
    sk2 = o3d.geometry.LineSet()
    sk1.points = pc1.points
    sk2.points = pc2.points
    sk1.lines = o3d.utility.Vector2iVector(joint_pairs)
    sk2.lines = o3d.utility.Vector2iVector(joint_pairs)

    # Set the colors of the point clouds
    pc1.paint_uniform_color([1, 0, 0])  # Red color for the first point cloud
    pc2.paint_uniform_color([0, 1, 0])  # Green color for the second point cloud
    # Create a visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # Add the point clouds to the visualizer
    vis.add_geometry(sk1)
    vis.add_geometry(sk2)
    vis.add_geometry(pc1)
    vis.add_geometry(pc2)
    # vis.add_geometry(coordinate_frame)

    # Render the point clouds
    vis.run()
    vis.destroy_window()

def plot_3d_skeleton(keypoints, joint_pairs):
    # Create an Open3D point cloud object
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(keypoints)

    # Create an Open3D LineSet object for the skeleton
    skeleton = o3d.geometry.LineSet()
    skeleton.points = point_cloud.points
    skeleton.lines = o3d.utility.Vector2iVector(joint_pairs)

    # Create a visualizer and add the point cloud and skeleton
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(point_cloud)
    vis.add_geometry(skeleton)

    # Render the visualization
    vis.run()
    vis.destroy_window()

def visualize_two_point_clouds(point_cloud1, point_cloud2):
    # Create Open3D point cloud objects
    pc1 = o3d.geometry.PointCloud()
    pc2 = o3d.geometry.PointCloud()

    # Convert points to Open3D format
    pc1.points = o3d.utility.Vector3dVector(point_cloud1)
    pc2.points = o3d.utility.Vector3dVector(point_cloud2)

    # Set the colors of the point clouds
    pc1.paint_uniform_color([1, 0, 0])  # Red color for the first point cloud
    pc2.paint_uniform_color([0, 1, 0])  # Green color for the second point cloud


    # Create a visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # Add the point clouds to the visualizer
    vis.add_geometry(pc1)
    for point in np.asarray(pc2.points):
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)  # Adjust radius as needed
        sphere.paint_uniform_color([0, 1, 0])  # Green color
        sphere.translate(point)
        vis.add_geometry(sphere)

    # Render the point clouds
    vis.run()
    vis.destroy_window()


if __name__ == '__main__':
    path_gt = 'keypoint_gt.npy'
    path_pred = 'keypoint_pred.npy'

    gt = np.load(path_gt)
    pred = np.load(path_pred)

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

    JOINT_PAIRS_INDEX_ONLY = list({k for k in JOINT_PAIRS_MAP_ALL.keys()})
    # visualize_two_point_clouds(gt, pred, JOINT_PAIRS_INDEX_ONLY)
    plot_3d_skeleton(gt, JOINT_PAIRS_INDEX_ONLY)

