""" Demo to show prediction results.
    Author: chenxi-wang
"""

import os
import sys
import numpy as np
import open3d as o3d
import argparse
import importlib
import scipy.io as scio
from PIL import Image
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
import numpy as np
from PIL import Image
import scipy.io as scio
import os
import torch
from graspnetAPI import GraspGroup

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'utils'))

from graspnet import GraspNet, pred_decode
from graspnet_dataset import GraspNetDataset
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint_path', required=True, help='Model checkpoint path')
parser.add_argument('--num_point', type=int, default=25000, help='Point Number [default: 20000]')
parser.add_argument('--num_view', type=int, default=300, help='View Number [default: 300]')
parser.add_argument('--collision_thresh', type=float, default=0.01, help='Collision Threshold in collision detection [default: 0.01]')
parser.add_argument('--voxel_size', type=float, default=0.01, help='Voxel Size to process point clouds before collision detection [default: 0.01]')
cfgs = parser.parse_args()


def get_net():
    # Init the model
    net = GraspNet(input_feature_dim=0, num_view=cfgs.num_view, num_angle=12, num_depth=4,
            cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01,0.02,0.03,0.04], is_training=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net.to(device)
    # Load checkpoint
    checkpoint = torch.load(cfgs.checkpoint_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch']
    print("-> loaded checkpoint %s (epoch: %d)"%(cfgs.checkpoint_path, start_epoch))
    # set model to eval mode
    net.eval()
    return net

def wait_for_message(node, topic, msg_type, timeout=5.0):
    """Helper per ricevere un singolo messaggio"""
    received_msg = None
    
    def callback(msg):
        nonlocal received_msg
        received_msg = msg

    sub = node.create_subscription(msg_type, topic, callback, 10)
    
    start = time.time()
    while received_msg is None:
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - start > timeout:
            node.destroy_subscription(sub)
            raise TimeoutError(f"Nessun messaggio ricevuto sul topic {topic} dopo {timeout}s")
            
    node.destroy_subscription(sub)
    return received_msg


def get_pointcloud_from_ros2(topic='/camera/camera/depth/color/points', timeout=5.0):
    """
    Riceve point cloud dal topic ROS2 e lo restituisce come array organized (H, W, 3)
    se il messaggio è organized, altrimenti come (N, 3)
    """
    if not rclpy.ok():
        rclpy.init()
    
    node = rclpy.create_node('pointcloud_getter')
    
    try:
        msg = wait_for_message(node, topic, PointCloud2, timeout)
        
        is_organized = msg.height > 1  # Se height > 1, è organized
        print(f"PointCloud ricevuto: {msg.width}x{msg.height}, organized={is_organized}")
        
        # Leggi tutti i punti inclusi NaN (per mantenere struttura organized)
        points_gen = point_cloud2.read_points(
            msg, 
            field_names=("x", "y", "z", "rgb"), 
            skip_nans=False  # IMPORTANTE: mantieni NaN per structured cloud
        )
        structured_arr = np.array(list(points_gen))
        
        # Estrai XYZ
        cloud_xyz = np.column_stack((
            structured_arr['x'], 
            structured_arr['y'], 
            structured_arr['z']
        )).astype(np.float32)
        
        # Estrai RGB
        rgb_floats = structured_arr['rgb']
        rgb_int = rgb_floats.view(np.uint32)
        r = ((rgb_int >> 16) & 0xFF).astype(np.float32) / 255.0
        g = ((rgb_int >> 8) & 0xFF).astype(np.float32) / 255.0
        b = (rgb_int & 0xFF).astype(np.float32) / 255.0
        cloud_rgb = np.column_stack((r, g, b))
        
        if is_organized:
            # Reshape in formato (H, W, 3) - organized point cloud
            cloud_xyz = cloud_xyz.reshape((msg.height, msg.width, 3))
            cloud_rgb = cloud_rgb.reshape((msg.height, msg.width, 3))
        
        return cloud_xyz, cloud_rgb, is_organized
        
    finally:
        node.destroy_node()


def get_and_process_data(data_dir):
    """
    Usa point cloud + colori da ROS2, workspace_mask da disco
    """
    
    # Load SOLO workspace_mask dal disco (non serve più depth, color, meta.mat!)
    workspace_mask = np.array(Image.open(os.path.join(data_dir, 'workspace_mask.png')))
    
    # Get point cloud dal topic ROS2 (sostituisce create_point_cloud_from_depth_image)
    cloud, color, is_organized = get_pointcloud_from_ros2(
        '/camera/camera/depth/color/points', 
        timeout=5.0
    )
    
    if is_organized:
        # cloud è (H, W, 3), possiamo applicare workspace_mask direttamente!
        print(f"Cloud organized: {cloud.shape}, Mask: {workspace_mask.shape}")
        
        # Resize mask se necessario per matchare cloud dimensions
        if workspace_mask.shape != cloud.shape[:2]:
            from PIL import Image as PILImage
            workspace_mask = np.array(
                PILImage.fromarray(workspace_mask).resize(
                    (cloud.shape[1], cloud.shape[0]), 
                    PILImage.NEAREST
                )
            )
        
        # Crea mask combinata: workspace E depth valida (z > 0)
        valid_depth = ~np.isnan(cloud[:, :, 2]) & (cloud[:, :, 2] > 0)
        mask = workspace_mask.astype(bool) & valid_depth
        
        # Appiattisci e filtra
        cloud_masked = cloud.reshape(-1, 3)[mask.reshape(-1)]
        color_masked = color.reshape(-1, 3)[mask.reshape(-1)]
        
    else:
        # cloud è già (N, 3) unorganized - usa bounding box 3D
        print(f"Cloud unorganized: {cloud.shape}")
        
        # Filtra per profondità valida
        valid = ~np.isnan(cloud[:, 2]) & (cloud[:, 2] > 0.0) & (cloud[:, 2] < 2.0)
        
        # Opzionale: aggiungi limiti XY del workspace
        # valid &= (cloud[:, 0] > -0.5) & (cloud[:, 0] < 0.5)
        # valid &= (cloud[:, 1] > -0.5) & (cloud[:, 1] < 0.5)
        
        cloud_masked = cloud[valid]
        color_masked = color[valid]
    
    print(f"Punti dopo filtering: {len(cloud_masked)}")
    
    # Sample points (come nel codice originale)
    if len(cloud_masked) >= cfgs.num_point:
        idxs = np.random.choice(len(cloud_masked), cfgs.num_point, replace=False)
    else:
        idxs1 = np.arange(len(cloud_masked))
        idxs2 = np.random.choice(len(cloud_masked), cfgs.num_point-len(cloud_masked), replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)
    
    cloud_sampled = cloud_masked[idxs]
    color_sampled = color_masked[idxs]

    # Convert to Open3D
    cloud_o3d = o3d.geometry.PointCloud()
    cloud_o3d.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
    cloud_o3d.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))
    
    # Prepare data for GraspNet
    end_points = dict()
    cloud_sampled = torch.from_numpy(cloud_sampled[np.newaxis].astype(np.float32))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cloud_sampled = cloud_sampled.to(device)
    end_points['point_clouds'] = cloud_sampled
    end_points['cloud_colors'] = color_sampled

    return end_points, cloud_o3d

def get_grasps(net, end_points):
    # Forward pass
    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)
    gg_array = grasp_preds[0].detach().cpu().numpy()
    gg = GraspGroup(gg_array)
    return gg

def collision_detection(gg, cloud):
    mfcdetector = ModelFreeCollisionDetector(cloud, voxel_size=cfgs.voxel_size)
    collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=cfgs.collision_thresh)
    gg = gg[~collision_mask]
    return gg

def vis_grasps(gg, cloud):
    gg.nms()
    gg.sort_by_score()
    gg = gg[:2]
    print(gg)
    for i in range(len(gg)):
        grasp = gg[i]  # grasp è un'istanza della classe Grasp
    
        # Posizione (traslazione)
        position = grasp.translation  # numpy array shape (3,)
        
        # Rotazione (matrice 3x3)
        rotation = grasp.rotation_matrix  # numpy array shape (3,3)
        
        # Score (qualità della presa)
        score = grasp.score
    
        print(f"Grasp {i}: position = {position}, rotation matrix =\n{rotation}, score = {score}")
    grippers = gg.to_open3d_geometry_list()
    o3d.visualization.draw_geometries([cloud, *grippers])

def demo(data_dir):
    net = get_net()
    end_points, cloud = get_and_process_data(data_dir)
    gg = get_grasps(net, end_points)
    if cfgs.collision_thresh > 0:
        gg = collision_detection(gg, np.array(cloud.points))
    vis_grasps(gg, cloud)

if __name__=='__main__':
    
    data_dir = '/home/lpedata/workspaces/grasp_mobiwork_ws/src/GraspNet-PointNet2-Pytorch-General-Upgrade/doc/example_data'
    demo(data_dir)
