from pathlib import Path
import json

import torch
import torch.nn as nn
import numpy as np
from PIL import Image

# Configuration
DATA_DIR = "dataset/nerf_synthetic/"

NEAR, FAR = 2.0, 6.0
NUM_RAYS = 1024
NUM_SAMPLES = 64

L_POS = 10
L_DIR = 4
LR = 5e-4


# 1. Dataset loading
def load_blender(scene: str="lego", split: str="train") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Load a Blender dataset split.
    Args:
        scene: str, name of the scene to load
        split: str, which split to load ("train", "val", or "test")

    Returns:
        images: (N, H, W, 3)
        poses:  (N, 4, 4)
        K:      (3, 3)
    """

    # __file__ is at project_root/src/this_file.py
    project_root_path = Path(__file__).resolve().parent.parent
    print(f"Found project_root at {project_root_path}.")

    scene_path = project_root_path / DATA_DIR / scene
    print(f"Found scene at {scene_path}.")

    print(f'Loading split "{split}"...')

    with open(scene_path / f"transforms_{split}.json") as file:
        metadata = json.load(file)

    images = []
    poses = []

    for frame in metadata["frames"]:
        # Load image
        img = Image.open(scene_path / (frame["file_path"] + ".png"))
        # Transform pillow image into float32 tensor and normalize
        img = torch.tensor(np.asarray(img.convert("RGBA")), dtype=torch.float32) / 255.0
        # Make the background white:
        # we first multiply the original RGB color based on their opacity
        # this makes more transparent locations darker
        # then, we add white to it according to how transparent the location was
        img = img[..., :3] * img[..., 3:4] + (1.0 - img[..., 3:4])

        images.append(img)
        poses.append(frame["transform_matrix"])

    print(f"Loaded {len(images)} images.")
    print(f"Loaded {len(poses)} poses.")
    print(f"Shape of a single image: {images[0].shape}.")

    h, w = images[0].shape[:2]

    f = w / (2 * np.tan(metadata["camera_angle_x"] / 2))  # focal length
    c_x, c_y = w / 2, h / 2  # center x, center y
    intrinsic_matrix = torch.tensor([[f, 0, c_x], [0, f, c_y], [0, 0, 1]], dtype=torch.float32)

    print("Intrinsic Matrix:")
    for row in intrinsic_matrix:
        print("\t".join(f"{v:.1f}" for v in row))

    images = torch.stack(images)  # shape (num_examples, H, W, 3)
    poses = torch.tensor(poses, dtype=torch.float32)  # shape (num_examples, 4, 4)

    return images, poses, intrinsic_matrix


# 2. Ray generation
def generate_rays(c2w: torch.Tensor, intrinsic_matrix: torch.Tensor, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate rays for all pixels in an image given the camera-to-world transformation matrix and intrinsic matrix

    Args:
        c2w:              (4, 4), camera-to-world transformation matrix
        intrinsic_matrix: (3, 3), camera intrinsic matrix
        H, W:             image height and width

    Returns:
        rays_origin: (H * W, 3), the origin of each ray
        rays_direction: (H * W, 3), the direction of each ray
    """

    v, u = torch.meshgrid(
        torch.arange(H, device=c2w.device),
        torch.arange(W, device=c2w.device),
        indexing="ij",
    )
    u = u.reshape(-1)
    v = v.reshape(-1)

    # Convert pixel coordinates to OpenGL-style camera coordinates (z = -1).
    x = (u + 0.5 - intrinsic_matrix[0, 2]) / intrinsic_matrix[0, 0]
    y = -(v + 0.5 - intrinsic_matrix[1, 2]) / intrinsic_matrix[1, 1]
    directions_cam = torch.stack((x, y, -torch.ones_like(x)), dim=-1)

    # Apply the rotation with matrix multiplication
    directions = directions_cam @ c2w[:3, :3].T
    directions = nn.functional.normalize(directions, dim=-1)

    rays_origin = c2w[:3, 3].expand(directions.shape[0], -1)
    return rays_origin, directions


# 3. Stratified sampling
def sample_points(rays_o, rays_d, near, far, num_samples, perturb=True):

    # TODO: Divide [near, far] into sampling intervals.
    # TODO: Sample a distance within each interval.
    # TODO: Calculate corresponding 3D points.

    # Return:
    # points: (B, S, 3)
    # t_vals: (B, S)
    raise NotImplementedError


# 4. Positional encoding
def positional_encoding(x, num_freqs):
    # Input:  (..., 3)
    # Output: (..., 3 * (1 + 2 * num_freqs))

    # TODO: Concatenate original coordinates with
    #       sine and cosine features at different frequencies.
    # TODO: Return unchanged input if num_freqs == 0.
    raise NotImplementedError


# 5. NeRF MLP
class NeRF(nn.Module):

    def __init__(self, pos_dim=63, dir_dim=27, width=256):
        super().__init__()

        # TODO: Construct position-processing layers.
        # TODO: Add skip connection.
        # TODO: Construct density prediction head.
        # TODO: Construct view-dependent color head.
        raise NotImplementedError

    def forward(self, pos_enc, dir_enc):
        # pos_enc: (B, S, pos_dim)
        # dir_enc: (B, S, dir_dim)

        # TODO: Predict density from position alone.
        # TODO: Predict RGB from spatial features and direction.

        # Return:
        # rgb:   (B, S, 3)
        # sigma: (B, S)
        raise NotImplementedError


# 6. Volume rendering
def volume_render(rgb, sigma, t_vals, far):
    # rgb:    (B, S, 3)
    # sigma:  (B, S)
    # t_vals: (B, S)

    # TODO: Calculate distances between samples.
    # TODO: Calculate opacity and transmittance.
    # TODO: Calculate rendering weights.
    # TODO: Accumulate RGB, including the background.
    # TODO: Calculate weighted depth.

    # Return:
    # rgb_map:   (B, 3)
    # depth_map: (B,)
    raise NotImplementedError


# Connect the individual forward pipeline steps
def render_rays(
    model,
    rays_o,
    rays_d,
    perturb=True,
    num_samples=NUM_SAMPLES,
    l_pos=L_POS,
    l_dir=L_DIR,
):

    # TODO: Sample points along rays.
    # TODO: Encode positions and viewing directions.
    # TODO: Pass encoded inputs through NeRF.
    # TODO: Perform volume rendering.

    # Return rendered RGB and depth.
    raise NotImplementedError


# 7. Training
def train(model, images, poses, K, num_steps):
    # TODO: Initialize Adam optimizer.

    # For each training iteration:
    # TODO: Choose a random training image.
    # TODO: Choose B random pixels from that image.
    # TODO: Extract ground-truth RGB values.
    # TODO: Generate corresponding rays.
    # TODO: Render predicted RGB values.
    # TODO: Calculate MSE loss.
    # TODO: Backpropagate and update model parameters.
    raise NotImplementedError


# 8. Render an entire image
def render_image(model, pose, K, H, W):
    # TODO: Generate rays for all H * W pixels.
    # TODO: Render rays in smaller chunks.
    # TODO: Disable randomized sampling and gradients.

    # Return:
    # image:     (H, W, 3)
    # depth_map: (H, W)
    raise NotImplementedError


# 9. Evaluation
def evaluate(model, images, poses, K):
    # TODO: Render held-out test views.
    # TODO: Calculate PSNR, SSIM and LPIPS.
    # TODO: Visualize predicted depth maps.
    # TODO: Render video along a novel camera trajectory.
    raise NotImplementedError


if __name__ == "__main__":
    # simple test call of generate_rays function
    # output = generate_rays(torch.tensor([[100, 100], [101, 101], [200, 200]]), torch.eye(4), torch.tensor([[500, 0, 250], [0, 500, 250], [0, 0, 1]]))
    # print(output)

    # TODO: Load dataset splits.
    # TODO: Initialize NeRF model.
    # TODO: Train model.
    # TODO: Evaluate model.
    images, poses, intrinsic_matrix = load_blender(scene="lego", split="train")
    H, W = images.shape[1:3]
    rays_o, rays_d = generate_rays(poses[0], intrinsic_matrix, H, W)
    print(rays_d)
