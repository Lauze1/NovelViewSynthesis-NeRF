from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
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
def load_blender(scene="lego", split="train"):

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
        # Transform pillow image into numpy array and normalize
        img = np.array(img.convert("RGBA"), dtype=np.float32) / 255
        # Make the background white:
        # we first multiply the original RGB color based on their opacity
        # this makes more transparent locations darker
        # then, we add white to it according to how transparent the location was
        img = img[..., :3] * img[..., 3:4] + (1.0 - img[..., 3, None])

        images.append(img)
        poses.append(frame["transform_matrix"])

    print(f"Loaded {len(images)} images.")
    print(f"Loaded {len(poses)} poses.")
    print(f"Shape of a single image: {images[0].shape}.")

    w, h = images[0].shape[0:2]

    f = w / (2 * np.tan(metadata["camera_angle_x"] / 2))  # focal length
    c_x, c_y = w / 2, h / 2  # center x, center y
    intrinsic_matrix = np.array([[f, 0, c_x], [0, f, c_y], [0, 0, 1]])

    print("Intrinsic Matrix:")
    for row in intrinsic_matrix:
        print("\t".join(f"{v:.1f}" for v in row))

    images = np.stack(images)  # shape (num_examples, 200, 200, 3)
    poses = np.stack(poses)  # shape (num_examples, 4, 4)

    # Return:
    # images: (N, H, W, 3)
    # poses:  (N, 4, 4)
    # K:      (3, 3)
    return images, poses, intrinsic_matrix


# 2. Ray generation
def generate_rays(pixels, c2w, K):
    # pixels: (B, 2), containing (u, v) pixel coordinates
    # c2w:    (4, 4)
    # K:      (3, 3)

    # TODO: Convert pixel coordinates to camera directions.
    # TODO: Transform directions into world coordinates.
    # TODO: Normalize directions and extract camera origin.

    # Return rays_o, rays_d: both (B, 3)
    raise NotImplementedError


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
    # TODO: Load dataset splits.
    # TODO: Initialize NeRF model.
    # TODO: Train model.
    # TODO: Evaluate model.
    load_blender(scene="lego", split="train")
    pass
