import torch
import torch.nn as nn
import numpy as np

# This is the skeleton of our the core nerf pipeline (for now)

# Overview of how NeRF works:
#
# - Choose an image + corresponding camera postition from the dataset.
#
# - For each selected pixel we generate a ray that passes through 3d space.
#
# - We then sample points along the rays which provides us 3D points in the scene.
# -- Stratified sampling bounds the ray into a range (near, far) separates it into bins where one point is sampled uniformly each.
#
# - The NeRF MLP takes these (3D points, 2D? viewing direction) pairs and predicts (RGB color, volume density) of the sampled points.
# -- Positional encoding is used to first transform the inputs into higher dimension features (?) which makes the MLP perform better.
# -- (sharper edges and geometry it seems)
#
# - Volume rendering then acculmulates the predicted (color, density) values along each ray to calculate a single pixel color.
#
# - We compute the loss (mean squared error) by comparing the volume rendered color to the ground truth pixel.
#
# - Backpropagate the loss and update MLP weights (using optimizers such as adam in the paper).

# TODO: load and resize images
# TODO: generate camera rays + stratified sampling
# TODO: implement positional encoding
# TODO: implement NeRF MLP
# TODO: implement volume rendering 
# TODO: implement training loop
# TODO: implement evaluation (the metrics)