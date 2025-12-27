import os 
import umetrix
import pandas as pd
import os
import math
import matplotlib.pyplot as plt
import numpy as np
from os import path
import cv2
import scipy
from skimage.measure import regionprops
import atomap.api as am
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image  
import shutil
import os
import numpy as np
from patchify import patchify
from PIL import Image
from matplotlib import pyplot as plt
from datetime import datetime
from skimage import data
from skimage import io
from skimage import exposure
from skimage.exposure import match_histograms
from scanf import scanf
from torchvision import transforms
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

from skimage import data
from skimage.metrics import adapted_rand_error, variation_of_information, contingency_table
from skimage.filters import sobel
from skimage.measure import label
from skimage.util import img_as_float
from skimage.feature import canny
from skimage.morphology import remove_small_objects
from skimage.segmentation import (
    morphological_geodesic_active_contour,
    inverse_gaussian_gradient,
    watershed,
    mark_boundaries,
)

import argparse
import logging
import os
import skimage
from collections import OrderedDict
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from utils.data_loading import BasicDataset
from unet import UNet


transforms_bf = transforms.Compose([transforms.Normalize(mean = 56.33445739746094/255, std = 31.443451524004928/255)])
transforms_adf = transforms.Compose([transforms.Normalize(mean = 50.711248491364714, std = 36.6426073323463)])

def plot_img_and_mask(img, mask):
    classes = mask.max() + 1
    fig, ax = plt.subplots(1, classes + 1)
    ax[0].set_title('Input image')
    ax[0].imshow(img, cmap='gray') # this is fine, shows image
    #below has to be modified to ensure only the 'active' masks are displayed
    for i in [1, 2]:
        print(mask)
        ax[i + 1].set_title(f'Mask (class {i + 1})')
        ax[i + 1].imshow(mask == i)
    plt.xticks([]), plt.yticks([])
    plt.show()

def predict_img_orig(net,
            full_img,
            device,
            scale_factor=0.5,
            out_threshold=0.5):
    net.eval()
    img = torch.from_numpy(BasicDataset.preprocess(None, full_img, scale_factor, is_mask=False))
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img).cpu()
        output = F.interpolate(output, (full_img.size[1], full_img.size[0]), mode='bilinear')
        if net.n_classes > 1:
            mask = output.argmax(dim=1)
        else:
            mask = torch.sigmoid(output) > out_threshold

    return mask[0].long().squeeze().numpy()

def predict_img_bf(net,
            full_img,
            device,
            scale_factor=1,
            out_threshold=0.5):
    net.eval()
    img = torch.from_numpy(BasicDataset.preprocess(None, full_img, scale_factor, is_mask=False))
    img = transforms_bf(img)
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img).cpu()
        output = F.interpolate(output, (full_img.size[1], full_img.size[0]), mode='bilinear')
        if net.n_classes > 1:
            mask = output.argmax(dim=1)
        else:
            mask = torch.sigmoid(output) > out_threshold

    return mask[0].long().squeeze().numpy()

def predict_img_adf(net,
            full_img,
            device,
            scale_factor=1,
            out_threshold=0.5):
    net.eval()
    img = torch.from_numpy(BasicDataset.preprocess(None, full_img, scale_factor, is_mask=False))
    img = transforms_adf(img)
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = net(img).cpu()
        output = F.interpolate(output, (full_img.size[1], full_img.size[0]), mode='bilinear')
        if net.n_classes > 1:
            mask = output.argmax(dim=1)
        else:
            mask = torch.sigmoid(output) > out_threshold

    return mask[0].long().squeeze().numpy()

def bytescale(data, cmin=None, cmax=None, high=255, low=0):

    if data.dtype == np.uint8:

        return data

 

    if high < low:

        raise ValueError("`high` should be larger than `low`.")

 

    if cmin is None:

        cmin = data.min()

    if cmax is None:

        cmax = data.max()

 

    cscale = cmax - cmin

    if cscale < 0:

        raise ValueError("`cmax` should be larger than `cmin`.")

    elif cscale == 0:

        cscale = 1

 

    scale = float(high - low) / cscale

    bytedata = (data * 1.0 - cmin) * scale + 0.4999

    bytedata[bytedata > high] = high

    bytedata[bytedata < 0] = 0

    return np.cast[np.uint8](bytedata) + np.cast[np.uint8](low)

def refine_atom_positions(image:np.ndarray, atom_positions:np.ndarray)->np.ndarray:

    """refine the atomic positions in the image based on atomap backend

 

    Args:

        image (np.ndarray): image  

        atom_positions (np.ndarray): atom position array

 

    Returns:

        np.ndarray: refined atom position array

    """

    sublattice = am.Sublattice(atom_positions, image)

    sublattice.find_nearest_neighbors()

    sublattice.refine_atom_positions_using_center_of_mass()

    sublattice.refine_atom_positions_using_2d_gaussian()

    return(sublattice.atom_positions)



