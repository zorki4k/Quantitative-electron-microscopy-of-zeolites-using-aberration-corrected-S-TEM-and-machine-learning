import abtem
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import torch
import math
import scipy.spatial as spatial
import json
from skimage.transform import resize
import atomai as aoi
from scipy.spatial import cKDTree
from scipy.signal import convolve2d as conv2
from patchify import patchify
from copy import deepcopy as dc
import matplotlib.gridspec as gridspec
import shutil
import glob
from skimage import color

import time
import random

from PIL import Image
import imutils
from scipy import ndimage
from skimage.draw import polygon
from skimage import color
from skimage import draw
import multiprocessing 
from multiprocessing import Pool
import cv2
from skimage.filters import threshold_minimum, roberts, prewitt, threshold_otsu, unsharp_mask
from skimage.measure import label, regionprops
from skimage.morphology import opening, square, closing

from PIL import Image

import imutils
from shapely.geometry import Polygon, MultiPolygon, mapping, shape

from scipy import ndimage
from scipy import interpolate
from matplotlib.colors import LogNorm
import matplotlib.patches as patches
from matplotlib.patches import Rectangle

import skimage.draw

from scipy import stats

from abtem import from_zarr

def make_image_square(image_2d):
    if not image_2d.ndim == 2:
        raise AssertionError("image must be 2D")

    d1,d2 = image_2d.shape
    if d1>d2:
        square_image = image_2d[:d2, :d2]
    else:
        square_image = image_2d[:d1, :d1]

    return square_image

def normalize(data):
    return (data - np.min(data))/np.ptp(data)

def rotate_points(origin, points, angle, limits = [0,512]):  # ARRAY OF POINTS
    ox, oy = origin
    points = points[:,:2]
    lowerlimit, upperlimit = limits[0], limits[1]

    rotated = np.zeros((points.shape[0], points.shape[1]))
    for ii in range(points.shape[0]):
        x, y = points[ii]
        qx = ox + np.cos(np.deg2rad(angle)) * (x - ox) + np.sin(np.deg2rad(angle)) * (y - oy)
        qy = oy + -np.sin(np.deg2rad(angle)) * (x - ox) + np.cos(np.deg2rad(angle)) * (y - oy)

        if (qx < lowerlimit) or (qy < lowerlimit) or (qx > upperlimit) or (qy > upperlimit):
            pass
        else:
            rotated[ii] = qx,qy

    return rotated

def crop_center(img,cropx,cropy):
    y,x = img.shape
    startx = x//2-(cropx//2)
    starty = y//2-(cropy//2)
    return img[starty:starty+cropy,startx:startx+cropx]


zarr_list = ['/data/oums-mats-zeolite-ml/spet5347/stem_sims_v2/zarr_files/mel/mel_5.zarr',
       '/data/oums-mats-zeolite-ml/spet5347/stem_sims_v2/zarr_files/mel/mel_6.zarr',
       '/data/oums-mats-zeolite-ml/spet5347/stem_sims_v2/zarr_files/mel/mel_7.zarr',]

num_cores = multiprocessing.cpu_count()
n = 2500

def mel_adf_maker(count_image, i):
    choice = random.choice(zarr_list)
    flexible_measurement = from_zarr(choice)
    print(choice)
    laadf_measurement = flexible_measurement.integrate_radial(47, 156.5)


    measurements = laadf_measurement

    pxsize_ang = np.random.uniform(low=0.2, high=0.4, size=None) 
    gaussian_filter = np.random.normal(0.6, 0.1)
    sigma = 0.78
    mu = np.log(1.5e4) - sigma**2/2
    poisson_dose = np.random.lognormal(mu, sigma)
    interpolated_measurements_bad = measurements.interpolate(pxsize_ang)
    tiled_measurements_bad = interpolated_measurements_bad.gaussian_filter(gaussian_filter)
    filtered_measurements_bad     = tiled_measurements_bad.poisson_noise(dose_per_area=poisson_dose)
    noisy_measurements_bad        = filtered_measurements_bad

    BAD_laadf = noisy_measurements_bad.array



    interpolated_measurements_good = measurements.interpolate(pxsize_ang)
    tiled_measurements_good = interpolated_measurements_good.gaussian_filter(0.3)
    filtered_measurements_good     = tiled_measurements_good.poisson_noise(dose_per_area=1e19)
    noisy_measurements_good        = filtered_measurements_good

    GOOD_laadf = noisy_measurements_good.array
   


    xtile = random.randint(15, 30)
    ytile = xtile

    image_sim_bad = BAD_laadf
    image_sim_good = GOOD_laadf

    enlarged_bad = np.tile(image_sim_bad, (xtile,ytile))                   # tile it
    training_image_large_bad = normalize(make_image_square(enlarged_bad))   # 1) Make it square and 2) normalize it [0,1]
    enlarged_good = np.tile(image_sim_good, (xtile,ytile))                   # tile it
    training_image_large_good = normalize(make_image_square(enlarged_good))  # 1) Make it square and 2) normalize it [0,1]


    threshold = 0.75  # Adjust as needed. Create multiple thresholds if desire to start with more than one atom type
                    # but note that we will do augmentation steps later and this is where multiple atomic classes can enter the workflow if needed

    training_label_large = np.copy(training_image_large_good)

    training_label_large[np.where(training_label_large >= threshold)] = 1
    training_label_large[np.where(training_label_large <  threshold)] = 0


    labels_, nlabels = ndimage.label(training_label_large)
    coords_ = np.asarray(ndimage.center_of_mass(training_label_large, labels_, np.arange(nlabels) + 1))


    coords = np.concatenate( (coords_, np.zeros(len(coords_)).reshape(-1,1)), axis=1)


    edge_removal    = 10
    atom_size       = 3 
    gaussian_size   = 3

    training_image_r = []
    training_mask_r  = []
    coords_r         = []

    base_img = np.copy(training_image_large_bad)   # Now use the "bad" (more realistic) image
    base_mask = np.copy(training_label_large)
    classes  = coords[:,2]

    num_classes     = len(np.unique(classes))

    origin  = tuple(np.array(base_img.shape[1::-1]) / 2)

    training_image_r.append(base_img)

    new_coords = aoi.utils.remove_edge_coord(coords, (base_img.shape[0], base_img.shape[1]), edge_removal)  # filter edge coords


    coords_r.append(new_coords)

    if num_classes > 1:
        training_mask_r.append(aoi.utils.create_multiclass_lattice_mask(base_img, new_coords[:, :2], rmask=atom_size, scale = gaussian_size))
    else:
        training_mask_r.append(aoi.utils.create_lattice_mask(base_img, new_coords[:,:2], rmask=atom_size, scale = gaussian_size))

    training_image_r = np.asarray(training_image_r)
    training_mask_r  = np.asarray(training_mask_r)

    px_crop = random.randrange(50,100)

    final_mask  = crop_center(training_mask_r[0], training_mask_r[0].shape[0] - px_crop, training_mask_r[0].shape[1] - px_crop)
    final_img = crop_center(training_image_r[0], training_image_r[0].shape[0] - px_crop, training_image_r[0].shape[1] - px_crop)

    final_mask = np.asarray(final_mask*255).astype(np.uint8)
    final_img = np.asarray(final_img*255).astype(np.uint8)

    patches_image = patchify(final_img, (256, 256), step=128)
    patches_mask = patchify(final_mask, (256, 256), step=128)

    for count_i, i in enumerate(range(patches_image.shape[0])):
        for count_j, j in enumerate(range(patches_image.shape[1])):
            patch = patches_image[i, j]
            patch = Image.fromarray(patch)
            patch.save("batchmel_%d_%d_%d.png" % (count_image, count_i, count_j))
            shutil.move("batchmel_%d_%d_%d.png" % (count_image, count_i, count_j),
            "/data/oums-mats-zeolite-ml/spet5347/stem_sims_v2/batch_mel/combined/batchmel_%d_%d_%d.png" % (count_image, count_i, count_j))
    
    for count_i, i in enumerate(range(patches_mask.shape[0])):
        for count_j, j in enumerate(range(patches_mask.shape[1])):
            mel_ch = patches_mask[i, j]
            mfi_ch = mel_ch[:, :]*0
            dummy_ch = mfi_ch
            patch = np.stack((mfi_ch, mel_ch, dummy_ch), axis=-1)
            patch = Image.fromarray(patch)           
            patch.save("batchmel_%d_%d_%d_mask.png" % (count_image, count_i, count_j))
            shutil.move("batchmel_%d_%d_%d_mask.png" % (count_image, count_i, count_j),
            "/data/oums-mats-zeolite-ml/spet5347/stem_sims_v2/batch_mel/combined/batchmel_%d_%d_%d_mask.png" % (count_image, count_i, count_j))
    



if __name__ == '__main__':
    Parallel(n_jobs=num_cores)(delayed(mel_adf_maker)(count_image, i) for count_image, i in enumerate(range(n)))
