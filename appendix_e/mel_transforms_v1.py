#imports

import os 
import torch
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from os import path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image  
import shutil
import os
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from datetime import datetime
import math
import sys
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import sklearn.metrics as metrics
import torchvision.transforms.functional as F
import imageio
import os
import random
import time
import shutil
import imgaug as ia
import imgaug.augmenters as iaa
from imgaug.augmentables.segmaps import SegmentationMapsOnImage
import torchvision.transforms as v2
from torchvision import transforms
from numpy import save

def rotatedRectWithMaxArea(w, h, angle):
    if w <= 0 or h <= 0:
        return 0, 0

    width_is_longer = w >= h
    side_long, side_short = (w, h) if width_is_longer else (h, w)

    # since the solutions for angle, -angle and 180-angle are all the same,
    # if suffices to look at the first quadrant and the absolute values of sin,cos:
    sin_a, cos_a = abs(math.sin(angle)), abs(math.cos(angle))
    if side_short <= 2.*sin_a*cos_a*side_long or abs(sin_a-cos_a) < 1e-10:
        # half constrained case: two crop corners touch the longer side,
        #   the other two corners are on the mid-line parallel to the longer line
        x = 0.5*side_short
        wr, hr = (x/sin_a,x/cos_a) if width_is_longer else (x/cos_a,x/sin_a)
    else:
        # fully constrained case: crop touches all 4 sides
        cos_2a = cos_a*cos_a - sin_a*sin_a
        wr, hr = (w*cos_a - h*sin_a)/cos_2a, (h*cos_a - w*sin_a)/cos_2a
    

    return wr, hr


data_path = "/data/oums-mats-zeolite-ml/spet5347/stem_sims_v2/batch_mel/combined/"
data_handle = "_mask"
files = os.listdir(data_path)

files = sorted(files, key=len, reverse=True)  

for count, file in enumerate(files[:100000]):
    if data_handle in file:
        d = imageio.v2.imread(data_path + file.split(data_handle)[0]+file.split(data_handle)[1])
        l = imageio.v2.imread(data_path+file)
        image = d
        mask = l
        image_np = np.array(image)
        mask_np = np.array(mask)               
        segmap = mask_np
        segmap = SegmentationMapsOnImage(segmap, shape=image_np.shape)
        image_aug = image_np
        segmap_aug = segmap

        if random.uniform(0, 1) <= 0.4:
            seq_mb = iaa.OneOf([iaa.MotionBlur(k=15), iaa.AverageBlur(k=(3, 11)), iaa.MedianBlur(k=(3, 11))])
            image_aug, segmap_aug = seq_mb(image=image_aug, segmentation_maps=segmap_aug)

        if random.uniform(0, 1) <= 0.5:
            seq_inv = iaa.Invert(1.0)
            image_aug, segmap_aug = seq_inv(image=image_aug, segmentation_maps=segmap_aug)
        
        angle = random.randint(-180, 180)
        
        if random.uniform(0, 1) <= 0.95:
            if random.uniform(0, 1) <= 0.2:
                crop_pad = iaa.Crop(px=(0, 75), keep_size=True, sample_independently=False)
                image_aug, segmap_aug = crop_pad(image = image_aug, segmentation_maps = segmap_aug)
            else:
                seq_rot = iaa.Rotate(angle)
                w, h = rotatedRectWithMaxArea(256,256,math.radians(angle))  
                image_aug, segmap_aug = seq_rot(image=image_aug, segmentation_maps=segmap_aug)
                seq_crop = iaa.KeepSizeByResize(iaa.CropToFixedSize(width=w, height=h, position='center'))
                image_aug, segmap_aug = seq_crop(image=image_aug, segmentation_maps=segmap_aug)


        if random.uniform(0, 1) <= 0.8:
            seq_flip_ud = iaa.Flipud(1.0)
            image_aug, segmap_aug = seq_flip_ud(image=image_aug, segmentation_maps=segmap_aug)

        if random.uniform(0, 1) <= 0.8:
            seq_flip_lr = iaa.Fliplr(1.0)
            image_aug, segmap_aug = seq_flip_lr(image=image_aug, segmentation_maps=segmap_aug)
            
        if random.uniform(0, 1) <= 0.95:
            #seq_inv = iaa.blur.GaussianBlur(sigma=5)
            seq_gauss = iaa.AdditiveGaussianNoise(scale=(0, 0.1*255))
            image_aug, segmap_aug = seq_gauss(image=image_aug, segmentation_maps=segmap_aug)

        segmap_aug = segmap_aug.get_arr()    
        final_image = image_aug
        final_mask = segmap_aug
  
        
        imageio.v2.imwrite("/data/oums-mats-zeolite-ml/spet5347/ZeoSegNN_v11_stem/master_folders/imgs/image_mel_%s.png" % count, final_image)
        
        imageio.v2.imwrite("/data/oums-mats-zeolite-ml/spet5347/ZeoSegNN_v11_stem/master_folders/masks/image_mel_%s_mask.png" % count, final_mask)

