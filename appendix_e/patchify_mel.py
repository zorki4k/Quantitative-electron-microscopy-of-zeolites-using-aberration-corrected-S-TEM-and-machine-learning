import os 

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
from patchify import patchify
from PIL import Image
from matplotlib import pyplot as plt
from datetime import datetime


files_training_original = [f for f in os.listdir("/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mel/matlab2")]

files_training_original.sort(key=len)



for count_image, f in enumerate(files_training_original[:int(len(files_training_original)*1)]):
    print("f is ", f)
    image = Image.open(os.path.join("/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mel/matlab2", f))
    image = np.asarray(image)
    patches_initial = patchify(image, (256, 256), step=128) 
    for count_i, i in enumerate(range(patches_initial.shape[0])):
        for count_j, j in enumerate(range(patches_initial.shape[1])):
            patch = patches_initial[i, j]
            patch = Image.fromarray(patch)
            patch.save("batchmel_%d_%d_%d.png" % (count_image, count_i, count_j))
            shutil.move("batchmel_%d_%d_%d.png" % (count_image, count_i, count_j),
            "/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mel/combined_new/batchmel_%d_%d_%d.png" % (count_image, count_i, count_j))
 
files_training_mask = [f for f in os.listdir("/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mel/matlab_masks")]
                                

files_training_mask.sort(key=len)


for count_image, f in enumerate(files_training_mask[:int(len(files_training_mask)*1)]):
    print("f is ", f)
    image = Image.open(os.path.join("/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mel/matlab_masks", f))
    image = np.asarray(image)
    patches_initial = patchify(image, (256, 256
                                      ), step=128) 
    for count_i, i in enumerate(range(patches_initial.shape[0])):
        for count_j, j in enumerate(range(patches_initial.shape[1])):
            mel_ch = patches_initial[i, j]
            mfi_ch = mel_ch[:, :]*0
            dummy_ch = mfi_ch
            patch = np.stack((mfi_ch, mel_ch, dummy_ch), axis=-1)
            patch = Image.fromarray(patch)           
            patch.save("batchmel_%d_%d_%d_mask.png" % (count_image, count_i, count_j))
            shutil.move("batchmel_%d_%d_%d_mask.png" % (count_image, count_i, count_j),
            "/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mel/combined_new/batchmel_%d_%d_%d_mask.png" % (count_image, count_i, count_j))
