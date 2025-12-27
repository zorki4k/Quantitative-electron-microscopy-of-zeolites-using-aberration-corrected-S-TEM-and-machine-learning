import ase
import os
import multiprocessing 
from multiprocessing import Pool
import pickle
from datetime import datetime
from scipy.constants import pi
import math
import random
import numpy as np
import shutil
import scipy
import warnings
import time
from scipy.io import savemat
import shortuuid
import ipywidgets as widgets
import tkinter as tk
import tkinter.ttk as ttk
from joblib import Parallel, delayed
from ipywidgets import Box, HBox, VBox
from ipywidgets import Accordion, interact, interactive

from maze import Zeolite, perfect_zeolite
from ase.build import bulk, stack, attach, cut

from ase.io import write, lammpsdata
from ase import atoms

from ase.visualize import view
from ase.optimize import BFGS
from ase.calculators.emt import EMT

import numpy as np
import ase
from pathlib import Path
from scipy.constants import pi
import scipy.io as sio

import matplotlib.pyplot as plt
from ase.visualize.plot import plot_atoms


n = 700


num_cores = multiprocessing.cpu_count()

def save_multem_model_modded(filename, model, defect, *args, dz=None, rms3d={}, B={}, lx=None, ly=None, lz=None, **kwargs):
    '''Save a crystal supercell in a MULTEM-readable format

    This function loads a crystal file (in an ASE-readable format) and stores it as a MULTEM-readable format. MULTEM requires that each atom in the crystal have an RMS value (Related to the Debye-Waller factor), an occupancy, a label, and a charge. This function will append these values to each atom, where the occupancy, the label, and the chaarge is set to 1, 0, and 0, respectively. This may be ammended in the future. Regarding the RMS3D values, these are related to the temperature and should be looked up in tables. They are related to the Debye-Waller factors, and either may be proveded as keyword parameters. In addition to adding these values to the atom positions, this function also builds the header of the file to give it sensible values.

    To use the output ".mat" files from this function, please see the suggestion in the Notes section.

    Parameters
    
    ----------
    filename : str
        Path to store the MULTEM file
    model : ase.Atoms
        The model to be converted
    rms3d : dict, optional.
        Dictionary of atomic number and RMS value-pairs.
    B : dict, optional.
        Dictionary of atomic number and Debye-Waller factor value-pairs. Only used if no `rms3d` is given.
    lx, ly, lz: float, optional.
        The simulation box dimensions in Å. Defaults to the supercell dimensions.
    a, b, c : float, optional.
        The crystal unit cell vector lengths. Defaults to the supercell dimensions.
    na, nb, nc : float, optional.
        The number of unit cells in a, b, and c directions. Defaults to relative box lengths
    slices : float, optional.
        The number of slices. Should be larger or equal to the number of unit cells in the Z direction. Defaults to the supercell Z-dimension divided by `c`.

    Other Parameters
    ----------------
    args : optional positional arguments.
        specify 'gui' to output file for use with the MULTEM GUI.
    kwargs: optional keyword arguments.
        Specify order = [0, 1, 2] to adjust order of model size dimension if model cell dimensions are swapped in ASE (can happen when model is rotated).
        Specify 'a', 'b', or 'c' to set unit cell dimension of metadata
        Specify 'na', 'nb', or 'nc' to set number of unit cells in a, b, and c in metadata

    Notes
    -----
    Requires the ASE Atomic Simulation Environment Python package.

    To load the output of this function into MULTEM, use the following lines in the matlab script file:
    `input_multislice = multe_default_values(); model_name = dir('output_name.mat'); load(model_name.name);`
    `input_multislice.spec_atoms = spec_atoms;`
    `input_multislice.spec_lx = spec_lx;`
    `input_multislice.spec_ly = spec_ly;`
    `input_multislice.spec_lz = spec_lz;`
    `input_multislice.spec_dz = spec_dz;`

    Courtesy of Thomas Årholt. Changes by Emil Christiansen and Tahmid Choudhury
    '''
    
    if isinstance(model, str):
        model = ase.io.read(Path(model))

    # This function only works with full occupancy as of yet, but should be simple to implement if required.
    occ = [1]
    # This function only works with a single label as of yet, but should be simple to implement if required.
    label = [0]
    # This function only works with charge-less atoms as of yet, but should be simple to implement if required.
    charge = [0]

    print(B)
    # Calculate rms3d values from Debye-Waller factors if no rms3d values are provided
    if len(rms3d) == 0 and len(B) > 0:
        for atomic_number in B:
            print(B[atomic_number])
            rms3d[atomic_number] = np.sqrt(B[atomic_number] / (8 * pi ** 2))

    # Check that rms3D values are provided for all atom species in the model
    print(rms3d)
    for atomic_number in set(model.get_atomic_numbers()):
        if not atomic_number in rms3d: raise ValueError(
            'No rms3d value for atoms with Z={Z:.0f}'.format(Z=atomic_number))

    # The data structure to be written to the MULTEMreadable file:
    try: # the part where spec_atoms relevant data is created
        data = [[Z] + list(xyz) + [rms3d[Z]] + occ + label + charge + [Si] for Z, xyz, Si in zip(model.numbers, model.positions, defect)]
        #error lies here; [defect] reproduces entire strructure, we want just one entry
    except KeyError as e:
        print(
            'Could not build data structure for MULTEM file with atoms {model.numbers!r} at {model.positions!r}. Missing rms3D'.format(
                model=model))
        raise e

    order = kwargs.get('order', [0, 1, 2])
    if lx is None:
        lx = model.get_cell_lengths_and_angles()[order[0]]
    if ly is None:
        ly = model.get_cell_lengths_and_angles()[order[1]] # change here from lx to ly and 0 to 1
    if lz is None:
        lz = model.get_cell_lengths_and_angles()[order[2]] # change here from lx to lz and 0 to 2
    # Set sample dimensions (used in file header)
    print('Model size\n\tX: {:.2f} Å\n\tY: {:.2f} Å\n\tZ: {:.2f} Å'.format(lx, ly, lz))

    # Check sample dimensions
    x_max, y_max, z_max = np.max([atom.position for atom in model], axis=0)
    x_min, y_min, z_min = np.min([atom.position for atom in model], axis=0)
    message = []
    ok = False
    if abs(x_max-x_min) >= lx:
        message.append('Span {:.2f} Å between atoms in x-dimension exceeds model dimension {:.2f} Å.'.format(x_max-x_min, lx))
    elif abs(y_max-y_min) >= ly:
        message.append(
            'Span {:.2f} Å between atoms in y-dimension exceeds model dimension {:.2f} Å.'.format(y_max - y_min, ly))
    elif abs(z_max-z_min) >= lz:
        message.append(
            'Span {:.2f} Å between atoms in z-dimension exceeds model dimension {:.2f} Å.'.format(z_max - z_min, lz))
    else:
        message.append('Atom positions lies within simulation dimensions: OK')
        ok = True
    message = '\n'.join(message)
    if not ok:
        raise ValueError(message)
    else:
        print(message)

    # Get crystal unit cell vectors. Defaults to the sample dimensions. I don't think these are used directly in MULTEM anywhere.
    a = kwargs.get('a', lx)
    b = kwargs.get('b', ly)
    c = kwargs.get('c', lz)
    na = kwargs.get('na', lx / a)
    nb = kwargs.get('nb', ly / b)
    nc = kwargs.get('nc', lz / c)

    # Get the slice thickness
    if dz is None:
        slices = kwargs.get('slices', nc)
        dz = lz / slices
    if (abs(int(lz/dz) - lz/dz) > 1E-10):
        print('Warning: The slice thickness does not match the specimen z-size: lz/dz = {}!'.format(lz / dz))

    filename = Path(filename)
    # Get the output type
    if 'gui' not in args:  # Build a dictionary to save to the ".mat" file:
        matlabdict = {
            "spec_atoms": data,
            "spec_lx": lx,
            "spec_ly": ly,
            "spec_lz": lz,
            "spec_dz": dz,  # Preferably some fraction of the unit cell, or just a small distance
            "a": a,
            "b": b,
            "c": c,
            "na": na,
            "nb": nb,
            "nc": nc
        }
        sio.savemat(filename.with_suffix('.mat'), matlabdict)

    else:
        header = [[lx] + [ly] + [dz] + 5 * [0]]
        total = np.array(header + data)
        np.savetxt(filename.with_suffix('.txt'), total, fmt='%.8f', newline="\n", delimiter=" ")


vectdict = {}
vectmap = []
vectmap_init = []
defect_list = []
pentasil_zeolites = []
pentasil_defects = []

pentasil_zeolites = []
pentasil_intergrowth = []


def pentasil_maker(zeolite_list):
    xcell = random.randint(20, 35)
    ycell = random.randint(5, 7)
    zcell = random.randint(15, 30)
    final_zeolite = []
    boolean_defect = []
    final_zeolite_list = []
    vals = {8:0.085002746476183, 13:0.1006, 14:0.079298461270081}
            
    vectmap = np.random.randint(0,2,xcell)
    print(vectmap)
    vectdict['vectmap'] = vectmap

    zeolite_list = []
    boolean_defect = []
    intergrowth_master = []
    final_zeolite = []
    zeodict = {}

    intergrowth_coordinates = []
    
    mistilt_x_val = round(np.random.normal(np.mean([0, 0]), 0.1), 2)
    mistilt_z_val = round(np.random.normal(np.mean([0, 0]), 0.1), 2)
    mistilt_y_val = round(np.random.normal(np.mean([0, 0]), 0.1), 2)

    vectdict['vectmap'][0] = 1
    

    for count, w in enumerate(vectdict['vectmap']): #vectmap
        if count != len(vectdict['vectmap']) - 1:
            if w == 0: 
                if vectdict['vectmap'][count+1] == vectdict['vectmap'][count]:
                    name = 'zeolite_%s' % count
                    zeo_top = ase.io.read('/home/spet5347/Downloads/MEL_top_4.xyz')
                    zeo_top.set_positions(zeo_top.get_positions() - np.array([40.540001,0,4.555885]))
                    zeo_top.set_cell([8.602589, 39.007587+2-0.468, 25.907215+2-0.989])
                    final_zeolite_top = zeo_top.repeat((1, ycell, zcell))
                    final_zeolite_top.rotate((0, 1, 0), 'z', rotate_cell=True)
                    final_zeolite_top.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                    final_zeolite_top.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                    final_zeolite_top.rotate(mistilt_z_val, 'z', rotate_cell='True') 
                    zeolite_list.append(final_zeolite_top)


                    name = 'zeolite_%s' % count
                    zeo_bottom = ase.io.read('/home/spet5347/Downloads/MEL_bottom_4.xyz')
                    zeo_bottom.set_positions(zeo_bottom.get_positions() - np.array([30.405001-2+0.468,0,4.555885]))
                    zeo_bottom.set_cell([8.602586+2-0.467+1.532, 39.007587+2-0.468, 25.907215+2-0.989])
                    final_zeolite_bottom = zeo_bottom.repeat((1, ycell, zcell))
                    final_zeolite_bottom.rotate((0, 1, 0), 'z', rotate_cell=True)
                    final_zeolite_bottom.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                    final_zeolite_bottom.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                    final_zeolite_bottom.rotate(mistilt_z_val, 'z', rotate_cell='True')
                    zeolite_list.append(final_zeolite_bottom)
                elif vectdict['vectmap'][count+1] != vectdict['vectmap'][count]:
                    name = 'zeolite_%s' % count
                    zeo_top = ase.io.read('/home/spet5347/Downloads/MEL_top_4.xyz')
                    zeo_top.set_positions(zeo_top.get_positions() - np.array([40.540001,0,4.555885]))
                    zeo_top.set_cell([8.602589, 39.007587+2-0.468, 25.907215+2-0.989])
                    final_zeolite_top = zeo_top.repeat((1, ycell, zcell))
                    final_zeolite_top.rotate((0, 1, 0), 'z', rotate_cell=True)
                    final_zeolite_top.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                    final_zeolite_top.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                    final_zeolite_top.rotate(mistilt_z_val, 'z', rotate_cell='True') 
                    zeolite_list.append(final_zeolite_top)


                    name = 'zeolite_%s' % count
                    zeo_bottom = ase.io.read('/home/spet5347/Downloads/MEL_bottom_4.xyz')
                    zeo_bottom.set_positions(zeo_bottom.get_positions() - np.array([30.405001-2+0.468,0,4.555885]))
                    zeo_bottom.set_cell([8.602586+2-0.467+1.532-0.232, 39.007587+2-0.468, 25.907215+2-0.989])
                    final_zeolite_bottom = zeo_bottom.repeat((1, ycell, zcell))
                    final_zeolite_bottom.rotate((0, 1, 0), 'z', rotate_cell=True)
                    final_zeolite_bottom.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                    final_zeolite_bottom.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                    final_zeolite_bottom.rotate(mistilt_z_val, 'z', rotate_cell='True')
                    zeolite_list.append(final_zeolite_bottom)
            elif w == 1: 
                if vectdict['vectmap'][count+1] == vectdict['vectmap'][count]:
                    name = 'zeolite_%s' % count
                    zeo_top = ase.io.read('/home/spet5347/Downloads/MFI_top_4.xyz')
                    zeo_top.set_positions(zeo_top.get_positions() - np.array([40.001198,14.803501,1.880621])) ##slight change in z
                    zeo_top.set_cell([8.903889,37.94828+2-0.472,26.45879-0.175])
                    final_zeolite_top = zeo_top.repeat((1, ycell, zcell))
                    final_zeolite_top.rotate((0, 1, 0), 'z', rotate_cell=True)
                    final_zeolite_top.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                    final_zeolite_top.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                    final_zeolite_top.rotate(mistilt_z_val, 'z', rotate_cell='True')
                    zeolite_list.append(final_zeolite_top)                

                    name = 'zeolite_%s' % count
                    zeo_bottom = ase.io.read('/home/spet5347/Downloads/MFI_bottom_4.xyz')
                    zeo_bottom.set_positions(zeo_bottom.get_positions() - np.array([29.9562-1.14071,14.803501, 1.9713-0.2388+0.148]))
                    zeo_bottom.set_cell([8.90388+1.499+1.603-0.835+0.075-0.061,37.94828+2-0.472, 26.45879-0.175])
                    final_zeolite_bottom = zeo_bottom.repeat((1, ycell, zcell))
                    final_zeolite_bottom.rotate((0, 1, 0), 'z', rotate_cell=True)
                    final_zeolite_bottom.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                    final_zeolite_bottom.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                    final_zeolite_bottom.rotate(mistilt_z_val, 'z', rotate_cell='True')
                    zeolite_list.append(final_zeolite_bottom)
                elif vectdict['vectmap'][count+1] != vectdict['vectmap'][count]:
                    name = 'zeolite_%s' % count
                    zeo_top = ase.io.read('//home/spet5347/Downloads/MFI_top_4.xyz')
                    zeo_top.set_positions(zeo_top.get_positions() - np.array([40.001198,14.803501,1.880621])) ##slight change in z
                    zeo_top.set_cell([8.903889,37.94828+2-0.472,26.45879-0.175])
                    final_zeolite_top = zeo_top.repeat((1, ycell, zcell))
                    final_zeolite_top.rotate((0, 1, 0), 'z', rotate_cell=True)
                    final_zeolite_top.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                    final_zeolite_top.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                    final_zeolite_top.rotate(mistilt_z_val, 'z', rotate_cell='True')
                    zeolite_list.append(final_zeolite_top)                

                    name = 'zeolite_%s' % count
                    zeo_bottom = ase.io.read('/home/spet5347/Downloads/MFI_bottom_4.xyz')
                    zeo_bottom.set_positions(zeo_bottom.get_positions() - np.array([29.9562-1.14071,14.803501, 1.9713-0.2388+0.148]))
                    zeo_bottom.set_cell([8.90388+1.499+1.603-0.835+0.075-0.061+0.23125-0.028+0.0285,37.94828+2-0.472, 26.45879-0.175])
                    final_zeolite_bottom = zeo_bottom.repeat((1, ycell, zcell))
                    final_zeolite_bottom.rotate((0, 1, 0), 'z', rotate_cell=True)
                    final_zeolite_bottom.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                    final_zeolite_bottom.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                    final_zeolite_bottom.rotate(mistilt_z_val, 'z', rotate_cell='True')
                    zeolite_list.append(final_zeolite_bottom)
        else:
            if w == 0:
                name = 'zeolite_%s' % count
                zeo_top = ase.io.read('/home/spet5347/Downloads/MEL_top_4.xyz')
                zeo_top.set_positions(zeo_top.get_positions() - np.array([40.540001,0,4.555885]))
                zeo_top.set_cell([8.602589, 39.007587+2-0.468, 25.907215+2-0.989])
                final_zeolite_top = zeo_top.repeat((1, ycell, zcell))
                final_zeolite_top.rotate((0, 1, 0), 'z', rotate_cell=True)
                final_zeolite_top.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                final_zeolite_top.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                final_zeolite_top.rotate(mistilt_z_val, 'z', rotate_cell='True') 
                zeolite_list.append(final_zeolite_top)


                name = 'zeolite_%s' % count
                zeo_bottom = ase.io.read('/home/spet5347/Downloads/MEL_bottom_4.xyz')
                zeo_bottom.set_positions(zeo_bottom.get_positions() - np.array([30.405001-2+0.468,0,4.555885]))
                zeo_bottom.set_cell([8.602586+2-0.467+1.532, 39.007587+2-0.468, 25.907215+2-0.989])
                final_zeolite_bottom = zeo_bottom.repeat((1, ycell, zcell))
                final_zeolite_bottom.rotate((0, 1, 0), 'z', rotate_cell=True)
                final_zeolite_bottom.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                final_zeolite_bottom.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                final_zeolite_bottom.rotate(mistilt_z_val, 'z', rotate_cell='True')
                zeolite_list.append(final_zeolite_bottom)
            elif w == 1:
                name = 'zeolite_%s' % count
                zeo_top = ase.io.read('/home/spet5347/Downloads/MFI_top_4.xyz')
                zeo_top.set_positions(zeo_top.get_positions() - np.array([40.001198,14.803501,1.880621])) ##slight change in z
                zeo_top.set_cell([8.903889,37.94828+2-0.472,26.45879-0.175])
                final_zeolite_top = zeo_top.repeat((1, ycell, zcell))
                final_zeolite_top.rotate((0, 1, 0), 'z', rotate_cell=True)
                final_zeolite_top.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                final_zeolite_top.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                final_zeolite_top.rotate(mistilt_z_val, 'z', rotate_cell='True')
                zeolite_list.append(final_zeolite_top)                

                name = 'zeolite_%s' % count
                zeo_bottom = ase.io.read('/home/spet5347/Downloads/MFI_bottom_4.xyz')
                zeo_bottom.set_positions(zeo_bottom.get_positions() - np.array([29.9562-1.14071,14.803501, 1.9713-0.2388+0.148]))
                zeo_bottom.set_cell([8.90388+1.499+1.603-0.835+0.075-0.061,37.94828+2-0.472, 26.45879-0.175])
                final_zeolite_bottom = zeo_bottom.repeat((1, ycell, zcell))
                final_zeolite_bottom.rotate((0, 1, 0), 'z', rotate_cell=True)
                final_zeolite_bottom.rotate(mistilt_y_val, 'y', rotate_cell='True') 
                final_zeolite_bottom.rotate(mistilt_x_val, 'x', rotate_cell='True') 
                final_zeolite_bottom.rotate(mistilt_z_val, 'z', rotate_cell='True')
                zeolite_list.append(final_zeolite_bottom)



    species = []
    intergrowth = []
    res = []


    for count, i in enumerate(zeolite_list):
        if count == 0:
            length = len(i)
            for j in i:
                if j.symbol != 'O' and vectmap[int(count/2)] == 0:
                    boolean_defect.append(np.ones(1)) 
                elif j.symbol != 'O' and vectmap[int(count/2)] != 0:
                    boolean_defect.append(np.zeros(1))
                elif j.symbol == 'O':
                    boolean_defect.append(np.zeros(1))
            else: 
                continue
        elif count == 1:
            intergrowth_1 = stack(zeolite_list[0],i, fix=0, axis =0, maxstrain = None)
            length = len(i)
            for j in intergrowth_1[-length:]:
                if j.symbol != 'O' and vectmap[int((count-1)/2)] == 0:
                    boolean_defect.append(np.ones(1)) 
                    #np.concatenate(boolean_defect, axis =0)
                elif j.symbol != 'O' and vectmap[int((count-1)/2)] != 0:
                    boolean_defect.append(np.zeros(1)) 
                    #np.concatenate(boolean_defect, axis =0)
                elif j.symbol == 'O':
                    boolean_defect.append(np.zeros(1))
            intergrowth_master.append(intergrowth_1)
            print(intergrowth_master[0], len(intergrowth_master))
        elif count > 1 and count < len(zeolite_list):
            length = len(i)
            intergrowth_2 = stack(intergrowth_master[0],i, fix=0, axis = 0, maxstrain=None)
            for j in intergrowth_2[-length:]:                   
                if j.symbol != 'O' and count % 2 == 0:
                    if vectmap[int(count/2)] == 0:
                        boolean_defect.append(np.ones(1)) 
                        #np.concatenate(boolean_defect, axis =0)
                    else:
                        boolean_defect.append(np.zeros(1)) 
                        #np.concatenate(boolean_defect, axis =0)
                elif j.symbol != 'O' and count % 2 == 1:
                    if vectmap[int((count-1)/2)] == 0:
                        boolean_defect.append(np.ones(1)) 
                        #np.concatenate(boolean_defect, axis =0)
                    else:
                        boolean_defect.append(np.zeros(1)) 
                        #np.concatenate(boolean_defect, axis =0)
                elif j.symbol == 'O':
                    boolean_defect.append(np.zeros(1))
            intergrowth_master.append(intergrowth_2)
            del intergrowth_master[0]

    boolean_defect_concatenated = np.concatenate(boolean_defect, axis =0)


    arr = [[1, 0, 0], 
    [0, 1, 0],        
    [0, 0, 1]]

    
    penultimate_zeolite = ase.build.make_supercell(intergrowth_master[0], arr)
    final_zeolite = penultimate_zeolite.repeat((1, 1, 1))


    x_max, y_max, z_max = np.max([atom.position for atom in final_zeolite], axis=0)
    x_min, y_min, z_min = np.min([atom.position for atom in final_zeolite], axis=0)


    lx_v = math.ceil(abs(x_max-x_min))
    ly_v = math.ceil(abs(y_max-y_min))
    lz_v = math.ceil(abs(z_max-z_min))


    pentasil_zeolites.append(final_zeolite)
    pentasil_defects.append(boolean_defect_concatenated)
    id = shortuuid.uuid()[:5]
    save_multem_model_modded('pentasil_%d_%d_%d_%s.mat' % (lx_v, ly_v, lz_v, id),
                                  final_zeolite,
                           boolean_defect_concatenated,
                           lx = lx_v,
                           ly = ly_v,
                           lz = lz_v, B=vals)
    shutil.move('/data/oums-mats-zeolite-ml/spet5347/ZeoPy_foundry/pentasil/fix_mfi/pentasil_%d_%d_%d_%s.mat' % (lx_v, ly_v, lz_v,  id),
             '/data/oums-mats-zeolite-ml/spet5347/ZeoPy_foundry/pentasil/fix_mfi/mat/pentasil_%d_%d_%d_%s.mat' % 
                     (lx_v, ly_v, lz_v, id))

    
    return pentasil_zeolites, pentasil_defects

print(num_cores, "available CPUs")

if __name__ == "__main__":
    zeolite_list = []
    print(num_cores)
    print(n)
    
    Parallel(n_jobs=num_cores)(delayed(pentasil_maker)(i) for i in range(n))


print('complete')
