#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 13 09:45:21 2022

@author: mndiaye
"""

#%%
"""
### Initialization
"""
import os
import pwd
import sys

user = pwd.getpwuid(os.getuid())[0]
syst = sys.platform

import numpy as np
import pandas as pd
from pathlib import Path

import corono as coro

import matplotlib.pyplot as plt

from astropy.io import fits


#%%
"""
### Parameters
"""
# save file in fits file
do_fits = 0

# save file in png file
do_png = 0 

# parameter to center things between pixels or not 
val = 1/2

# scaling factor for tests on pupil misalignments, set to 1 for manufacturing
kfactor = 1 #500/1030
# scaling factor to crop the apodizer to the desired size, set to 1 for manufacturing
kcrop = 1 #520/728

# dimensions of the pupil in mm 
# rPup_mm = 5.15*kfactor
rPup_mm = (11.26/2.)*kfactor
dPup_mm = 2*rPup_mm

# size of the dot in mm
rDot_mm = 0.010

# number of pixels with the apodized version
rPup_nPts = int(np.round(rPup_mm/rDot_mm))
dPup_nPts = 2*rPup_nPts

# size of the apodizer substrate
rSub_mm = 7.5*kfactor*kcrop
dSub_mm = 2*rSub_mm

# number of pixels within the substrate
rSub_nPts = int(np.round(rSub_mm/rDot_mm))
dSub_nPts = 2*rSub_nPts

# number of polynomials for interpolation
nPol = 16

# type of floyd steinberg dithering algorithm
random_floyd_steinberg = True 


#%%
"""
### Directory
"""
# directory of the file provided by Lyu for original apodization
# fdir_apod = Path('/Users/mndiaye/Nextcloud/SPHERE_upgrade/WP_corono/2009_apodizers').resolve()
fdir_apod = Path('/Users/mndiaye/Nextcloud/SPHERE_upgrade/WP_corono/specifications/1.3.2/').resolve()

# filename of the xls file for the original apodization
fname_apod1d_xls = '2023-08-03_IR_Apodizer_DesignA_profile_v1.3.0_python.xls'
# filepath of the xls file for the original apodization
fpath_apod1d_xls = fdir_apod / fname_apod1d_xls

#%%
"""
### FLoyd-Steinberg algorithm function
"""
def floyd_steinberg(array):
    
    n0 = np.shape(array)[0]
    n1 = np.shape(array)[1]
    
    new_array = array*1.
    
    for j in range(n1):
        for i in range(n0):
            
            old_pixel = new_array[i, j]
            new_pixel = 0.
            if old_pixel >0.5:
                new_pixel = 1.
            new_array[i, j] = new_pixel
            quant_error = old_pixel - new_pixel
            
            if i != n0-1: 
                new_array[i + 1, j    ] += quant_error * 7. / 16.
            if i != 0 and j != n1-1:
                new_array[i - 1, j + 1] += quant_error * 3. / 16.
            if j != n1-1:    
                new_array[i    , j + 1] += quant_error * 5. / 16.
            if i != n0-1 and j != n1-1: 
                new_array[i + 1, j + 1] += quant_error * 1. / 16.
    
    return new_array

def randomize_weights(w, a):
    """
    Apply randomization to the Floyd-Steinberg weights.

    From Hu, 2016; doi:    10.1117/1.JEI.25.4.043029
    """
    # Random numbers between -1 and 1 for ÎŸ1 and ÎŸ2
    xi1, xi2 = np.random.uniform(-1, 1), np.random.uniform(-1, 1)

    ## Modulate weights
    alpha_10 = w[1, 0] * (1 + a * xi1)
    alpha_01 = w[0, 1] * (1 - a * xi1)
    alpha_n11 = w[-1, 1] * (1 + a * xi2)
    alpha_11 = w[1, 1] * (1 - a * xi2)

    # Normalize the weights
    total_alpha = alpha_10 + alpha_01 + alpha_n11 + alpha_11
    w_prime = {
        (1, 0): alpha_10 / total_alpha,
        (0, 1): alpha_01 / total_alpha,
        (-1, 1): alpha_n11 / total_alpha,
        (1, 1): alpha_11 / total_alpha
    }

    return w_prime

def randomized_floyd_steinberg_dithering(arr, a):
    """
    Apply the dithering algorithm with randomization.

    Parameters:
    arr: 2D numpy array representing the grayscale image.
    a: amount of randomization

    Returns:
    Dithered binary image.
    """
    img = arr.copy()
    rows, cols = img.shape

    # Original Floyd-Steinberg weights
    weights = {(1, 0): 7/16, (0, 1): 5/16, (-1, 1): 3/16, (1, 1): 1/16}

    for y in range(rows):
        for x in range(cols):
            g00 = img[y, x]

            mod_weights = randomize_weights(weights, a)

            # Quantize the pixel value
            new_pixel = 1 if g00 > 0.5 else 0
            img[y, x] = new_pixel
            quant_error = g00 - new_pixel

            # Propagate the quantization error using the modified weights
            for (dx, dy), w in mod_weights.items():
                new_x, new_y = x + dx, y + dy
                if 0 <= new_x < cols and 0 <= new_y < rows:
                    img[new_y, new_x] += quant_error * w

    return img

#%%
"""
### Read xls file with pandas
"""
apod1d_file = pd.read_excel(fpath_apod1d_xls)

#%%
"""
### Apod file
"""
apod1d_file.info()

apod1d_file_colname = apod1d_file.columns

dist1d_d = apod1d_file[apod1d_file_colname[0]]
ampl1d_d = np.sqrt(apod1d_file[apod1d_file_colname[1]])

dist1d_r = dist1d_d[dist1d_d >= 0]
ampl1d_r = ampl1d_d[dist1d_d >= 0]

# approximate dimension of the xls file
nDim = 2*len(dist1d_r)

# dimension of the file with the initial dimensions of the file
#nPts = int(np.round(2.*max(dist1d_r)*rPup_nPts/rPup_mm))



#%%
"""
### Filenames and paths to save files
"""
# filename of the 2D apodizations (initial and binary) 
fname_apod2d_ini = 'xpapo1_initial'
fname_apod2d_bin = 'xpapo1_binary'

# filename in fits format
fname_apod2d_ini_fits = fname_apod2d_ini + f'_{dSub_nPts:04d}' + '.fits'
fname_apod2d_bin_fits = fname_apod2d_bin + f'_{dSub_nPts:04d}' + '.fits'

# filename in png format
fname_apod2d_ini_png = fname_apod2d_ini + f'_{dSub_nPts:04d}' +'.png'
fname_apod2d_bin_png = fname_apod2d_bin + f'_{dSub_nPts:04d}' +'.png'

# filepath for fits format
fpath_apod2d_ini_fits = fdir_apod / fname_apod2d_ini_fits
fpath_apod2d_bin_fits = fdir_apod / fname_apod2d_bin_fits

# filepath for png format
fpath_apod2d_ini_png = fdir_apod / fname_apod2d_ini_png
fpath_apod2d_bin_png = fdir_apod / fname_apod2d_bin_png

#%%
"""
### Polynomial approximation of the amplitude profile
"""
z = np.polyfit(dist1d_r*kfactor, ampl1d_r, nPol)

ampl1d_poly = np.poly1d(z)


#%%
"""
### Interpolated amplitude with the computed polynomial
"""
ampl1d_r_fit = ampl1d_poly(dist1d_r) 

#%%
"""
### Conversion of the 1d radial profile into 2d profile for radius
"""
# compute array of distance in pixels and noramlized to diameter (amax =0.5)
xx,yy  = np.meshgrid(np.arange(dSub_nPts)-dSub_nPts/2+val, np.arange(dSub_nPts)-dSub_nPts/2+val)
mydist2d = np.hypot(yy,xx)/dSub_nPts

# compute array of distance in phsyical units
mydist2d_mm = mydist2d*rSub_mm/0.5

# compute physical pupil
Pupil2d = np.zeros((dSub_nPts, dSub_nPts))
Pupil2d[mydist2d_mm <= rPup_mm] = 1.


#%%
"""
### Build apodizer from polynomial function
"""
# build apodizer from polynomial function
apod2d_ini = ampl1d_poly(mydist2d_mm)
# set negative points to 0
apod2d_ini[apod2d_ini < 0.] = 0.

#%%
"""
### apply Floyd-Steinberg algorithm
"""

if random_floyd_steinberg:
    print('randomized floyd steinberg dithering')
    apod2d_bin = randomized_floyd_steinberg_dithering(apod2d_ini, 1.0)
else:
    print('standard floyd steinberg dithering')
    apod2d_bin = floyd_steinberg(apod2d_ini)

#%%
"""
### Save file
"""
if do_fits:
    fits.writeto(fpath_apod2d_ini_fits, apod2d_ini, overwrite=True)
    fits.writeto(fpath_apod2d_bin_fits, apod2d_bin, overwrite=True)
    
#%%
"""
### Display the amplitude accross diameter
"""
plt.figure(0)
plt.clf()
plt.plot(dist1d_d, ampl1d_d)
plt.title('amplitude apodizer profile')

#%%
"""
### Display the radial amplitude and its fit
"""
plt.figure(1)
plt.clf()
plt.plot(dist1d_r, ampl1d_r)
plt.plot(dist1d_r, ampl1d_r_fit, ls='--')
plt.xlabel("r")
plt.ylabel("Normalized amplitude")
plt.title('amplitude apodizer profile')

#%%
"""
### Display the difference between radial amplitude and its fit
"""
plt.figure(2)
plt.clf()
plt.plot(dist1d_r, ampl1d_r_fit-ampl1d_r)
plt.xlabel("r")
plt.ylabel("Normalized amplitude")
plt.title('absolute difference')

#%%
"""
### Display the array of radius for the full array
"""
plt.figure(3)
plt.clf()
plt.imshow(mydist2d)

#%%
"""
### Display the 2d amplitude computed from 1d profile
"""
plt.figure(4)
plt.clf()
plt.imshow(apod2d_ini, vmin=0, vmax=1, cmap='inferno')
plt.title('apodizer from profile')

#%%
"""
### Display comparison between initial 1d profile, fitted 1d profile, and 2d profile
"""
if dSub_nPts == 3600:
    plt.figure(5)
    plt.clf()
    plt.plot(dist1d_r, ampl1d_r)
    plt.plot(dist1d_r, ampl1d_r_fit, ls='--')
    plt.plot(dist1d_r+val/dSub_nPts, apod2d_ini[dSub_nPts//2, dSub_nPts//2:], ls='-.')
    plt.xlabel("r")
    plt.ylabel("Normalized amplitude")
    plt.title('amplitude apodizer profile')

#%%
"""
### Display difference between initial 1d profile with fitted 1d profile and 2d profile
"""
if dSub_nPts == 3600:
    plt.figure(6)
    plt.clf()
    plt.plot(dist1d_r, ampl1d_r_fit-ampl1d_r)
    plt.plot(dist1d_r, apod2d_ini[dSub_nPts//2, dSub_nPts//2:]-ampl1d_r)
    plt.xlabel("r")
    plt.ylabel("Normalized amplitude")
    plt.title('absolute difference')

#%%
"""
### Display 2d profile before and after binarisation
"""
plt.figure(10)
plt.clf()
plt.subplot(121)
plt.imshow(apod2d_ini, vmin=0, vmax=1, cmap='inferno')
plt.title('apodizer from profile')
plt.subplot(122)
plt.imshow(apod2d_bin, vmin=0, vmax=1, cmap='inferno')
plt.title('binarized apodizer')

#%%
"""
### Display 2d profile before binarisation and save it in png format
"""
plt.figure(11)
plt.clf()
plt.imshow(apod2d_ini, cmap='Greys_r')
if do_png:
    plt.savefig(fpath_apod2d_ini_png)

#%%
"""
### Display 2d profile after binarisation and save it in png format
"""
plt.figure(12)
plt.clf()
plt.imshow(apod2d_bin, cmap='Greys_r')
if do_png:
    plt.savefig(fpath_apod2d_bin_png)

#%%
"""
### Display Pupil2d 
"""
plt.figure(20)
plt.clf()
plt.imshow(Pupil2d, cmap='Greys_r')
plt.title('Pupil')


