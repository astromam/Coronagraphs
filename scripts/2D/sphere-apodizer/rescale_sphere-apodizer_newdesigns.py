#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep  2 14:07:21 2023

@author: mndiaye
"""

"""
### Initialization
"""
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 18})

from pathlib import Path

from astropy.io import fits

#%%
"""
### Parameters
"""
nPup = 400
nPupBis = 1126 #1030 (select an even number)
kPad = 4
nPadBis = kPad*nPupBis

dSub_nPts= 1500

# save file in fits file
do_fits = 0

# save file in png file
do_png = 0

newapod_nb = 1

str_newpod = 'xpapo3'
if newapod_nb == 1:
    str_newpod = 'xpapo2'
    
random_floyd_steinberg = True    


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
### Directory
"""
fdir_pupils = Path('/Users/mndiaye/Library/CloudStorage/OneDrive-UniversitéNiceSophiaAntipolis/data/Coronagraphs/data/2D/pupils/').resolve()

fdir_sphere = fdir_pupils / 'SPHERE'
# fdir_newapod = Path('/Users/mndiaye/Library/CloudStorage/OneDrive-UniversitéNiceSophiaAntipolis/data/Coronagraphs/results/2D/dat_pyth/vlt_btw').resolve()
fdir_newapod = Path('/Users/mndiaye/scratch/data/Coronagraphs/results/2D/dat_pyth/vlt_btw_compass')

#%%
"""
### Apodizer file
"""
fname_newapod = 'vlt_btw_compass_APLC_obs=0.14_lsid=0.28_lsod=1.00_IWA=0.0_OWA=30.0_BW=0.20_nlam=03_1D_N=0400_nFPM=50.000000_rMask=2.252MaxContrastL1_tau=0.500_LSRobustness=1_gurobipy_deadactLSRcoeff_v9=05657.fits'
if newapod_nb == 1:
    fname_newapod = 'vlt_btw_compass_APLC_obs=0.14_lsid=0.28_lsod=1.00_IWA=0.0_OWA=30.0_BW=0.20_nlam=03_1D_N=0400_nFPM=50.000000_rMask=2.252MaxContrastL1_tau=0.756_LSRobustness=1_gurobipy_deadactLSRcoeff_v9=05657.fits'
    
fpath_newapod = fdir_newapod / fname_newapod

fpath_newapod_newsize = Path(str(fpath_newapod).replace(f"N={nPup:04d}", f"N={nPupBis:04d}"))


#%%
"""
### filepaths to save results
"""
fdir_apod = Path('/Users/mndiaye/Nextcloud/SPHERE_upgrade/WP_corono/specifications/1.3.2/').resolve()
# filename of the 2D apodizations (initial and binary) 
fname_apod2d_ini = str_newpod + '_initial'
fname_apod2d_bin = str_newpod + '_binary'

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
### Read file
"""
apod = fits.getdata(fpath_newapod)
nPup = np.shape(apod)[0]

apod_area = np.sum(apod)

#%%
"""
### Zero padding of the apddizer
"""
nPad = kPad*nPup
padapod = np.pad(apod, (nPad-nPup)//2)

#%%
"""
### FFT of the apodizer
"""
fftapod = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(padapod), norm="ortho"))

#%%
"""
### Zero padding
"""
padfftapod = np.pad(fftapod, (nPadBis-nPad)//2)

#%%
"""
### Rescaled apodizer
"""
scaledpadapod = np.fft.fftshift(np.fft.ifft2(np.fft.fftshift(padfftapod), norm="ortho"))
scaledpadapod = scaledpadapod.real

#%%
"""
### Cropped scaled apodizer
"""
ini = (nPadBis-nPupBis)//2
end = (nPadBis+nPupBis)//2
scaledapod = scaledpadapod[ini:end, ini:end]

normscaledapod = scaledapod* (nPupBis/nPup)
normscaledapod[normscaledapod < 0 ] = 0

apod2d_ini = np.pad(normscaledapod, (dSub_nPts-nPupBis)//2)


#%%
"""
### Floyd Steinberg algorithm  
"""


if random_floyd_steinberg:
    print('randomized floyd steinberg dithering')
    apod2d_bin_tmp = randomized_floyd_steinberg_dithering(normscaledapod, 1.0)
else:
    print('standard floyd steinberg dithering')
    apod2d_bin_tmp = floyd_steinberg(normscaledapod)

if do_fits:
    fits.writeto(fpath_newapod_newsize, apod2d_bin_tmp, overwrite=True)

#%%
"""
### Pad binary apodizer to substrate dimensions
"""
apod2d_bin = np.pad(apod2d_bin_tmp, (dSub_nPts-nPupBis)//2)

#%%
"""
### Save file
"""
if do_fits:
    fits.writeto(fpath_apod2d_ini_fits, apod2d_ini, overwrite=True)
    fits.writeto(fpath_apod2d_bin_fits, apod2d_bin, overwrite=True)
 


#%%
"""
### Display initial apodizer
"""
plt.figure(0)
plt.clf()
plt.subplot(141)
plt.imshow(apod, cmap='inferno', vmin=0, vmax=1)
plt.title('apodizer')
plt.subplot(142)
plt.imshow(padapod, cmap='inferno', vmin=0, vmax=1)
plt.title('padded apodizer')
plt.subplot(143)
plt.imshow(normscaledapod, cmap='inferno', vmin=0, vmax=1)
plt.title('scaled real')
plt.subplot(144)
plt.imshow(apod2d_bin, cmap='inferno', vmin=0, vmax=1)
plt.title('binary apod')

#%%
"""
### Final apodizer for manufacturing
"""
plt.figure(1)
plt.clf()
plt.imshow(apod2d_bin, cmap='inferno')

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

