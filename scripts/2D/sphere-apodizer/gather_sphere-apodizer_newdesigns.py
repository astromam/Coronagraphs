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
nPupBis = 1126 #1030
kPad = 4
nPadBis = kPad*nPupBis

dSub_nPts= 1500

# save file in fits file
do_fits = 0

# save file in png file
do_png = 0


nPupAll_w = 4700
nPupAll_h = 1700


#%%
"""
### Directory
"""
fdir_apod = Path('/Users/mndiaye/Nextcloud/SPHERE_upgrade/WP_corono/specifications/1.3.1/').resolve()

#%%
"""
### filepaths to read apodizers
"""
# filename of the 2D apodizations (initial and binary) 

fname_apod2d_bin_xpapo1 = 'xpapo1_binary'
fname_apod2d_bin_xpapo2 = 'xpapo2_binary'
fname_apod2d_bin_xpapo3 = 'xpapo3_binary'

# filename in fits format
fname_apod2d_bin_xpapo1_fits = fname_apod2d_bin_xpapo1 + f'_{dSub_nPts:04d}' + '.fits'
fname_apod2d_bin_xpapo2_fits = fname_apod2d_bin_xpapo2 + f'_{dSub_nPts:04d}' + '.fits'
fname_apod2d_bin_xpapo3_fits = fname_apod2d_bin_xpapo3 + f'_{dSub_nPts:04d}' + '.fits'

# filename in png format
fname_apod2d_bin_xpapo1_png = fname_apod2d_bin_xpapo1 + f'_{dSub_nPts:04d}' +'.png'
fname_apod2d_bin_xpapo2_png = fname_apod2d_bin_xpapo2 + f'_{dSub_nPts:04d}' +'.png'
fname_apod2d_bin_xpapo3_png = fname_apod2d_bin_xpapo3 + f'_{dSub_nPts:04d}' +'.png'

# filepath for fits format
fpath_apod2d_bin_xpapo1_fits = fdir_apod / fname_apod2d_bin_xpapo1_fits
fpath_apod2d_bin_xpapo2_fits = fdir_apod / fname_apod2d_bin_xpapo2_fits
fpath_apod2d_bin_xpapo3_fits = fdir_apod / fname_apod2d_bin_xpapo3_fits

# filepath for png format
fpath_apod2d_bin_xpapo1_png = fdir_apod / fname_apod2d_bin_xpapo1_png
fpath_apod2d_bin_xpapo2_png = fdir_apod / fname_apod2d_bin_xpapo2_png
fpath_apod2d_bin_xpapo3_png = fdir_apod / fname_apod2d_bin_xpapo3_png

#%%
"""
### filepaths to save apodizers in a single file
""" 
fname_apod2d_bin_xpapo_all = 'xpapo_all_binary'

# filename in fits format
fname_apod2d_bin_xpapo_all_fits = fname_apod2d_bin_xpapo_all + f'_{dSub_nPts:04d}' + '.fits'

# filename in png format
fname_apod2d_bin_xpapo_all_png = fname_apod2d_bin_xpapo_all + f'_{dSub_nPts:04d}' +'.png'

# filepath for fits format
fpath_apod2d_bin_xpapo_all_fits = fdir_apod / fname_apod2d_bin_xpapo_all_fits

# filepath for png format
fpath_apod2d_bin_xpapo_all_png = fdir_apod / fname_apod2d_bin_xpapo_all_png



#%%
"""
### Read file
"""
apod_xpapo1 = fits.getdata(fpath_apod2d_bin_xpapo1_fits)
apod_xpapo2 = fits.getdata(fpath_apod2d_bin_xpapo2_fits)
apod_xpapo3 = fits.getdata(fpath_apod2d_bin_xpapo3_fits)


#%%
"""
### Concatenate the three apodizers
"""
apod_xpapo_all_tmp = np.zeros((dSub_nPts, 3*dSub_nPts))
apod_xpapo_all_tmp[:, 0*dSub_nPts:1*dSub_nPts] = apod_xpapo1
apod_xpapo_all_tmp[:, 1*dSub_nPts:2*dSub_nPts] = apod_xpapo2
apod_xpapo_all_tmp[:, 2*dSub_nPts:3*dSub_nPts] = apod_xpapo3



#%%
"""
### Pad binary apodizer to substrate dimensions
"""
apod_xpapo_all = np.pad(apod_xpapo_all_tmp, (nPupAll_w-3*dSub_nPts)//2)

#%%
"""
### Save file
"""
if do_fits:
    fits.writeto(fpath_apod2d_bin_xpapo_all_fits, apod_xpapo_all, overwrite=True)
 

#%%
"""
### Final apodizer for manufacturing
"""
plt.figure(1)
plt.clf()
plt.imshow(apod_xpapo_all, cmap='inferno')


#%%
"""
### Display 2d profile after binarisation and save it in png format
"""
plt.figure(12)
plt.clf()
plt.imshow(apod_xpapo_all, cmap='Greys_r')
if do_png:
    plt.savefig(fpath_apod2d_bin_xpapo_all_png)

