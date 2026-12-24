#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr 30 14:10:20 2018

Author: Mamadou N'Diaye <mamadou.ndiaye@oca.eu> (https://github.com/astromam)

License: MIT license

"""
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16})
#import pylab as plt
from pathlib import Path

import os
from matplotlib import cm
from astropy.io import fits
import corono as coro

import sys
import pwd

user = pwd.getpwuid(os.getuid())[0]
syst = sys.platform

from scipy.ndimage import rotate


#%% parameters
"""
### Parameters
"""
plt.close('all')

test_gurobi = False
if True:
    # Telescope name
    corono_name  = 'APLC' # 'SP' or 'APLC'
    pupil_name   = 'vlt_btw_compass' #'vlt_btw' # 'vlt' or 'sbr' or 'lvr'
    problem_name = 'MaxContrastL1' # 'MaxTau' # ,  'MaxContrastLinf' # #'MaxTau' #  
    solver       = 'gurobipy' # 'stdgrb' #  'gurobipy', 'scipy.linprog'
    
    MinIsland   = False
    FirstDerGlobalLim = 1.
    
    #nPup = corono0.params['nPup']
    red_factor = 1.0 # 0.99
    nPup0 = 400 # 506
    nExt = 50 # 50 #int(0.05*nPup0)
    nPup = nPup0 + nExt
    nFPM = 50
    Fmax2d = 75 # 
    nImg2d = 750 # 
    
    LS_OD = 1.0 # 0.96
    nPupLS = int(LS_OD*nPup0)
    
    # mask radius in lam0/D unit
    # rMask = 1.766 # ALC1 at 1.593um (145mas) 
    rMask0 = 2.252 # ALC2 at 1.593um (185mas)
    # rMask0 = 2.133 # ALC3 at 2.182µm (240mas diameter)
    rMask = rMask0*1.# 1.766
    
    # dark zone bounds (inner and outer edges) in lam0/D unit
    rho0 =  0.0
    rho1 = 30.0
    
    # contrast in the dark region
    cDarkHole = 8.0
    
    # tau (integrated Pupil transmission)
    tau   = 0.500 #0.756 # 0.500 # 0.700 #  0.756/0.954 
    
    # CtrBtwnPix2

    CtrBtwnPix  = True
    CtrBtwnPix2 = True
    Pupil2dSym  = False # set it True only for optimization
    LSRobustness = True

    # Shift Pupil
    test_shift_Pupil = False
    shift_Pupil_tot0 = 0.01*nPup0 #(np.sqrt(2.)/0.5)*int(0.005*nPup0) #1.0 #int(0.005*nPup0) #np.sqrt(shift_x**2+shift_y**2)
    alpha0_Pupil = 0 # np.pi/3 # np.arctan2(shift_x, shift_y)
    shift_Pupil_y0 = shift_Pupil_tot0*np.cos(alpha0_Pupil)
    shift_Pupil_x0 = shift_Pupil_tot0*np.sin(alpha0_Pupil)

    test_flip_Pupil_x = False
    test_flip_Pupil_y = False
    
    nshift_Pupil = 9
    shift_Pupil_max = int(shift_Pupil_tot0) #(np.sqrt(2.)/0.5)*int(0.005*nPup0) #1.
    shift_Pupil_xy_t = (shift_Pupil_max/(nshift_Pupil//2))*(np.arange(nshift_Pupil)-nshift_Pupil//2)
    shift_Pupil_x_t = shift_Pupil_xy_t*1 #int(0.005*nPup0)*(np.arange(nshift)-nshift//2)
    shift_Pupil_y_t = shift_Pupil_xy_t*1 #int(0.005*nPup0)*(np.arange(nshift)-nshift//2)
    
    ishift_Pupil_all0 = nshift_Pupil*np.where(shift_Pupil_x_t == shift_Pupil_x0)[0][0] + np.where(shift_Pupil_y_t == shift_Pupil_y0)[0][0]


    # Shift Lyot Stop
    test_shift_LyotStop = False
    shift_LyotStop_tot0 = 0.01*nPup0 #(np.sqrt(2.)/0.5)*int(0.005*nPup0) #1.0 #int(0.005*nPup0) #np.sqrt(shift_x**2+shift_y**2)
    alpha0_LyotStop = 0 # np.pi/3 # np.arctan2(shift_x, shift_y)
    shift_LyotStop_y0 = shift_LyotStop_tot0*np.cos(alpha0_LyotStop)
    shift_LyotStop_x0 = shift_LyotStop_tot0*np.sin(alpha0_LyotStop)

    test_flip_LyotStop_x = False
    test_flip_LyotStop_y = False
    
    nshift_LyotStop = 9
    shift_LyotStop_max = int(shift_LyotStop_tot0) #(np.sqrt(2.)/0.5)*int(0.005*nPup0) #1.
    shift_LyotStop_xy_t = (shift_LyotStop_max/(nshift_LyotStop//2))*(np.arange(nshift_LyotStop)-nshift_LyotStop//2)
    shift_LyotStop_x_t = shift_LyotStop_xy_t*1 #int(0.005*nPup0)*(np.arange(nshift)-nshift//2)
    shift_LyotStop_y_t = shift_LyotStop_xy_t*1 #int(0.005*nPup0)*(np.arange(nshift)-nshift//2)
    
    ishift_LyotStop_all0 = nshift_LyotStop*np.where(shift_LyotStop_x_t == shift_LyotStop_x0)[0][0] + np.where(shift_LyotStop_x_t == shift_LyotStop_y0)[0][0]
    
    
    # Scale Pupil
    test_scale_Pupil = False
    scale_Pupil_tot0 = 0.01*nPup0 #(np.sqrt(2.)/0.5)*int(0.005*nPup0) #1.0 #int(0.005*nPup0) #np.sqrt(shift_x**2+shift_y**2)
    
    nscale_Pupil = 5
    scale_Pupil_max = int(scale_Pupil_tot0) #(np.sqrt(2.)/0.5)*int(0.005*nPup0) #1.
    scale_Pupil_t = (scale_Pupil_max/(nscale_Pupil//2))*(np.arange(nscale_Pupil)-nscale_Pupil//2)


    # Rotate Pupil
    test_rotate_Pupil = True
    rotate_Pupil_tot0 = 1 #(np.sqrt(2.)/0.5)*int(0.005*nPup0) #1.0 #int(0.005*nPup0) #np.sqrt(shift_x**2+shift_y**2)
    
    nrotate_Pupil = 5
    rotate_Pupil_max = int(rotate_Pupil_tot0) #(np.sqrt(2.)/0.5)*int(0.005*nPup0) #1.
    rotate_Pupil_t = (rotate_Pupil_max/(nrotate_Pupil//2))*(np.arange(nrotate_Pupil)-nrotate_Pupil//2)
    
    #nlam
    bw   = 0.2
    nlam = 3

    # Lyot stop with dead actuators
    do_dead_act = True
    str_dead_act = ''
    if do_dead_act:
        str_dead_act = '_deadact'
    
    LSRobustness_pre = False
    LSRobustness_bis = False
    LSRobustness_qua = False
    LSRobustness_qua2 = False
    
    LSRobustness_sev = False
    LSRobustness_v8 = False
    LSRobustness_v9 = True

    LSRobustness_coeff_pre = 10 #0.05
    LSRobustness_coeff_bis = 1.0
    LSRobustness_coeff_qua = 0.3    
    LSRobustness_coeff_qua2 = 0.5
    
    LSRobustness_coeff_sev = 24.
    
    LSRobustness_coeff_v8 = 0.1*np.sqrt(2.)/nPup
    LSRobustness_coeff_v9 = (np.sqrt(2.)/0.5)*int(0.005*nPup0) # int(0.005*nPup0)# 4*np.sqrt(2.)*int(0.005*nPup0/2) # np.sqrt(2.)*int(0.005*nPup0) #   #4 #



    str_LSRcoeff_pre = ''
    str_LSRcoeff_bis = ''
    str_LSRcoeff_qua = ''
    str_LSRcoeff_qua2 = ''
    str_LSRcoeff_sev = ''
    str_LSRcoeff_v8 = ''
    str_LSRcoeff_v9 = ''
    str_red_factor = ''
    
    if LSRobustness:
        if LSRobustness_pre:
            str_LSRcoeff_pre = f'LSRcoeff={int(np.round(LSRobustness_coeff_pre*1e3)):05d}'
        if LSRobustness_bis:
            str_LSRcoeff_bis = f'LSRcoeff_bis={int(np.round(LSRobustness_coeff_bis*1e3)):05d}'
        if LSRobustness_qua:
            str_LSRcoeff_qua = f'LSRcoeff_qua={int(np.round(LSRobustness_coeff_qua*1e3)):05d}'
        if LSRobustness_qua2:
            str_LSRcoeff_qua2 = f'LSRcoeff_qua2={int(np.round(LSRobustness_coeff_qua2*1e3)):05d}'
        if LSRobustness_sev:
            str_LSRcoeff_sev = f'LSRcoeff_sev={int(np.round(LSRobustness_coeff_sev*1e3)):05d}'
        if LSRobustness_v8:
            str_LSRcoeff_v8 = f'LSRcoeff_v8={int(np.round(LSRobustness_coeff_v8*1e3)):05d}'
        if LSRobustness_v9:
            str_LSRcoeff_v9 = f'LSRcoeff_v9={int(np.round(LSRobustness_coeff_v9*1e3)):05d}'

    if red_factor != 1.:
        str_red_factor = f'_nPup={int(np.round(red_factor*nPup0))}'
    
    do_fits = False

nlambis = 5
Fmax2dbis = 75 #  
nImg2dbis = 750 # 

ylim_min0 = 1e-8
ylim_max0 = 1e-3

#%%
"""
### FFT scale padded - code generated with google AI mode
"""

def resize_fft_even(image: np.ndarray, scale: float) -> np.ndarray:
    """Redimensionne une image carrée (taille paire) selon un facteur `scale` via FFT

    en forçant une dimension de sortie paire (centrage exact entre 4 pixels).
    """
    h, w = image.shape[:2]

    if h != w or h % 2 != 0:
        raise ValueError(
            "L'image initiale doit être carrée avec des dimensions paires."
        )
    if scale <= 0:
        raise ValueError(
            "Le facteur de redimensionnement doit être strictement positif."
        )

    # Calcul de la nouvelle dimension en l'arrondissant à l'entier pair le plus proche
    new_size = max(2, int(2 * round((h * scale) / 2)))

    if new_size == h:
        return image.copy()

    # Gestion des images en niveaux de gris (2D) et couleur (3D)
    is_color = image.ndim == 3
    channels = image.shape[2] if is_color else 1
    img_3d = image[:, :, np.newaxis] if not is_color else image

    resized_channels = []

    for c in range(channels):
        # 1. FFT 2D et centrage du spectre (fréquence 0 en h//2, w//2)
        f = np.fft.fft2(img_3d[:, :, c])
        f_shift = np.fft.fftshift(f)

        if new_size > h:
            # --- AGRANDISSEMENT (Zero-padding) ---
            pad = (new_size - h) // 2

            # Répartition symétrique de la fréquence de Nyquist (indice 0)
            f_shift[0, :] *= 0.5
            f_shift[:, 0] *= 0.5

            f_new = np.zeros((new_size, new_size), dtype=complex)
            f_new[pad : pad + h, pad : pad + h] = f_shift

            # Duplication de la composante de Nyquist sur le bord opposé
            f_new[pad + h, pad : pad + h] = f_shift[0, :]
            f_new[pad : pad + h, pad + h] = f_shift[:, 0]
            f_new[pad + h, pad + h] = f_shift[0, 0]

        else:
            # --- RÉDUCTION (Troncature fréquentielle) ---
            crop = (h - new_size) // 2
            f_new = f_shift[crop : crop + new_size, crop : crop + new_size].copy()

            # Annulation de la nouvelle bordure de Nyquist pour garantir un signal réel pur
            f_new[0, :] = 0
            f_new[:, 0] = 0

        # 2. Décentrage, FFT inverse et mise à l'échelle énergétique réelle
        f_ishift = np.fft.ifftshift(f_new)
        img_back = np.fft.ifft2(f_ishift)

        # On utilise le ratio effectif (new_size / h)**2 plutôt que scale**2
        # pour compenser l'arrondi à l'entier pair
        effective_scale_sq = (new_size / h) ** 2
        img_real = np.real(img_back) * effective_scale_sq

        resized_channels.append(img_real)

    result = np.stack(resized_channels, axis=-1)
    return result[:, :, 0] if not is_color else result



#%%
"""
### File reading for Pupil and Lyot stop
"""
if True:
#    fdir = Path('../../../data/2D/pupils/').resolve()
#    fdir = Path('/Users/mndiaye/OneDrive - Université Nice Sophia Antipolis/data/Coronagraphs/data/2D/pupils/').resolve()

    if user == 'mndiaye':
        if syst == 'darwin':
            fdir_dat = Path('/Users/mndiaye/scratch/data/Coronagraphs/data/2D/pupils/').expanduser()
            fdir_res = Path('/Users/mndiaye/scratch/data/Coronagraphs/results/2D/dat_pyth/').resolve() / pupil_name
            fdir_pdf = Path('/Users/mndiaye/scratch/data/Coronagraphs/results/2D/plots/').resolve()
            sim_case = 'test' # 'test' or 'server'
        elif syst == 'linux':
            fdir_dat = Path('/scratch/mndiaye/data/Coronagraphs/data/2D/pupils/').resolve()
            fdir_res = Path('/scratch/mndiaye/data/Coronagraphs/results/2D/dat_pyth/').resolve() / pupil_name
            fdir_pdf = Path('/scratch/mndiaye/data/Coronagraphs/results/2D/plots/').resolve()
            sim_case = 'server' # 'test' or 'server'            
        else:
            raise ValueError('Unknown operating system {0}'.format(user))
    else:
        raise ValueError('Unknown user {0}'.format(user))

    if pupil_name == 'lvr':
        fname_pup = 'ATLAST_Aperture_nPup={0}.fits'.format(nPup0,)
        fname_lys = 'ATLAST_LyotStop_nPup={0}.fits'.format(nPup0,)
    else:
        # fname_pup = 'pupil={0}_nPup={1}.fits'.format(pupil_name, nPup0,)
        # fname_lys = 'pupil={0}_nPup={1}.fits'.format(pupil_name, nPup0,)
        fname_pup = f'pupil={pupil_name}_nArr={nPup0}_nPup={int(np.round(red_factor*nPup0))}.fits' #'pupil={0}_nPup={1}.fits'.format(pupil_name, nPup0,)
        fname_lys = f'pupil={pupil_name}_nArr={nPup0}_nPup={int(np.round(red_factor*nPup0))}.fits' #'pupil={0}_nPup={1}.fits'.format(pupil_name, nPup0,)
        if do_dead_act:
            fname_lys = f'sphere_stop_ST_ALC2_nPup{nPup0:04d}.fits'
    
    fpath_pup = fdir_dat / fname_pup
    fpath_lys = fdir_dat / fname_lys
    Pupil2d0    = fits.getdata(fpath_pup)
    LyotStop2d0 = fits.getdata(fpath_lys)

    if nPup0 != nPup:
        Pupil2d = np.zeros((nPup, nPup))
        LyotStop2d = np.zeros((nPup, nPup))
        ini = (nPup-nPup0)//2
        end = (nPup+nPup0)//2
        Pupil2d[ini:end, ini:end] = Pupil2d0
        LyotStop2d[ini:end, ini:end] = LyotStop2d0
    else:
        Pupil2d = Pupil2d0*1.
        LyotStop2d = LyotStop2d0*1. 

    
    if test_flip_LyotStop_x:
        LyotStop2d = np.fliplr(LyotStop2d)
        
    if test_flip_LyotStop_y:
        LyotStop2d = np.flipud(LyotStop2d)  
    
    if solver != 'gurobipy' and solver != 'stdgrb':
        solver = 'scipy'

params = coro.to_dict(nPup=nPup, Fmax2d = Fmax2d, nImg2d=nImg2d, nFPM = nFPM,
                 rho0=rho0, rho1=rho1, cDarkHole=cDarkHole, tau=tau, 
                 CtrBtwnPix=CtrBtwnPix, CtrBtwnPix2 = CtrBtwnPix2,
                 nlam=nlam, bw=bw,
                 Pupil2d = Pupil2d, LyotStop2d = LyotStop2d,
                 Pupil2dSym = Pupil2dSym, rMask=rMask0,
                 problem_name = problem_name, 
                 solver = solver, 
                 corono_name = corono_name, pupil_name = pupil_name,
                 MinIsland = MinIsland, FirstDerGlobalLim = FirstDerGlobalLim,
                 LSRobustness = LSRobustness)

#%%
"""
### Working directories
"""
# fdir_res = Path('../../../results/2D/dat_pyth').resolve() / pupil_name
#fdir = Path('/Users/mndiaye/scratch/data/Coronagraphs/results/2D/dat_pyth/').resolve() / pupil_name

#fdir_pdf = Path('../../results/2D/plots/').resolve()
if not os.path.exists(fdir_pdf):
    os.makedirs(fdir_pdf)

#%%  
""" 
### Coronagraph defintion
"""
if corono_name == 'SP':
    corono0 = coro.design.SP2d(**params)
elif corono_name == 'APLC':
    corono0 = coro.design.APLC2d(**params)
else:
    raise NameError('{0}: Not an existing coronagraph!'.format(corono_name))

#%%
"""
### Problem defintion
"""
if problem_name == 'MaxTau':
    # Maximization of the integrated amplitude transmission of the apodizer
    problem1 = coro.optim_2d.MaxTau(corono=corono0, **params)
elif problem_name == 'MaxContrastL1':
    # Maximization of the contrast under L1-norm
    problem1 = coro.optim_2d.MaxContrast(corono=corono0, Lnorm='L1',**params)
elif problem_name == 'MaxContrastLinf':
    # Maximization of the contrast under L-infinite norm
    problem1 = coro.optim_2d.MaxContrast(corono=corono0, Lnorm='Linf',**params)
else:
    raise NameError('{0}: Not an existing optimization problem!'.format(problem_name))

#%%
"""
### Read files
"""
fname_gen = problem1.get_filename()
fname     = fname_gen + f'{str_dead_act}' + str_LSRcoeff_pre + str_LSRcoeff_bis + str_LSRcoeff_qua + str_LSRcoeff_qua2 + str_LSRcoeff_sev + str_LSRcoeff_v8 + str_LSRcoeff_v9 + str_red_factor + '.fits'
fname     = fname.replace(f'N={nPup:04d}', f'N={nPup0:04d}') 
#fname     = fname.replace(f'N={nPup:04d}', f'N={nPup:04d}') 
fpath     = fdir_res / fname
print(fpath)

if test_gurobi is True:
    idx_pup = problem1.idx_pup
    npp = problem1.npp
    
    sol = []
    import csv
    with open('/Users/mndiaye/Desktop/apod2.sol', newline='\n') as csvfile:
        reader = csv.reader((line.replace('  ', ' ') for line in csvfile), delimiter=' ')
        next(reader)
        next(reader)
        for var, value in reader:
            sol.append(float(value))

    Apod1 = np.zeros((corono0.nPup**2))
    Apod1[idx_pup] = sol[:npp]
    
    Apod_pyth = np.reshape(Apod1, (corono0.nPup, corono0.nPup))
    
    if Pupil2dSym == True:
        Apod1_2dtmp =  Apod_pyth[corono0.nPup//2:, corono0.nPup//2:]
        Apod_pyth[:corono0.nPup//2, corono0.nPup//2:] = np.flip(Apod1_2dtmp, axis=0)
        Apod_pyth[:, :corono0.nPup//2]          = np.flip(Apod_pyth[:, corono0.nPup//2:], axis=1)
        
else:    
    Apod_pyth = fits.getdata(fpath,)
    
if nPup0 != nPup:
    Apod2d = np.zeros((nPup, nPup))
    ini = (nPup-nPup0)//2
    end = (nPup+nPup0)//2
    Apod2d[ini:end, ini:end] = Apod_pyth
else:
    Apod2d = Apod_pyth*1. 
    

#%% Display of the apodizer
"""
### Display of the pupil
"""
plt.figure(0)
plt.clf()
plt.imshow(corono0.Pupil2d, cmap = cm.Greys_r)
plt.title('Pupil transmission')

#%% Display of the apodizer
"""
### Display of the apodizer
"""
fname = fname_gen + '_apodisation_ampl.pdf'
fpath = fdir_pdf / fname

fig = plt.figure(1)
plt.clf()
im = plt.imshow(Apod2d*corono0.Pupil2d, vmin=0, vmax=1, cmap = cm.Greys_r)
plt.title(f'Apod 1 transmission - {problem_name} problem - {solver}')
#plt.savefig(str(fpath))

cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.70])
fig.colorbar(im, cax=cbar_ax, label='Normalized amplitude')
plt.savefig(str(fpath))

# #%%
# fname = fname_gen + '_apodisation_ampl_flip_ud.pdf'
# fpath = fdir_pdf / fname

# fig = plt.figure(2)
# plt.clf()
# im = plt.imshow((Apod2d-np.flipud(Apod2d))*corono0.Pupil2d, vmin=0, vmax=1, cmap = cm.Greys_r)
# plt.title(f'Apod 1 transmission - {problem_name} problem - {solver}')
# plt.savefig(str(fpath))

# cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.70])
# fig.colorbar(im, cax=cbar_ax, label='Normalized amplitude')
# plt.savefig(str(fpath))

# #%%
# fname = fname_gen + '_apodisation_ampl_flip_lr.pdf'
# fpath = fdir_pdf / fname

# fig = plt.figure(3)
# plt.clf()
# im = plt.imshow((Apod2d-np.fliplr(Apod2d))*corono0.Pupil2d, vmin=0, vmax=1, cmap = cm.Greys_r)
# plt.title(f'Apod 1 transmission - {problem_name} problem - {solver}')
# plt.savefig(str(fpath))

# cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.70])
# fig.colorbar(im, cax=cbar_ax, label='Normalized amplitude')
# plt.savefig(str(fpath))

#%% Display of the apodizer
"""
### Display of the apodizer
"""
fname = fname_gen + '_lyotstop_ampl.png' # pdf is not save properly and I don't know why...
fpath = fdir_pdf / fname

fig = plt.figure(2)
plt.clf()
im = plt.imshow(LyotStop2d, vmin=0, vmax=1, cmap = cm.Greys_r)
plt.title(f'Lyot stop transmission - {problem_name} problem - {solver}')
#plt.savefig(str(fpath))

cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.70])
fig.colorbar(im, cax=cbar_ax, label='Normalized amplitude')
plt.savefig(str(fpath))

#%%
"""
### rescaled pupil tests
"""


# for iscale_Pupil, scale_Pupil in enumerate(scale_Pupil_t):
    
#         scale_Pupil_all = 1. + scale_Pupil/nPup0
#         print(scale_Pupil_all)

#         Pupil2d_scale = fft_scale_padded_even(Pupil2d, scale_Pupil_all)
#         LyotStop2d_scale = fft_scale_padded_even(LyotStop2d, scale_Pupil_all)
        
#         dims_ini = Pupil2d.shape[0]
#         dims_end = Pupil2d_scale.shape[0]
        
        
#         if dims_ini >= dims_end:
#             dif0= (dims_ini-dims_end)//2
#             Pupil2d_scale_ana = np.pad(Pupil2d_scale, dif0, mode="constant", constant_values=0)
#             LyotStop2d_scale_ana = np.pad(LyotStop2d_scale, dif0, mode="constant", constant_values=0)
#         else:
#             ini0 = (dims_end-dims_ini)//2
#             end0 = (dims_end+dims_ini)//2
#             Pupil2d_scale_ana = Pupil2d_scale[ini0:end0,ini0:end0]
#             LyotStop2d_scale_ana = LyotStop2d_scale[ini0:end0,ini0:end0]
        
#         plt.figure(3+iscale_Pupil)
#         plt.clf()
#         plt.imshow(Pupil2d_scale_ana-Pupil2d)


# stop

#%%
"""
### rotated pupil tests
"""
# Pupil2d_rotate = rotate(Pupil2d, 10)

# for irotate_Pupil, rotate_Pupil in enumerate(rotate_Pupil_t):
    
#         Pupil2d_rotate_ana = rotate(Pupil2d, rotate_Pupil, reshape=False)
#         LyotStop2d_rotate_ana = rotate(LyotStop2d, rotate_Pupil, reshape=False)
        
        
#         plt.figure(3+irotate_Pupil)
#         plt.clf()
#         plt.imshow(LyotStop2d_rotate_ana-LyotStop2d)

#stop

#%% Signal in intensity
"""
### Computation of the direct and coronagraphic images
"""
fname_gen  = problem1.get_filename(nlam=nlambis)
params2    = coro.update_params(params, rMask= rMask*(nPup/nPup0), nlam=nlambis, Fmax2d = Fmax2dbis*(nPup/nPupLS), nImg2d = nImg2dbis) 

if corono_name == 'SP':
    corono0 = coro.design.SP2d(**params2)
elif corono_name == 'APLC':
    corono0 = coro.design.APLC2d(**params2)
else:
    raise NameError('{0}: Not an existing coronagraph!'.format(corono_name))

if corono_name == 'APLC':
    poly_direct_image1 = corono0.compute_direct_intensity_2d(Apod2d)
else:
    poly_direct_image1 = corono0.compute_direct_intensity_2d(corono0.Pupil2d)
poly_corono_image1 = corono0.compute_corono_intensity_2d(Apod2d)

#%%
"""
### normalization of the direct and coronagraphic image in broadband light
"""
poly_direct_image1_peak = np.max(poly_direct_image1)

poly_direct_image1 /= poly_direct_image1_peak
poly_corono_image1 /= poly_direct_image1_peak

#%%
"""
### Computation of the direct and coronagraphic images with shifted Pupil
"""
if test_shift_Pupil:
    
    poly_direct_image1_shift_Pupil = np.zeros((nshift_Pupil**2, nImg2dbis, nImg2dbis))
    poly_corono_image1_shift_Pupil = np.zeros((nshift_Pupil**2, nImg2dbis, nImg2dbis))
    
    xidr = np.zeros((2*nPup,2*nPup), dtype='float64')
    xyp = (nPup/(2*nPup))*(np.arange(2*nPup)-2*nPup//2+1/2)
    xxp, yyp  = np.meshgrid(xyp, xyp)
    
    for ishift_Pupil_x, shift_Pupil_x in enumerate(shift_Pupil_x_t):
        for ishift_Pupil_y, shift_Pupil_y in enumerate(shift_Pupil_y_t):
            
            ishift_Pupil_all = nshift_Pupil*ishift_Pupil_x + ishift_Pupil_y
    
#            LyotStop2d_shift = np.roll(np.roll(LyotStop2d, shift_x, axis=0), shift_y, axis=1)
            shift_Pupil_tot = np.sqrt(shift_Pupil_x**2+shift_Pupil_y**2)
            alpha_Pupil = np.arctan2(shift_Pupil_x, shift_Pupil_y)

            # dot product term insde the complex exponential to represent the shift in spatial domain
            xidr_Pupil = (2.*np.pi)*(yyp*(shift_Pupil_tot*np.cos(alpha_Pupil)/nPup) + xxp*(shift_Pupil_tot*np.sin(alpha_Pupil)/nPup))
    
            # direct Fourier transform of the Lyot stop 
            FT_Pupil2d = coro.utils.sft(Pupil2d, 2*nPup, nPup, 
                      CtrBtwnPix=True)
            
            # FT of the Lyot stop multiplied by the exponential term to represent the shift in spatial domain
            weighted_FT_Pupil2d = FT_Pupil2d*np.exp(-1j*xidr_Pupil)
            
            # shifted Lyot stop using FTs
            Pupil2d_shift_ana = coro.utils.isft(weighted_FT_Pupil2d, nPup, nPup, 
                      CtrBtwnPix=True)

            
            params_shift_Pupil    = coro.update_params(params, rMask = rMask*(nPup/nPup0), nlam=nlambis, Fmax2d = Fmax2dbis*(nPup/nPupLS), nImg2d = nImg2dbis, Pupil2d = Pupil2d_shift_ana)
            if corono_name == 'SP':
                corono0_shift_Pupil = coro.design.SP2d(**params_shift_Pupil)
            elif corono_name == 'APLC':
                corono0_shift_Pupil = coro.design.APLC2d(**params_shift_Pupil)
            else:
                raise NameError('{0}: Not an existing coronagraph!'.format(corono_name))
        
            if corono_name == 'APLC':
                poly_direct_image1_shift_Pupil[ishift_Pupil_all] = corono0_shift_Pupil.compute_direct_intensity_2d(Apod2d)
            else:
                poly_direct_image1_shift_Pupil[ishift_Pupil_all] = corono0_shift_Pupil.compute_direct_intensity_2d(corono0.Pupil2d)
            poly_corono_image1_shift_Pupil[ishift_Pupil_all] = corono0_shift_Pupil.compute_corono_intensity_2d(Apod2d)
           
            poly_direct_image1_shift_Pupil_peak = np.max(poly_direct_image1_shift_Pupil[ishift_Pupil_all])
        
            poly_direct_image1_shift_Pupil[ishift_Pupil_all] /= poly_direct_image1_shift_Pupil_peak
            poly_corono_image1_shift_Pupil[ishift_Pupil_all] /= poly_direct_image1_shift_Pupil_peak

#%%
""" 
### Computation of the contrast in coronagraphic images with shifted Pupil
"""
if test_shift_Pupil:
    val = 0
    if nImg2dbis%2 == 0:
        val = 1/2
    
    sepbis=0.0
    septer=5.0
    
    # array of angular distances in the final image plane
    xx,yy  = np.meshgrid(np.arange(nImg2dbis)-nImg2dbis//2+val, np.arange(nImg2dbis)-nImg2dbis//2+val)
    mydist = (Fmax2dbis/nImg2dbis)*np.hypot(yy,xx)        
    resbis = (mydist <= sepbis +0.5)*(mydist >= sepbis -0.5)
    rester = (mydist <= septer +0.5)*(mydist >= septer -0.5)
    
    
    shift_Pupil_t = []
    poly_corono_image1_shift_Pupil_avg_resbis_t = []
    poly_corono_image1_shift_Pupil_avg_rester_t = []
    poly_corono_image1_shift_Pupil_std_resbis_t = []
    poly_corono_image1_shift_Pupil_std_rester_t = []
    
    for ishift_Pupil_y, shift_Pupil_y in enumerate(shift_Pupil_y_t[nshift_Pupil//2:]):
        ishift_Pupil_all = nshift_Pupil*(nshift_Pupil//2) + nshift_Pupil//2+ishift_Pupil_y
        
        shift_Pupil_t.append(shift_Pupil_y_t[nshift_Pupil//2+ishift_Pupil_y])
        
    #for ishift_Pupil_all in range(nshift_Pupil**2):
        poly_corono_image1_shift_Pupil_avg_resbis_t.append(np.mean(poly_corono_image1_shift_Pupil[ishift_Pupil_all, resbis != 0])/poly_direct_image1_shift_Pupil[(nshift_Pupil**2-1)//2].max())
        poly_corono_image1_shift_Pupil_avg_rester_t.append(np.mean(poly_corono_image1_shift_Pupil[ishift_Pupil_all, rester != 0])/poly_direct_image1_shift_Pupil[(nshift_Pupil**2-1)//2].max())

        poly_corono_image1_shift_Pupil_std_resbis_t.append(np.std(poly_corono_image1_shift_Pupil[ishift_Pupil_all, resbis != 0])/poly_direct_image1_shift_Pupil[(nshift_Pupil**2-1)//2].max())
        poly_corono_image1_shift_Pupil_std_rester_t.append(np.std(poly_corono_image1_shift_Pupil[ishift_Pupil_all, rester != 0])/poly_direct_image1_shift_Pupil[(nshift_Pupil**2-1)//2].max())



#%%
"""
### Computation of the direct and coronagraphic images with shifted Lyot stop
"""
if test_shift_LyotStop:
    
    poly_direct_image1_shift_LyotStop = np.zeros((nshift_LyotStop**2, nImg2dbis, nImg2dbis))
    poly_corono_image1_shift_LyotStop = np.zeros((nshift_LyotStop**2, nImg2dbis, nImg2dbis))
    
    xidr = np.zeros((2*nPup,2*nPup), dtype='float64')
    xyp = (nPup/(2*nPup))*(np.arange(2*nPup)-2*nPup//2+1/2)
    xxp, yyp  = np.meshgrid(xyp, xyp)
    
    for ishift_LyotStop_x, shift_LyotStop_x in enumerate(shift_LyotStop_x_t):
        for ishift_LyotStop_y, shift_LyotStop_y in enumerate(shift_LyotStop_y_t):
            
            ishift_LyotStop_all = nshift_LyotStop*ishift_LyotStop_x + ishift_LyotStop_y
    
#            LyotStop2d_shift = np.roll(np.roll(LyotStop2d, shift_x, axis=0), shift_y, axis=1)
            shift_LyotStop_tot = np.sqrt(shift_LyotStop_x**2+shift_LyotStop_y**2)
            alpha_LyotStop = np.arctan2(shift_LyotStop_x, shift_LyotStop_y)

            # dot product term insde the complex exponential to represent the shift in spatial domain
            xidr_LyotStop = (2.*np.pi)*(yyp*(shift_LyotStop_tot*np.cos(alpha_LyotStop)/nPup) + xxp*(shift_LyotStop_tot*np.sin(alpha_LyotStop)/nPup))
    
            # direct Fourier transform of the Lyot stop 
            FT_LyotStop2d = coro.utils.sft(LyotStop2d, 2*nPup, nPup, 
                      CtrBtwnPix=True)
            
            # FT of the Lyot stop multiplied by the exponential term to represent the shift in spatial domain
            weighted_FT_LyotStop2d = FT_LyotStop2d*np.exp(-1j*xidr_LyotStop)
            
            # shifted Lyot stop using FTs
            LyotStop2d_shift_ana = coro.utils.isft(weighted_FT_LyotStop2d, nPup, nPup, 
                      CtrBtwnPix=True)

            
            params_shift_LyotStop    = coro.update_params(params, rMask = rMask*(nPup/nPup0), nlam=nlambis, Fmax2d = Fmax2dbis*(nPup/nPupLS), nImg2d = nImg2dbis, LyotStop2d = LyotStop2d_shift_ana)
            if corono_name == 'SP':
                corono0_shift_LyotStop = coro.design.SP2d(**params_shift_LyotStop)
            elif corono_name == 'APLC':
                corono0_shift_LyotStop = coro.design.APLC2d(**params_shift_LyotStop)
            else:
                raise NameError('{0}: Not an existing coronagraph!'.format(corono_name))
        
            if corono_name == 'APLC':
                poly_direct_image1_shift_LyotStop[ishift_LyotStop_all] = corono0_shift_LyotStop.compute_direct_intensity_2d(Apod2d)
            else:
                poly_direct_image1_shift_LyotStop[ishift_LyotStop_all] = corono0_shift_LyotStop.compute_direct_intensity_2d(corono0.Pupil2d)
            poly_corono_image1_shift_LyotStop[ishift_LyotStop_all] = corono0_shift_LyotStop.compute_corono_intensity_2d(Apod2d)
           
            poly_direct_image1_shift_LyotStop_peak = np.max(poly_direct_image1_shift_LyotStop[ishift_LyotStop_all])
        
            poly_direct_image1_shift_LyotStop[ishift_LyotStop_all] /= poly_direct_image1_shift_LyotStop_peak
            poly_corono_image1_shift_LyotStop[ishift_LyotStop_all] /= poly_direct_image1_shift_LyotStop_peak

#%%
""" 
### Computation of the contrast in coronagraphic images with shifted Lyot Stop
"""
if test_shift_LyotStop:
    val = 0
    if nImg2dbis%2 == 0:
        val = 1/2
    
    sepbis=0.0
    septer=5.0
    
    # array of angular distances in the final image plane
    xx,yy  = np.meshgrid(np.arange(nImg2dbis)-nImg2dbis//2+val, np.arange(nImg2dbis)-nImg2dbis//2+val)
    mydist = (Fmax2dbis/nImg2dbis)*np.hypot(yy,xx)        
    resbis = (mydist <= sepbis +0.5)*(mydist >= sepbis -0.5)
    rester = (mydist <= septer +0.5)*(mydist >= septer -0.5)
    
    
    shift_LyotStop_t = []
    poly_corono_image1_shift_LyotStop_avg_resbis_t = []
    poly_corono_image1_shift_LyotStop_avg_rester_t = []
    poly_corono_image1_shift_LyotStop_std_resbis_t = []
    poly_corono_image1_shift_LyotStop_std_rester_t = []
    
    for ishift_LyotStop_y, shift_LyotStop_y in enumerate(shift_LyotStop_y_t[nshift_LyotStop//2:]):
        ishift_LyotStop_all = nshift_LyotStop*(nshift_LyotStop//2) + nshift_LyotStop//2+ishift_LyotStop_y
        
        shift_LyotStop_t.append(shift_LyotStop_y_t[nshift_LyotStop//2+ishift_LyotStop_y])
        
    #for ishift_Pupil_all in range(nshift_Pupil**2):
        poly_corono_image1_shift_LyotStop_avg_resbis_t.append(np.mean(poly_corono_image1_shift_LyotStop[ishift_LyotStop_all, resbis != 0])/poly_direct_image1_shift_LyotStop[(nshift_LyotStop**2-1)//2].max())
        poly_corono_image1_shift_LyotStop_avg_rester_t.append(np.mean(poly_corono_image1_shift_LyotStop[ishift_LyotStop_all, rester != 0])/poly_direct_image1_shift_LyotStop[(nshift_LyotStop**2-1)//2].max())

        poly_corono_image1_shift_LyotStop_std_resbis_t.append(np.std(poly_corono_image1_shift_LyotStop[ishift_LyotStop_all, resbis != 0])/poly_direct_image1_shift_LyotStop[(nshift_LyotStop**2-1)//2].max())
        poly_corono_image1_shift_LyotStop_std_rester_t.append(np.std(poly_corono_image1_shift_LyotStop[ishift_LyotStop_all, rester != 0])/poly_direct_image1_shift_LyotStop[(nshift_LyotStop**2-1)//2].max())

#%%
"""
### Computation of the direct and coronagraphic images with scaled Pupil
"""
if test_scale_Pupil:
    
    poly_direct_image1_scale_Pupil = np.zeros((nscale_Pupil, nImg2dbis, nImg2dbis))
    poly_corono_image1_scale_Pupil = np.zeros((nscale_Pupil, nImg2dbis, nImg2dbis))
    
    xidr = np.zeros((2*nPup,2*nPup), dtype='float64')
    xyp = (nPup/(2*nPup))*(np.arange(2*nPup)-2*nPup//2+1/2)
    xxp, yyp  = np.meshgrid(xyp, xyp)
    
    Pupil2d_scale_t = np.zeros((nscale_Pupil, nPup, nPup))
    LyotStop2d_scale_t = np.zeros((nscale_Pupil, nPup, nPup))
    
    for iscale_Pupil, scale_Pupil in enumerate(scale_Pupil_t):
        
            scale_Pupil_all = 1. + scale_Pupil/nPup0
            print(scale_Pupil_all)          
            
            Pupil2d_scale = resize_fft_even(Pupil2d, scale_Pupil_all)
            LyotStop2d_scale = resize_fft_even(LyotStop2d, scale_Pupil_all)
            
            
            dims_ini = Pupil2d.shape[0]
            dims_end = Pupil2d_scale.shape[0]
                
            if dims_ini >= dims_end:
                dif0= (dims_ini-dims_end)//2
                Pupil2d_scale_ana = np.pad(Pupil2d_scale, dif0, mode="constant", constant_values=0)
                LyotStop2d_scale_ana = np.pad(LyotStop2d_scale, dif0, mode="constant", constant_values=0)
            else:
                ini0 = (dims_end-dims_ini)//2
                end0 = (dims_end+dims_ini)//2
                Pupil2d_scale_ana = Pupil2d_scale[ini0:end0,ini0:end0]
                LyotStop2d_scale_ana = LyotStop2d_scale[ini0:end0,ini0:end0]

            Pupil2d_scale_t[iscale_Pupil] = Pupil2d_scale_ana
            LyotStop2d_scale_t[iscale_Pupil] = LyotStop2d_scale_ana
            
            params_scale_Pupil    = coro.update_params(params, rMask = rMask*(nPup/nPup0), nlam=nlambis, Fmax2d = Fmax2dbis*(nPup/nPupLS), nImg2d = nImg2dbis, 
                                                       Pupil2d = Pupil2d_scale_ana, LyotStop2d = LyotStop2d_scale_ana)
            if corono_name == 'SP':
                corono0_scale_Pupil = coro.design.SP2d(**params_scale_Pupil)
            elif corono_name == 'APLC':
                corono0_scale_Pupil = coro.design.APLC2d(**params_scale_Pupil)
            else:
                raise NameError('{0}: Not an existing coronagraph!'.format(corono_name))
        
            if corono_name == 'APLC':
                poly_direct_image1_scale_Pupil[iscale_Pupil] = corono0_scale_Pupil.compute_direct_intensity_2d(Apod2d)
            else:
                poly_direct_image1_scale_Pupil[iscale_Pupil] = corono0_scale_Pupil.compute_direct_intensity_2d(corono0.Pupil2d)
            poly_corono_image1_scale_Pupil[iscale_Pupil] = corono0_scale_Pupil.compute_corono_intensity_2d(Apod2d)
           
            poly_direct_image1_scale_Pupil_peak = np.max(poly_direct_image1_scale_Pupil[iscale_Pupil])
        
            poly_direct_image1_scale_Pupil[iscale_Pupil] /= poly_direct_image1_scale_Pupil_peak
            poly_corono_image1_scale_Pupil[iscale_Pupil] /= poly_direct_image1_scale_Pupil_peak



#%%
""" 
### Computation of the contrast in coronagraphic images with scaled Pupil
"""
if test_scale_Pupil:
    val = 0
    if nImg2dbis%2 == 0:
        val = 1/2
    
    sepbis=0.0
    septer=5.0
    
    # array of angular distances in the final image plane
    xx,yy  = np.meshgrid(np.arange(nImg2dbis)-nImg2dbis//2+val, np.arange(nImg2dbis)-nImg2dbis//2+val)
    mydist = (Fmax2dbis/nImg2dbis)*np.hypot(yy,xx)        
    resbis = (mydist <= sepbis +0.5)*(mydist >= sepbis -0.5)
    rester = (mydist <= septer +0.5)*(mydist >= septer -0.5)
    
    

    poly_corono_image1_scale_Pupil_avg_resbis_t = []
    poly_corono_image1_scale_Pupil_avg_rester_t = []
    poly_corono_image1_scale_Pupil_std_resbis_t = []
    poly_corono_image1_scale_Pupil_std_rester_t = []
    
    for iscale_Pupil, scale_Pupil in enumerate(scale_Pupil_t):
        scale_Pupil_all = 1. + scale_Pupil/nPup0
        
        
    #for iscale_Pupil_all in range(nscale_Pupil**2):
        poly_corono_image1_scale_Pupil_avg_resbis_t.append(np.mean(poly_corono_image1_scale_Pupil[iscale_Pupil, resbis != 0])/poly_direct_image1_scale_Pupil[(nscale_Pupil-1)//2].max())
        poly_corono_image1_scale_Pupil_avg_rester_t.append(np.mean(poly_corono_image1_scale_Pupil[iscale_Pupil, rester != 0])/poly_direct_image1_scale_Pupil[(nscale_Pupil-1)//2].max())

        poly_corono_image1_scale_Pupil_std_resbis_t.append(np.std(poly_corono_image1_scale_Pupil[iscale_Pupil, resbis != 0])/poly_direct_image1_scale_Pupil[(nscale_Pupil-1)//2].max())
        poly_corono_image1_scale_Pupil_std_rester_t.append(np.std(poly_corono_image1_scale_Pupil[iscale_Pupil, rester != 0])/poly_direct_image1_scale_Pupil[(nscale_Pupil-1)//2].max())

#%%
"""
### Computation of the direct and coronagraphic images with rotated Pupil
"""
if test_rotate_Pupil:
    
    poly_direct_image1_rotate_Pupil = np.zeros((nrotate_Pupil, nImg2dbis, nImg2dbis))
    poly_corono_image1_rotate_Pupil = np.zeros((nrotate_Pupil, nImg2dbis, nImg2dbis))
    
    xidr = np.zeros((2*nPup,2*nPup), dtype='float64')
    xyp = (nPup/(2*nPup))*(np.arange(2*nPup)-2*nPup//2+1/2)
    xxp, yyp  = np.meshgrid(xyp, xyp)
    
    Pupil2d_rotate_t = np.zeros((nrotate_Pupil, nPup, nPup))
    LyotStop2d_rotate_t = np.zeros((nrotate_Pupil, nPup, nPup))
    
    for irotate_Pupil, rotate_Pupil in enumerate(rotate_Pupil_t):
            
            Pupil2d_rotate_ana = rotate(Pupil2d, rotate_Pupil, reshape=False)
            LyotStop2d_rotate_ana = rotate(LyotStop2d, rotate_Pupil, reshape=False)
            

            Pupil2d_rotate_t[irotate_Pupil] = Pupil2d_rotate_ana
            LyotStop2d_rotate_t[irotate_Pupil] = LyotStop2d_rotate_ana
            
            params_rotate_Pupil    = coro.update_params(params, rMask = rMask*(nPup/nPup0), nlam=nlambis, Fmax2d = Fmax2dbis*(nPup/nPupLS), nImg2d = nImg2dbis, 
                                                       Pupil2d = Pupil2d_rotate_ana, LyotStop2d = LyotStop2d_rotate_ana)
            if corono_name == 'SP':
                corono0_rotate_Pupil = coro.design.SP2d(**params_rotate_Pupil)
            elif corono_name == 'APLC':
                corono0_rotate_Pupil = coro.design.APLC2d(**params_rotate_Pupil)
            else:
                raise NameError('{0}: Not an existing coronagraph!'.format(corono_name))
        
            if corono_name == 'APLC':
                poly_direct_image1_rotate_Pupil[irotate_Pupil] = corono0_rotate_Pupil.compute_direct_intensity_2d(Apod2d)
            else:
                poly_direct_image1_rotate_Pupil[irotate_Pupil] = corono0_rotate_Pupil.compute_direct_intensity_2d(corono0.Pupil2d)
            poly_corono_image1_rotate_Pupil[irotate_Pupil] = corono0_rotate_Pupil.compute_corono_intensity_2d(Apod2d)
           
            poly_direct_image1_rotate_Pupil_peak = np.max(poly_direct_image1_rotate_Pupil[irotate_Pupil])
        
            poly_direct_image1_rotate_Pupil[irotate_Pupil] /= poly_direct_image1_rotate_Pupil_peak
            poly_corono_image1_rotate_Pupil[irotate_Pupil] /= poly_direct_image1_rotate_Pupil_peak

#%%
""" 
### Computation of the contrast in coronagraphic images with rotated Pupil
"""
if test_rotate_Pupil:
    val = 0
    if nImg2dbis%2 == 0:
        val = 1/2
    
    sepbis=0.0
    septer=5.0
    
    # array of angular distances in the final image plane
    xx,yy  = np.meshgrid(np.arange(nImg2dbis)-nImg2dbis//2+val, np.arange(nImg2dbis)-nImg2dbis//2+val)
    mydist = (Fmax2dbis/nImg2dbis)*np.hypot(yy,xx)        
    resbis = (mydist <= sepbis +0.5)*(mydist >= sepbis -0.5)
    rester = (mydist <= septer +0.5)*(mydist >= septer -0.5)
    
    

    poly_corono_image1_rotate_Pupil_avg_resbis_t = []
    poly_corono_image1_rotate_Pupil_avg_rester_t = []
    poly_corono_image1_rotate_Pupil_std_resbis_t = []
    poly_corono_image1_rotate_Pupil_std_rester_t = []
    
    for irotate_Pupil, rotate_Pupil in enumerate(rotate_Pupil_t):
        
        poly_corono_image1_rotate_Pupil_avg_resbis_t.append(np.mean(poly_corono_image1_rotate_Pupil[irotate_Pupil, resbis != 0])/poly_direct_image1_rotate_Pupil[(nrotate_Pupil-1)//2].max())
        poly_corono_image1_rotate_Pupil_avg_rester_t.append(np.mean(poly_corono_image1_rotate_Pupil[irotate_Pupil, rester != 0])/poly_direct_image1_rotate_Pupil[(nrotate_Pupil-1)//2].max())

        poly_corono_image1_rotate_Pupil_std_resbis_t.append(np.std(poly_corono_image1_rotate_Pupil[irotate_Pupil, resbis != 0])/poly_direct_image1_rotate_Pupil[(nrotate_Pupil-1)//2].max())
        poly_corono_image1_rotate_Pupil_std_rester_t.append(np.std(poly_corono_image1_rotate_Pupil[irotate_Pupil, rester != 0])/poly_direct_image1_rotate_Pupil[(nrotate_Pupil-1)//2].max())



#%%
"""
### normalization of the direct and coronagraphic image in monochromatic light
"""
mono_direct_image1 = corono0.compute_direct_intensity_2d(Apod2d, poly=False)
mono_corono_image1 = corono0.compute_corono_intensity_2d(Apod2d, poly=False)

# if test_shift:
#     mono_direct_image1_shift = corono0_shift.compute_direct_intensity_2d(Apod2d, poly=False)
#     mono_corono_image1_shift = corono0_shift.compute_corono_intensity_2d(Apod2d, poly=False)

#%%
"""
### normalization of the direct and coronagraphic image in monochromatic light
"""

for ilam in range(corono0.nlam):
    mono_direct_image1_peak = np.max(mono_direct_image1[ilam])
       
    mono_direct_image1[ilam] /= mono_direct_image1_peak
    mono_corono_image1[ilam] /= mono_direct_image1_peak
    
# if test_shift:    
#     for ilam in range(corono0_shift.nlam):
#         mono_direct_image1_shift_peak = np.max(mono_direct_image1_shift[ilam])
           
#         mono_direct_image1_shift[ilam] /= mono_direct_image1_shift_peak
#         mono_corono_image1_shift[ilam] /= mono_direct_image1_shift_peak

#%%
"""
### computation of the averaged intensity profiles in broadband light
"""
# radius coordinate in the image
r  = np.linspace(0,nImg2dbis//2-1,num=nImg2dbis//2)
r_lamD = (Fmax2dbis/nImg2dbis)*r 

# image center
xc = nImg2dbis//2
yc = nImg2dbis//2

# grid in x and y
xx,yy = np.meshgrid(np.arange(nImg2dbis),np.arange(nImg2dbis))

# grid in radius R
R = np.sqrt((xx-xc)**2+(yy-yc)**2)

# definition of the array profiles for the direct image
poly_direct_prf_avg = np.zeros((nImg2dbis//2))
poly_direct_prf_std = np.zeros((nImg2dbis//2))

# definition of the array profiles for the coronagraphic image
poly_corono_prf_avg = np.zeros((nImg2dbis//2))
poly_corono_prf_std = np.zeros((nImg2dbis//2))

# computation of the average and standard deviation intensity profiles for direct image 
f_poly_dir_avg = lambda r : poly_direct_image1[(R >= r -.5) & (R < r +.5)].mean()
f_poly_dir_std = lambda r : poly_direct_image1[(R >= r -.5) & (R < r +.5)].std()
poly_direct_prf_avg = np.vectorize(f_poly_dir_avg)(r)
poly_direct_prf_std = np.vectorize(f_poly_dir_std)(r)

# computation of the average and standard deviation intensity profiles for coronagraphic image 
f_poly_cor_avg = lambda r : poly_corono_image1[(R >= r -.5) & (R < r +.5)].mean()
f_poly_cor_std = lambda r : poly_corono_image1[(R >= r -.5) & (R < r +.5)].std()
poly_corono_prf_avg = np.vectorize(f_poly_cor_avg)(r)
poly_corono_prf_std = np.vectorize(f_poly_cor_std)(r)

#%%
if test_shift_Pupil:
        
    # definition of the array profiles for the direct image
    poly_direct_shift_Pupil_prf_avg = np.zeros((nshift_Pupil**2, nImg2dbis//2))
    poly_direct_shift_Pupil_prf_std = np.zeros((nshift_Pupil**2, nImg2dbis//2))

    # definition of the array profiles for the coronagraphic image
    poly_corono_shift_Pupil_prf_avg = np.zeros((nshift_Pupil**2, nImg2dbis//2))
    poly_corono_shift_Pupil_prf_std = np.zeros((nshift_Pupil**2, nImg2dbis//2))

    for ishift_Pupil_x, shift_Pupil_x in enumerate(shift_Pupil_x_t):
        for ishift_Pupil_y, shift_Pupil_y in enumerate(shift_Pupil_y_t):
            
            ishift_Pupil_all = nshift_Pupil*ishift_Pupil_x + ishift_Pupil_y

        
            # computation of the average and standard deviation intensity profiles for direct image 
            f_poly_dir_shift_Pupil_avg = lambda r : poly_direct_image1_shift_Pupil[ishift_Pupil_all, (R >= r -.5) & (R < r +.5)].mean()
            f_poly_dir_shift_Pupil_std = lambda r : poly_direct_image1_shift_Pupil[ishift_Pupil_all, (R >= r -.5) & (R < r +.5)].std()
            poly_direct_shift_Pupil_prf_avg[ishift_Pupil_all] = np.vectorize(f_poly_dir_shift_Pupil_avg)(r)
            poly_direct_shift_Pupil_prf_std[ishift_Pupil_all] = np.vectorize(f_poly_dir_shift_Pupil_std)(r)
        
            # computation of the average and standard deviation intensity profiles for coronagraphic image 
            f_poly_cor_shift_Pupil_avg = lambda r : poly_corono_image1_shift_Pupil[ishift_Pupil_all, (R >= r -.5) & (R < r +.5)].mean()
            f_poly_cor_shift_Pupil_std = lambda r : poly_corono_image1_shift_Pupil[ishift_Pupil_all, (R >= r -.5) & (R < r +.5)].std()
            poly_corono_shift_Pupil_prf_avg[ishift_Pupil_all] = np.vectorize(f_poly_cor_shift_Pupil_avg)(r)
            poly_corono_shift_Pupil_prf_std[ishift_Pupil_all] = np.vectorize(f_poly_cor_shift_Pupil_std)(r)


#%%
if test_shift_LyotStop:
        
    # definition of the array profiles for the direct image
    poly_direct_shift_LyotStop_prf_avg = np.zeros((nshift_LyotStop**2, nImg2dbis//2))
    poly_direct_shift_LyotStop_prf_std = np.zeros((nshift_LyotStop**2, nImg2dbis//2))

    # definition of the array profiles for the coronagraphic image
    poly_corono_shift_LyotStop_prf_avg = np.zeros((nshift_LyotStop**2, nImg2dbis//2))
    poly_corono_shift_LyotStop_prf_std = np.zeros((nshift_LyotStop**2, nImg2dbis//2))

    for ishift_LyotStop_x, shift_LyotStop_x in enumerate(shift_LyotStop_x_t):
        for ishift_LyotStop_y, shift_LyotStop_y in enumerate(shift_LyotStop_y_t):
            
            ishift_LyotStop_all = nshift_LyotStop*ishift_LyotStop_x + ishift_LyotStop_y

        
            # computation of the average and standard deviation intensity profiles for direct image 
            f_poly_dir_shift_LyotStop_avg = lambda r : poly_direct_image1_shift_LyotStop[ishift_LyotStop_all, (R >= r -.5) & (R < r +.5)].mean()
            f_poly_dir_shift_LyotStop_std = lambda r : poly_direct_image1_shift_LyotStop[ishift_LyotStop_all, (R >= r -.5) & (R < r +.5)].std()
            poly_direct_shift_LyotStop_prf_avg[ishift_LyotStop_all] = np.vectorize(f_poly_dir_shift_LyotStop_avg)(r)
            poly_direct_shift_LyotStop_prf_std[ishift_LyotStop_all] = np.vectorize(f_poly_dir_shift_LyotStop_std)(r)
        
            # computation of the average and standard deviation intensity profiles for coronagraphic image 
            f_poly_cor_shift_LyotStop_avg = lambda r : poly_corono_image1_shift_LyotStop[ishift_LyotStop_all, (R >= r -.5) & (R < r +.5)].mean()
            f_poly_cor_shift_LyotStop_std = lambda r : poly_corono_image1_shift_LyotStop[ishift_LyotStop_all, (R >= r -.5) & (R < r +.5)].std()
            poly_corono_shift_LyotStop_prf_avg[ishift_LyotStop_all] = np.vectorize(f_poly_cor_shift_LyotStop_avg)(r)
            poly_corono_shift_LyotStop_prf_std[ishift_LyotStop_all] = np.vectorize(f_poly_cor_shift_LyotStop_std)(r)
            
#%%
if test_scale_Pupil:
        
    # definition of the array profiles for the direct image
    poly_direct_scale_Pupil_prf_avg = np.zeros((nscale_Pupil, nImg2dbis//2))
    poly_direct_scale_Pupil_prf_std = np.zeros((nscale_Pupil, nImg2dbis//2))

    # definition of the array profiles for the coronagraphic image
    poly_corono_scale_Pupil_prf_avg = np.zeros((nscale_Pupil, nImg2dbis//2))
    poly_corono_scale_Pupil_prf_std = np.zeros((nscale_Pupil, nImg2dbis//2))

    for iscale_Pupil, scale_Pupil in enumerate(scale_Pupil_t):
            
            scale_Pupil_all = 1. + scale_Pupil/nPup0

        
            # computation of the average and standard deviation intensity profiles for direct image 
            f_poly_dir_scale_Pupil_avg = lambda r : poly_direct_image1_scale_Pupil[iscale_Pupil, (R >= r -.5) & (R < r +.5)].mean()
            f_poly_dir_scale_Pupil_std = lambda r : poly_direct_image1_scale_Pupil[iscale_Pupil, (R >= r -.5) & (R < r +.5)].std()
            poly_direct_scale_Pupil_prf_avg[iscale_Pupil] = np.vectorize(f_poly_dir_scale_Pupil_avg)(r)
            poly_direct_scale_Pupil_prf_std[iscale_Pupil] = np.vectorize(f_poly_dir_scale_Pupil_std)(r)
        
            # computation of the average and standard deviation intensity profiles for coronagraphic image 
            f_poly_cor_scale_Pupil_avg = lambda r : poly_corono_image1_scale_Pupil[iscale_Pupil, (R >= r -.5) & (R < r +.5)].mean()
            f_poly_cor_scale_Pupil_std = lambda r : poly_corono_image1_scale_Pupil[iscale_Pupil, (R >= r -.5) & (R < r +.5)].std()
            poly_corono_scale_Pupil_prf_avg[iscale_Pupil] = np.vectorize(f_poly_cor_scale_Pupil_avg)(r)
            poly_corono_scale_Pupil_prf_std[iscale_Pupil] = np.vectorize(f_poly_cor_scale_Pupil_std)(r)

#%%
if test_rotate_Pupil:
        
    # definition of the array profiles for the direct image
    poly_direct_rotate_Pupil_prf_avg = np.zeros((nrotate_Pupil, nImg2dbis//2))
    poly_direct_rotate_Pupil_prf_std = np.zeros((nrotate_Pupil, nImg2dbis//2))

    # definition of the array profiles for the coronagraphic image
    poly_corono_rotate_Pupil_prf_avg = np.zeros((nrotate_Pupil, nImg2dbis//2))
    poly_corono_rotate_Pupil_prf_std = np.zeros((nrotate_Pupil, nImg2dbis//2))

    for irotate_Pupil, rotate_Pupil in enumerate(rotate_Pupil_t):
        
            # computation of the average and standard deviation intensity profiles for direct image 
            f_poly_dir_rotate_Pupil_avg = lambda r : poly_direct_image1_rotate_Pupil[irotate_Pupil, (R >= r -.5) & (R < r +.5)].mean()
            f_poly_dir_rotate_Pupil_std = lambda r : poly_direct_image1_rotate_Pupil[irotate_Pupil, (R >= r -.5) & (R < r +.5)].std()
            poly_direct_rotate_Pupil_prf_avg[irotate_Pupil] = np.vectorize(f_poly_dir_rotate_Pupil_avg)(r)
            poly_direct_rotate_Pupil_prf_std[irotate_Pupil] = np.vectorize(f_poly_dir_rotate_Pupil_std)(r)
        
            # computation of the average and standard deviation intensity profiles for coronagraphic image 
            f_poly_cor_rotate_Pupil_avg = lambda r : poly_corono_image1_rotate_Pupil[irotate_Pupil, (R >= r -.5) & (R < r +.5)].mean()
            f_poly_cor_rotate_Pupil_std = lambda r : poly_corono_image1_rotate_Pupil[irotate_Pupil, (R >= r -.5) & (R < r +.5)].std()
            poly_corono_rotate_Pupil_prf_avg[irotate_Pupil] = np.vectorize(f_poly_cor_rotate_Pupil_avg)(r)
            poly_corono_rotate_Pupil_prf_std[irotate_Pupil] = np.vectorize(f_poly_cor_rotate_Pupil_std)(r)


#%%
"""
### computation of the averaged intensity profiles in monochromatic light
"""
# definition of the array profiles for the direct image
mono_direct_prf_avg = np.zeros((corono0.nlam, nImg2dbis//2))
mono_direct_prf_std = np.zeros((corono0.nlam, nImg2dbis//2))

# definition of the array profiles for the coronagraphic image
mono_corono_prf_avg = np.zeros((corono0.nlam, nImg2dbis//2))
mono_corono_prf_std = np.zeros((corono0.nlam, nImg2dbis//2))

# computation of the average and standard deviation intensity profiles for direct image 
for ilam in range(corono0.nlam):
    f_mono_dir_avg = lambda r : mono_direct_image1[ilam, (R >= r -.5) & (R < r +.5)].mean()
    f_mono_dir_std = lambda r : mono_direct_image1[ilam, (R >= r -.5) & (R < r +.5)].std()
    mono_direct_prf_avg[ilam] = np.vectorize(f_mono_dir_avg)(r)
    mono_direct_prf_std[ilam] = np.vectorize(f_mono_dir_std)(r)

# computation of the average and standard deviation intensity profiles for coronagraphic image
for ilam in range(corono0.nlam): 
    f_mono_cor_avg = lambda r : mono_corono_image1[ilam, (R >= r -.5) & (R < r +.5)].mean()
    f_mono_cor_std = lambda r : mono_corono_image1[ilam, (R >= r -.5) & (R < r +.5)].std()
    mono_corono_prf_avg[ilam] = np.vectorize(f_mono_cor_avg)(r)
    mono_corono_prf_std[ilam] = np.vectorize(f_mono_cor_std)(r)
    
# if test_shift:
#     # definition of the array profiles for the direct image
#     mono_direct_shift_prf_avg = np.zeros((corono0.nlam, nImg2dbis//2))
#     mono_direct_shift_prf_std = np.zeros((corono0.nlam, nImg2dbis//2))

#     # definition of the array profiles for the coronagraphic image
#     mono_corono_shift_prf_avg = np.zeros((corono0.nlam, nImg2dbis//2))
#     mono_corono_shift_prf_std = np.zeros((corono0.nlam, nImg2dbis//2))
    
#     # computation of the average and standard deviation intensity profiles for direct image 
#     for ilam in range(corono0_shift.nlam):
#         f_mono_dir_shift_avg = lambda r : mono_direct_image1_shift[ilam, (R >= r -.5) & (R < r +.5)].mean()
#         f_mono_dir_shift_std = lambda r : mono_direct_image1_shift[ilam, (R >= r -.5) & (R < r +.5)].std()
#         mono_direct_shift_prf_avg[ilam] = np.vectorize(f_mono_dir_shift_avg)(r)
#         mono_direct_shift_prf_std[ilam] = np.vectorize(f_mono_dir_shift_std)(r)

#     # computation of the average and standard deviation intensity profiles for coronagraphic image
#     for ilam in range(corono0_shift.nlam): 
#         f_mono_cor_shift_avg = lambda r : mono_corono_image1_shift[ilam, (R >= r -.5) & (R < r +.5)].mean()
#         f_mono_cor_shift_std = lambda r : mono_corono_image1_shift[ilam, (R >= r -.5) & (R < r +.5)].std()
#         mono_corono_shift_prf_avg[ilam] = np.vectorize(f_mono_cor_shift_avg)(r)
#         mono_corono_shift_prf_std[ilam] = np.vectorize(f_mono_cor_shift_std)(r)

#%% image plot
"""
### Display of the direct images
"""
fname = fname_gen + '_direct_image.pdf'
fpath = fdir_pdf / fname

fig = plt.figure(10)
plt.clf()
im = plt.imshow(np.log10(poly_direct_image1), vmin = -10, vmax = 0, cmap = cm.inferno)
plt.title('Apod1 - direct image')
cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.70])
fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
plt.savefig(str(fpath))

# if test_shift:
#     fig = plt.figure(12)
#     plt.clf()
#     im = plt.imshow(np.log10(poly_direct_image1_shift), vmin = -10, vmax = 0, cmap = cm.inferno)
#     plt.title('Apod1 - direct image (shift)')
#     cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.70])
#     fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
    

#%% image plot
"""
### Display of the coronagraphic images
"""
fname = fname_gen + '_apodized_image.pdf'
fpath = fdir_pdf / fname

fig = plt.figure(11)
plt.clf()
im = plt.imshow(np.log10(poly_corono_image1), vmin = -8, vmax = -3, cmap = cm.inferno)
plt.title('Apod1 - apodized image')
cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.70])
fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
plt.savefig(str(fpath))

if test_shift_LyotStop:
    fname = fname_gen + '_apodized_image_shift.pdf'
    fpath = fdir_pdf / fname
    
    
    fig = plt.figure(13)
    plt.clf()
    im = plt.imshow(np.log10(poly_corono_image1_shift_LyotStop[ishift_LyotStop_all0]), vmin = -8, vmax = -3, cmap = cm.inferno)
    plt.title('Apod1 - apodized image (shift)')
    cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.70])
    fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
    plt.savefig(str(fpath))

#%% Intensity profiles of the direct and coronagraphic images
"""
### Display of the intensity profiles of the coronagraphic images in broadband light (shifted Pupil)
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_broadband_shift_Pupil.pdf'
fpath = fdir_pdf / fname

plt.figure(19)
plt.clf()
plt.title('Radial intensity profiles of the images')

if corono_name == 'SP':
    plt.semilogy(xi2d,poly_corono_image1[nImg2dbis//2,nImg2dbis//2:]/poly_corono_image1.max(),label=solver)
else:
    plt.semilogy(xi2d,poly_corono_image1[nImg2dbis//2,nImg2dbis//2:]/poly_direct_image1.max(),label=solver) 
    
if test_shift_Pupil:
    if corono_name == 'SP':
        plt.semilogy(xi2d,poly_corono_image1_shift_Pupil[ishift_Pupil_all0, nImg2dbis//2,nImg2dbis//2:]/poly_corono_image1.max(),label=solver+ ' shift', ls=':')
    else:
        plt.semilogy(xi2d,poly_corono_image1_shift_Pupil[ishift_Pupil_all0, nImg2dbis//2,nImg2dbis//2:]/poly_direct_image1.max(),label=solver +' shift', ls=':') 
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, color='r', linestyle='--')
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(1e-13, 2e0)
plt.legend()
plt.tight_layout()
plt.savefig(str(fpath))


#%% Intensity profiles of the direct and coronagraphic images
"""
### Display of the intensity profiles of the coronagraphic images in broadband light (shifted Lyot Stop)
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_broadband_shift_LyotStop.pdf'
fpath = fdir_pdf / fname

plt.figure(20)
plt.clf()
plt.title('Radial intensity profiles of the images')

if corono_name == 'SP':
    plt.semilogy(xi2d,poly_corono_image1[nImg2dbis//2,nImg2dbis//2:]/poly_corono_image1.max(),label=solver)
else:
    plt.semilogy(xi2d,poly_corono_image1[nImg2dbis//2,nImg2dbis//2:]/poly_direct_image1.max(),label=solver) 
    
if test_shift_LyotStop:
    if corono_name == 'SP':
        plt.semilogy(xi2d,poly_corono_image1_shift_LyotStop[ishift_LyotStop_all0, nImg2dbis//2,nImg2dbis//2:]/poly_corono_image1.max(),label=solver+ ' shift', ls=':')
    else:
        plt.semilogy(xi2d,poly_corono_image1_shift_LyotStop[ishift_LyotStop_all0, nImg2dbis//2,nImg2dbis//2:]/poly_direct_image1.max(),label=solver +' shift', ls=':') 
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, color='r', linestyle='--')
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(1e-13, 2e0)
plt.legend()
plt.tight_layout()
plt.savefig(str(fpath))


#%% Intensity profiles of the direct and coronagraphic images
"""
### Display of the intensity profiles of the coronagraphic images in broadband light (scaled Pupil)
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_broadband_scale_Pupil.pdf'
fpath = fdir_pdf / fname

plt.figure(21)
plt.clf()
plt.title('Radial intensity profiles of the images')

if corono_name == 'SP':
    plt.semilogy(xi2d,poly_corono_image1[nImg2dbis//2,nImg2dbis//2:]/poly_corono_image1.max(),label=solver)
else:
    plt.semilogy(xi2d,poly_corono_image1[nImg2dbis//2,nImg2dbis//2:]/poly_direct_image1.max(),label=solver) 
    
if test_scale_Pupil:
    iscale_Pupil_all0 = nscale_Pupil-1
    if corono_name == 'SP':
        plt.semilogy(xi2d,poly_corono_image1_scale_Pupil[iscale_Pupil_all0, nImg2dbis//2,nImg2dbis//2:]/poly_corono_image1.max(),label=solver+ ' scale', ls=':')
    else:
        plt.semilogy(xi2d,poly_corono_image1_scale_Pupil[iscale_Pupil_all0, nImg2dbis//2,nImg2dbis//2:]/poly_direct_image1.max(),label=solver +' scale', ls=':') 
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, color='r', linestyle='--')
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(1e-13, 2e0)
plt.legend()
plt.tight_layout()
plt.savefig(str(fpath))

#%% Intensity profiles of the direct and coronagraphic images
"""
### Display of the intensity profiles of the coronagraphic images in broadband light (rotated Pupil)
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_broadband_rotate_Pupil.pdf'
fpath = fdir_pdf / fname

plt.figure(22)
plt.clf()
plt.title('Radial intensity profiles of the images')

if corono_name == 'SP':
    plt.semilogy(xi2d,poly_corono_image1[nImg2dbis//2,nImg2dbis//2:]/poly_corono_image1.max(),label=solver)
else:
    plt.semilogy(xi2d,poly_corono_image1[nImg2dbis//2,nImg2dbis//2:]/poly_direct_image1.max(),label=solver) 
    
if test_rotate_Pupil:
    irotate_Pupil_all0 = nrotate_Pupil-1
    if corono_name == 'SP':
        plt.semilogy(xi2d,poly_corono_image1_rotate_Pupil[irotate_Pupil_all0, nImg2dbis//2,nImg2dbis//2:]/poly_corono_image1.max(),label=solver+ ' scale', ls=':')
    else:
        plt.semilogy(xi2d,poly_corono_image1_rotate_Pupil[irotate_Pupil_all0, nImg2dbis//2,nImg2dbis//2:]/poly_direct_image1.max(),label=solver +' scale', ls=':') 
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, color='r', linestyle='--')
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(1e-13, 2e0)
plt.legend()
plt.tight_layout()
plt.savefig(str(fpath))

#%%
"""
### Display of the intensity profiles of the coronagraphic images in monochromatic light
"""
values = range(nlambis)
colors = plt.cm.rainbow(np.linspace(0,1,nlambis))

plt.figure(23)
plt.clf()
plt.title('Radial intensity profiles of the images')

for ilam in range(corono0.nlam):
    if corono_name == 'SP':
        plt.semilogy(xi2d,mono_corono_image1[ilam, nImg2dbis//2,nImg2dbis//2:]/mono_corono_image1.max(), '-',
                    label=r'{0:.2f}$\lambda_0$'.format(corono0.lam_t[ilam]),
                    color = colors[ilam])
    else:
        plt.semilogy(xi2d,mono_corono_image1[ilam, nImg2dbis//2,nImg2dbis//2:], 
                    '-',
                    label=r'{0:.2f}$\lambda_0$'.format(corono0.lam_t[ilam]),  
                    color = colors[ilam])

# if test_shift:
#     for ilam in range(corono0.nlam):
#         if corono_name == 'SP':
#             plt.semilogy(xi2d,mono_corono_image1_shift[ilam, nImg2dbis//2,nImg2dbis//2:]/mono_corono_image1_shift.max(), ':',
#                         label=r'{0:.2f}$\lambda_0$'.format(corono0_shift.lam_t[ilam]),
#                         color = colors[ilam])
#         else:
#             plt.semilogy(xi2d,mono_corono_image1_shift[ilam, nImg2dbis//2,nImg2dbis//2:], 
#                         ':',
#                         label=r'{0:.2f}$\lambda_0$'.format(corono0_shift.lam_t[ilam]) + ' shift',  
#                         color = colors[ilam])    

plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, color='r', linestyle='--')
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(ylim_min0, ylim_max0)
plt.legend()
plt.tight_layout()

#%%
"""
### Display of the averaged intensity profiles of the coronagraphic images in broadband light (shifted Pupil)
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_broadband_avg_shift_Pupil.pdf'
fpath = fdir_pdf / fname
fname_png = fname_gen + '_intensity_profiles_broadband_avg_shift_Pupil.png'
fpath_png = fdir_pdf / fname_png

plt.figure(29)
plt.clf()
plt.title('Averaged intensity profiles of the images')

colortest = 'C1'
if np.abs(rMask-rMask0) > 0.001:
    colortest = 'C2'

values_shift_Pupil = range(nshift_Pupil)
colors_shift_Pupil = plt.cm.rainbow_r(np.linspace(0,2,nshift_Pupil))
shift_Pupil_y_t_str = [f'{100*i/nPup0:.2f}' for i in shift_Pupil_y_t[nshift_Pupil//2:]]

# plt.semilogy(r_lamD,poly_corono_prf_avg,label=f'rMask={rMask:.3f}$\lambda_0$/D', color=colortest)

# if test_shift_Pupil:
#     plt.semilogy(r_lamD,poly_corono_shift_Pupil_prf_avg[ishift_Pupil_all0],label=solver + ' shift', ls=':')



if test_shift_Pupil:
    ishift_Pupil_x = nshift_Pupil//2
    for ishift_Pupil_y, shift_Pupil_y in enumerate(shift_Pupil_y_t[nshift_Pupil//2:]):
            
        ishift_Pupil_all = nshift_Pupil*ishift_Pupil_x + ishift_Pupil_y
        plt.semilogy(r_lamD,poly_corono_shift_Pupil_prf_avg[ishift_Pupil_all],label=shift_Pupil_y_t_str[ishift_Pupil_y] + '%', 
                     color=colors_shift_Pupil[ishift_Pupil_y])
        
else:
    plt.semilogy(r_lamD,poly_corono_prf_avg,label=f'no shift', color='k')
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, linestyle='--', color=colortest)
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(ylim_min0, ylim_max0)
plt.legend(title="Shift in pupil diameter", loc=1)
plt.tight_layout()
plt.savefig(str(fpath))
plt.savefig(str(fpath_png), transparent=True)




#%%
"""
### Display of the averaged intensity profiles of the coronagraphic images in broadband light (shifted Lyot Stop)
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_broadband_avg_shift_LyotStop.pdf'
fpath = fdir_pdf / fname
fname_png = fname_gen + '_intensity_profiles_broadband_avg_shift_LyotStop.png'
fpath_png = fdir_pdf / fname_png

plt.figure(30)
plt.clf()
plt.title('Averaged intensity profiles of the images')

colortest = 'C1'
if np.abs(rMask-rMask0) > 0.001:
    colortest = 'C2'

values_shift_LyotStop = range(nshift_LyotStop)
colors_shift_LyotStop = plt.cm.rainbow_r(np.linspace(0,2,nshift_LyotStop))
shift_LyotStop_y_t_str = [f'{100*i/nPup0:.2f}' for i in shift_LyotStop_y_t[nshift_LyotStop//2:]]

# plt.semilogy(r_lamD,poly_corono_prf_avg,label=f'rMask={rMask:.3f}$\lambda_0$/D', color=colortest)

# if test_shift_LyotStop:
#     plt.semilogy(r_lamD,poly_corono_shift_LyotStop_prf_avg[ishift_LyotStop_all0],label=solver + ' shift', ls=':')

if test_shift_LyotStop:
    ishift_LyotStop_x = nshift_Pupil//2
    for ishift_LyotStop_y, shift_LyotStop_y in enumerate(shift_LyotStop_y_t[nshift_LyotStop//2:]):
            
        ishift_LyotStop_all = nshift_LyotStop*ishift_LyotStop_x + ishift_LyotStop_y
        plt.semilogy(r_lamD,poly_corono_shift_LyotStop_prf_avg[ishift_LyotStop_all],label=shift_LyotStop_y_t_str[ishift_LyotStop_y] + '%', 
                     color=colors_shift_LyotStop[ishift_LyotStop_y])
        
else:
    plt.semilogy(r_lamD,poly_corono_prf_avg,label=f'no shift', color='k')
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, linestyle='--', color=colortest)
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(ylim_min0, ylim_max0)
plt.legend(title="Shift in pupil diameter", loc=1)
plt.tight_layout()
plt.savefig(str(fpath))
plt.savefig(str(fpath_png), transparent=True)

#%%
"""
### Display of the averaged intensity profiles of the coronagraphic images in broadband light (scaled Pupil)
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_broadband_avg_scale_Pupil.pdf'
fpath = fdir_pdf / fname
fname_png = fname_gen + '_intensity_profiles_broadband_avg_scale_Pupil.png'
fpath_png = fdir_pdf / fname_png

plt.figure(31)
plt.clf()
plt.title('Averaged intensity profiles of the images')

colortest = 'C1'
if np.abs(rMask-rMask0) > 0.001:
    colortest = 'C2'

values_scale_Pupil = range(nscale_Pupil)
colors_scale_Pupil = plt.cm.rainbow_r(np.linspace(0,1,nscale_Pupil))
scale_Pupil_t_str = [f'{1+i/nPup0:.3f}' for i in scale_Pupil_t]

# plt.semilogy(r_lamD,poly_corono_prf_avg,label=f'rMask={rMask:.3f}$\lambda_0$/D', color=colortest)

# if test_shift_Pupil:
#     plt.semilogy(r_lamD,poly_corono_shift_Pupil_prf_avg[ishift_Pupil_all0],label=solver + ' shift', ls=':')



if test_scale_Pupil:

    for iscale_Pupil, scale_Pupil in enumerate(scale_Pupil_t):
            
        scale_Pupil_all = 1. + scale_Pupil/nPup0
        plt.semilogy(r_lamD,poly_corono_scale_Pupil_prf_avg[iscale_Pupil],label=scale_Pupil_t_str[iscale_Pupil], 
                     color=colors_scale_Pupil[iscale_Pupil])
        
else:
    plt.semilogy(r_lamD,poly_corono_prf_avg,label=f'no scaling', color='k')
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, linestyle='--', color=colortest)
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(ylim_min0, ylim_max0)
plt.legend(title="Pupil diameter scaling factor", loc=1)
plt.tight_layout()
plt.savefig(str(fpath))
plt.savefig(str(fpath_png), transparent=True)

#%%
"""
### Display of the averaged intensity profiles of the coronagraphic images in broadband light (rotated Pupil)
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_broadband_avg_rotate_Pupil.pdf'
fpath = fdir_pdf / fname
fname_png = fname_gen + '_intensity_profiles_broadband_avg_rotate_Pupil.png'
fpath_png = fdir_pdf / fname_png

plt.figure(32)
plt.clf()
plt.title('Averaged intensity profiles of the images')

colortest = 'C1'
if np.abs(rMask-rMask0) > 0.001:
    colortest = 'C2'

values_rotate_Pupil = range(nrotate_Pupil)
colors_rotate_Pupil = plt.cm.rainbow_r(np.linspace(0,1,nrotate_Pupil))
rotate_Pupil_t_str = [f'{i:.1f}' for i in rotate_Pupil_t]

# plt.semilogy(r_lamD,poly_corono_prf_avg,label=f'rMask={rMask:.3f}$\lambda_0$/D', color=colortest)

# if test_shift_Pupil:
#     plt.semilogy(r_lamD,poly_corono_shift_Pupil_prf_avg[ishift_Pupil_all0],label=solver + ' shift', ls=':')



if test_rotate_Pupil:

    for irotate_Pupil, rotate_Pupil in enumerate(rotate_Pupil_t):
            
        rotate_Pupil_all = 1. + rotate_Pupil/nPup0
        plt.semilogy(r_lamD,poly_corono_rotate_Pupil_prf_avg[irotate_Pupil],label=rotate_Pupil_t_str[irotate_Pupil], 
                     color=colors_rotate_Pupil[irotate_Pupil])
        
else:
    plt.semilogy(r_lamD,poly_corono_prf_avg,label=f'no rotation', color='k')
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, linestyle='--', color=colortest)
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized intensity in log scale')
plt.ylim(ylim_min0, ylim_max0)
plt.legend(title=r"Pupil rotating angle ($^\circ$)", loc=1)
plt.tight_layout()
plt.savefig(str(fpath))
plt.savefig(str(fpath_png), transparent=True)




#%%
"""
### Display of the averaged intensity profiles of the coronagraphic images in monochromatic light
"""
xi2d = corono0.xi2d
if nImg2dbis%2 == 0:
    xi2d = corono0.xi2d_ctr

nImg2d = corono0.params['nImg2d']
fname = fname_gen + '_intensity_profiles_monochromatic_avg.pdf'
fpath = fdir_pdf / fname

plt.figure(33)
plt.clf()
plt.title('Averaged intensity profiles of the images')

for ilam in range(corono0.nlam):
    plt.semilogy(r_lamD, mono_corono_prf_avg[ilam],
                 label=r'{0:.2f}$\lambda_0$'.format(corono0.lam_t[ilam]),  color = colors[ilam])
    
# if test_shift:
#     for ilam in range(corono0.nlam):
#         plt.semilogy(r_lamD, mono_corono_shift_prf_avg[ilam],
#                      label=r'{0:.2f}$\lambda_0$'.format(corono0_shift.lam_t[ilam]) + ' shift',  color = colors[ilam], ls=':')
    
plt.axvline(x=corono0.rMask, ymin=-12, ymax =2, linewidth=1, color='r', linestyle='--')
plt.axvline(x=corono0.rho0, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axvline(x=corono0.rho1, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
plt.axhline(10**(-cDarkHole), xmin=corono0.xi.min(), xmax=corono0.xi.max(), linewidth=1, color='k', linestyle='--')
plt.xlabel(r'Angular separation in $\lambda_0$/D')
plt.ylabel('Normalized averaged intensity in log scale')
plt.ylim(ylim_min0, ylim_max0)
plt.legend()
plt.tight_layout()
plt.savefig(str(fpath))

#%%
"""
### contrast estimation for Pupil shift
"""
if test_shift_Pupil:
    colors_shifts = plt.cm.rainbow(np.linspace(0,1,2))
    ls_shifts = ["-", "--"]
    
    
    fname = fname_gen + '_shift_Pupil_contrast.pdf'
    fpath = fdir_pdf / fname
    
    plot_lines = []
    
    plt.figure(34, (8, 4.5))
    plt.clf()    
    
    
    l1, = plt.semilogy(np.asarray(shift_Pupil_t)*100/nPup0, poly_corono_image1_shift_Pupil_avg_resbis_t,
                color = colortest, ls ='--')
    l2, = plt.semilogy(np.asarray(shift_Pupil_t)*100/nPup0, poly_corono_image1_shift_Pupil_avg_rester_t,
                color = colortest, ls ='-')
    
    
    plt.xlabel('Pupil shift in % of pupil diameter along x-axis')
    plt.ylabel(r'Averaged intensity in log scale')
    #plt.axvline(x=(corono3.lam0-bw/2)*wv*1e6, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
    #plt.axvline(x=(corono3.lam0+bw/2)*wv*1e6, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
    plt.axhline(10**(-cDarkHole+2), xmin=0, xmax=1,
               linewidth=1, color='k', linestyle='--')    
    plt.axhline(10**(-cDarkHole), xmin=0, xmax=1, 
               linewidth=1, color='k', linestyle='--')    
    #plt.xlim((corono3.lam0-corono3.bw/2)*wv*1e6, (corono3.lam0+corono3.bw/2)*wv*1e6)
    plt.ylim(3e-8, 3e-3)  
    #plt.title(r'Mean intensity in broadband light', fontsize=14)
    plt.grid(True,which="both",ls="--")
    

    plt.legend([l1,l2], [r'{0:.1f} $\lambda_0/D$'.format(sepbis), r'{0:.1f} $\lambda_0/D$'.format(septer)], loc=4, title='')
    
    plt.tight_layout()
    plt.savefig(str(fpath), transparent=True)

#%%
"""
### contrast estimation for Lyot Stop shift
"""
if test_shift_LyotStop:
    colors_shifts = plt.cm.rainbow(np.linspace(0,1,2))
    ls_shifts = ["-", "--"]
    
    
    fname = fname_gen + '_shift_LyotStop_contrast.pdf'
    fpath = fdir_pdf / fname
    
    plot_lines = []
    
    plt.figure(35, (8, 4.5))
    plt.clf()    
    
    
    l1, = plt.semilogy(np.asarray(shift_LyotStop_t)*100/nPup0, poly_corono_image1_shift_LyotStop_avg_resbis_t,
                color = colortest, ls ='--')
    l2, = plt.semilogy(np.asarray(shift_LyotStop_t)*100/nPup0, poly_corono_image1_shift_LyotStop_avg_rester_t,
                color = colortest, ls ='-')
    
    
    plt.xlabel('Lyot Stop shift in % of pupil diameter along x-axis')
    plt.ylabel(r'Averaged intensity in log scale')
    #plt.axvline(x=(corono3.lam0-bw/2)*wv*1e6, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
    #plt.axvline(x=(corono3.lam0+bw/2)*wv*1e6, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
    plt.axhline(10**(-cDarkHole+2), xmin=0, xmax=1,
               linewidth=1, color='k', linestyle='--')    
    plt.axhline(10**(-cDarkHole), xmin=0, xmax=1, 
               linewidth=1, color='k', linestyle='--')    
    #plt.xlim((corono3.lam0-corono3.bw/2)*wv*1e6, (corono3.lam0+corono3.bw/2)*wv*1e6)
    plt.ylim(3e-8, 3e-3)  
    #plt.title(r'Mean intensity in broadband light', fontsize=14)
    plt.grid(True,which="both",ls="--")
    

    plt.legend([l1,l2], [r'{0:.1f} $\lambda_0/D$'.format(sepbis), r'{0:.1f} $\lambda_0/D$'.format(septer)], loc=4, title='')
    
    plt.tight_layout()
    plt.savefig(str(fpath), transparent=True)

#%%
"""
### contrast estimation for Pupil scale
"""
if test_scale_Pupil:
    colors_scales = plt.cm.rainbow(np.linspace(0,1,2))
    ls_scales = ["-", "--"]
    
    
    fname = fname_gen + '_scale_Pupil_contrast.pdf'
    fpath = fdir_pdf / fname
    
    plot_lines = []
    
    plt.figure(36, (8, 4.5))
    plt.clf()    
    
    
    l1, = plt.semilogy((1+np.asarray(scale_Pupil_t)/nPup0), poly_corono_image1_scale_Pupil_avg_resbis_t,
                color = colortest, ls ='--', marker ='x')
    l2, = plt.semilogy((1+np.asarray(scale_Pupil_t)/nPup0), poly_corono_image1_scale_Pupil_avg_rester_t,
                color = colortest, ls ='-', marker ='x')
    
    
    plt.xlabel('Pupil diameter scaling factor')
    plt.ylabel(r'Averaged intensity in log scale')
    #plt.axvline(x=(corono3.lam0-bw/2)*wv*1e6, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
    #plt.axvline(x=(corono3.lam0+bw/2)*wv*1e6, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
    plt.axhline(10**(-cDarkHole+2), xmin=0, xmax=1,
               linewidth=1, color='k', linestyle='--')    
    plt.axhline(10**(-cDarkHole), xmin=0, xmax=1, 
               linewidth=1, color='k', linestyle='--')    
    #plt.xlim((corono3.lam0-corono3.bw/2)*wv*1e6, (corono3.lam0+corono3.bw/2)*wv*1e6)
    
    scale_Pupil_t_str = [f'{(1+i/nPup0):.3f}' for i in scale_Pupil_t]
    plt.xticks(1+np.asarray(scale_Pupil_t)/nPup0, labels=scale_Pupil_t_str)
    
    plt.ylim(3e-8, 3e-3)  
    #plt.title(r'Mean intensity in broadband light', fontsize=14)
    plt.grid(True,which="both",ls="--")
    

    plt.legend([l1,l2], [r'{0:.1f} $\lambda_0/D$'.format(sepbis), r'{0:.1f} $\lambda_0/D$'.format(septer)], loc=4, title='')
    
    plt.tight_layout()
    plt.savefig(str(fpath), transparent=True)


#%%
"""
### contrast estimation for Pupil rotation
"""
if test_rotate_Pupil:
    colors_rotates = plt.cm.rainbow(np.linspace(0,1,2))
    ls_rotates = ["-", "--"]
    
    
    fname = fname_gen + '_rotate_Pupil_contrast.pdf'
    fpath = fdir_pdf / fname
    
    plot_lines = []
    
    plt.figure(37, (8, 4.5))
    plt.clf()    
    
    
    l1, = plt.semilogy((1+np.asarray(rotate_Pupil_t)/nPup0), poly_corono_image1_rotate_Pupil_avg_resbis_t,
                color = colortest, ls ='--', marker ='x')
    l2, = plt.semilogy((1+np.asarray(rotate_Pupil_t)/nPup0), poly_corono_image1_rotate_Pupil_avg_rester_t,
                color = colortest, ls ='-', marker ='x')
    
    
    plt.xlabel(r'Pupil rotating angle ($^\circ$)')
    plt.ylabel(r'Averaged intensity in log scale')
    #plt.axvline(x=(corono3.lam0-bw/2)*wv*1e6, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
    #plt.axvline(x=(corono3.lam0+bw/2)*wv*1e6, ymin=-12, ymax =2, linewidth=1, color='b', linestyle='--')
    plt.axhline(10**(-cDarkHole+2), xmin=0, xmax=1,
               linewidth=1, color='k', linestyle='--')    
    plt.axhline(10**(-cDarkHole), xmin=0, xmax=1, 
               linewidth=1, color='k', linestyle='--')    
    #plt.xlim((corono3.lam0-corono3.bw/2)*wv*1e6, (corono3.lam0+corono3.bw/2)*wv*1e6)
    
    rotate_Pupil_t_str = [f'{i:.1f}' for i in rotate_Pupil_t]
    plt.xticks(1+np.asarray(rotate_Pupil_t)/nPup0, labels=rotate_Pupil_t_str)
    
    plt.ylim(3e-8, 3e-3)  
    #plt.title(r'Mean intensity in broadband light', fontsize=14)
    plt.grid(True,which="both",ls="--")
    

    plt.legend([l1,l2], [r'{0:.1f} $\lambda_0/D$'.format(sepbis), r'{0:.1f} $\lambda_0/D$'.format(septer)], loc=4, title='')
    
    plt.tight_layout()
    plt.savefig(str(fpath), transparent=True)


#%%
"""
### Display of the coronagraphic images for all the Pupil shift
"""
if test_shift_Pupil:
    #poly_corono_image1_shift_all = poly_corono_image1_shift.reshape((nImg2dbis*nshift, nImg2dbis*nshift))
    poly_corono_image1_shift_Pupil_all = np.zeros((nImg2dbis*nshift_Pupil, nImg2dbis*nshift_Pupil))
    
    for ishift_Pupil_x, shift_Pupil_x in enumerate(shift_Pupil_x_t):
        for ishift_Pupil_y, shift_Pupil_y in enumerate(shift_Pupil_y_t):
            
            ishift_Pupil_all = nshift_Pupil*ishift_Pupil_x + ishift_Pupil_y
            
            beg_x = ishift_Pupil_x*nImg2dbis
            end_x = (ishift_Pupil_x+1)*nImg2dbis
            beg_y = ishift_Pupil_y*nImg2dbis
            end_y = (ishift_Pupil_y+1)*nImg2dbis
            poly_corono_image1_shift_Pupil_all[beg_x:end_x, beg_y:end_y]= poly_corono_image1_shift_Pupil[ishift_Pupil_all]
    
    
    fname = fname_gen + '_apodized_image_shift_Pupil_all.pdf'
    fpath = fdir_pdf / fname
    
    
    shift_Pupil_x_t_str = [f'{100*i/nPup0:.2f}' for i in shift_Pupil_x_t]
    shift_Pupil_y_t_str = [f'{100*i/nPup0:.2f}' for i in shift_Pupil_y_t]
    
    fig = plt.figure(40, (14, 9))
    plt.clf()
    im = plt.imshow(np.log10(poly_corono_image1_shift_Pupil_all), vmin = -8, vmax = -3, cmap = cm.inferno, origin='lower')
    plt.xticks(nImg2dbis//2+nImg2dbis*np.arange(len(shift_Pupil_x_t)), labels=shift_Pupil_x_t_str)
    plt.yticks(nImg2dbis//2+nImg2dbis*np.arange(len(shift_Pupil_y_t)), labels=shift_Pupil_y_t_str)
    plt.xlabel('Lyot stop shift in % of pupil diameter along x-axis')
    plt.ylabel('Lyot stop shift in % of pupil diameter along y-axis')
    plt.vlines(x=nImg2dbis*np.arange(len(shift_Pupil_x_t)), ymin=0, ymax=poly_corono_image1_shift_Pupil_all.shape[0]-1, colors='w') 
    plt.hlines(y=nImg2dbis*np.arange(len(shift_Pupil_x_t)), xmin=0, xmax=poly_corono_image1_shift_Pupil_all.shape[0]-1, colors='w') 
    cbar_ax = fig.add_axes([0.82, 0.15, 0.03, 0.70])
    fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
    plt.tight_layout()
    plt.savefig(str(fpath), bbox_inches='tight')



#%%
"""
### Display of the coronagraphic images for all the Lyot stop shift
"""
if test_shift_LyotStop:
    #poly_corono_image1_shift_all = poly_corono_image1_shift.reshape((nImg2dbis*nshift, nImg2dbis*nshift))
    poly_corono_image1_shift_LyotStop_all = np.zeros((nImg2dbis*nshift_LyotStop, nImg2dbis*nshift_LyotStop))
    
    for ishift_LyotStop_x, shift_LyotStop_x in enumerate(shift_LyotStop_x_t):
        for ishift_LyotStop_y, shift_LyotStop_y in enumerate(shift_LyotStop_y_t):
            
            ishift_LyotStop_all = nshift_LyotStop*ishift_LyotStop_x + ishift_LyotStop_y
            
            beg_x = ishift_LyotStop_x*nImg2dbis
            end_x = (ishift_LyotStop_x+1)*nImg2dbis
            beg_y = ishift_LyotStop_y*nImg2dbis
            end_y = (ishift_LyotStop_y+1)*nImg2dbis
            poly_corono_image1_shift_LyotStop_all[beg_x:end_x, beg_y:end_y]= poly_corono_image1_shift_LyotStop[ishift_LyotStop_all]
    
    
    fname = fname_gen + '_apodized_image_shift_LyotStop_all.pdf'
    fpath = fdir_pdf / fname
    
    
    shift_LyotStop_x_t_str = [f'{100*i/nPup0:.2f}' for i in shift_LyotStop_x_t]
    shift_LyotStop_y_t_str = [f'{100*i/nPup0:.2f}' for i in shift_LyotStop_y_t]
    
    fig = plt.figure(41, (14, 9))
    plt.clf()
    im = plt.imshow(np.log10(poly_corono_image1_shift_LyotStop_all), vmin = -8, vmax = -3, cmap = cm.inferno, origin='lower')
    plt.xticks(nImg2dbis//2+nImg2dbis*np.arange(len(shift_LyotStop_x_t)), labels=shift_LyotStop_x_t_str)
    plt.yticks(nImg2dbis//2+nImg2dbis*np.arange(len(shift_LyotStop_y_t)), labels=shift_LyotStop_y_t_str)
    plt.xlabel('Lyot stop shift in % of pupil diameter along x-axis')
    plt.ylabel('Lyot stop shift in % of pupil diameter along y-axis')
    plt.vlines(x=nImg2dbis*np.arange(len(shift_LyotStop_x_t)), ymin=0, ymax=poly_corono_image1_shift_LyotStop_all.shape[0]-1, colors='w') 
    plt.hlines(y=nImg2dbis*np.arange(len(shift_LyotStop_x_t)), xmin=0, xmax=poly_corono_image1_shift_LyotStop_all.shape[0]-1, colors='w') 
    cbar_ax = fig.add_axes([0.82, 0.15, 0.03, 0.70])
    fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
    plt.tight_layout()
    plt.savefig(str(fpath), bbox_inches='tight')


#%%
"""
### Display of the coronagraphic images for all the Pupil and LyotStop scale
"""
if test_scale_Pupil:
    #poly_corono_image1_shift_all = poly_corono_image1_shift.reshape((nImg2dbis*nshift, nImg2dbis*nshift))
    poly_corono_image1_scale_Pupil_all = np.zeros((nImg2dbis, nImg2dbis*nscale_Pupil))
    
    for iscale_Pupil, scale_Pupil in enumerate(scale_Pupil_t):
            
        scale_Pupil_all = 1. + scale_Pupil/nPup0
            
        beg_x = iscale_Pupil*nImg2dbis
        end_x = (iscale_Pupil+1)*nImg2dbis

        poly_corono_image1_scale_Pupil_all[:, beg_x:end_x]= poly_corono_image1_scale_Pupil[iscale_Pupil]
    
    
    fname = fname_gen + '_apodized_image_scale_Pupil_all.pdf'
    fpath = fdir_pdf / fname
    
    
    scale_Pupil_t_str = [f'{(1+i/nPup0):.3f}' for i in scale_Pupil_t]
    
    fig = plt.figure(42, (30, 3.25))
    plt.clf()
    im = plt.imshow(np.log10(poly_corono_image1_scale_Pupil_all), vmin = -8, vmax = -3, cmap = cm.inferno, origin='lower')
    plt.xticks(nImg2dbis//2+nImg2dbis*np.arange(len(scale_Pupil_t)), labels=scale_Pupil_t_str)
    plt.yticks(nImg2dbis//2+nImg2dbis*np.arange(len([1])), labels=[""])
    plt.xlabel('Pupil diameter scaling factor')
    #plt.ylabel('Lyot stop scale in % of pupil diameter along y-axis')
    plt.vlines(x=nImg2dbis*np.arange(len(scale_Pupil_t)), ymin=0, ymax=poly_corono_image1_scale_Pupil_all.shape[0]-1, colors='w') 
    plt.hlines(y=nImg2dbis*np.arange(len([1])), xmin=0, xmax=poly_corono_image1_scale_Pupil_all.shape[0]-1, colors='w') 
    cbar_ax = fig.add_axes([0.925, 0.175, 0.03, 0.775])
    fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
    plt.tight_layout()
    plt.savefig(str(fpath), bbox_inches='tight')
    
#%%
"""
### Display of the coronagraphic images for all the Pupil and LyotStop rotation
"""
if test_rotate_Pupil:
    #poly_corono_image1_shift_all = poly_corono_image1_shift.reshape((nImg2dbis*nshift, nImg2dbis*nshift))
    poly_corono_image1_rotate_Pupil_all = np.zeros((nImg2dbis, nImg2dbis*nrotate_Pupil))
    
    for irotate_Pupil, rotate_Pupil in enumerate(rotate_Pupil_t):
            
        beg_x = irotate_Pupil*nImg2dbis
        end_x = (irotate_Pupil+1)*nImg2dbis

        poly_corono_image1_rotate_Pupil_all[:, beg_x:end_x]= poly_corono_image1_rotate_Pupil[irotate_Pupil]
    
    
    fname = fname_gen + '_apodized_image_rotate_Pupil_all.pdf'
    fpath = fdir_pdf / fname
    
    
    rotate_Pupil_t_str = [f'{i:.1f}' for i in rotate_Pupil_t]
    
    fig = plt.figure(43, (30, 3.25))
    plt.clf()
    im = plt.imshow(np.log10(poly_corono_image1_rotate_Pupil_all), vmin = -8, vmax = -3, cmap = cm.inferno, origin='lower')
    plt.xticks(nImg2dbis//2+nImg2dbis*np.arange(len(rotate_Pupil_t)), labels=rotate_Pupil_t_str)
    plt.yticks(nImg2dbis//2+nImg2dbis*np.arange(len([1])), labels=[""])
    plt.xlabel(r'Pupil rotating angle ($^\circ$)')
    #plt.ylabel('Lyot stop scale in % of pupil diameter along y-axis')
    plt.vlines(x=nImg2dbis*np.arange(len(rotate_Pupil_t)), ymin=0, ymax=poly_corono_image1_rotate_Pupil_all.shape[0]-1, colors='w') 
    plt.hlines(y=nImg2dbis*np.arange(len([1])), xmin=0, xmax=poly_corono_image1_rotate_Pupil_all.shape[0]-1, colors='w') 
    cbar_ax = fig.add_axes([0.925, 0.175, 0.03, 0.775])
    fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
    plt.tight_layout()
    plt.savefig(str(fpath), bbox_inches='tight')

#%%
"""
### Display of the differential pupil image for all the Pupil and LyotStop scale
"""
if test_scale_Pupil:
    #poly_corono_image1_shift_all = poly_corono_image1_shift.reshape((nImg2dbis*nshift, nImg2dbis*nshift))
    Pupil_scale_all = np.zeros((2*nPup, nscale_Pupil*nPup))
    
    for iscale_Pupil, scale_Pupil in enumerate(scale_Pupil_t):
            
        scale_Pupil_all = 1. + scale_Pupil/nPup0
            
        beg_x = iscale_Pupil*nPup
        end_x = (iscale_Pupil+1)*nPup

        Pupil_scale_all[0:nPup, beg_x:end_x]= Pupil2d_scale_t[iscale_Pupil]-Pupil2d
        Pupil_scale_all[nPup:, beg_x:end_x]= LyotStop2d_scale_t[iscale_Pupil]-LyotStop2d
    
    
    fname = fname_gen + '_pupil_scale_Pupil_all.pdf'
    fpath = fdir_pdf / fname
    
    
    scale_Pupil_t_str = [f'{(1+i/nPup0):.3f}' for i in scale_Pupil_t]
    
    fig = plt.figure(50, (20, 5))
    plt.clf()
    im = plt.imshow(Pupil_scale_all, vmin = -1, vmax = 1, cmap = cm.inferno, origin='lower')
    plt.xticks(nPup//2+nPup*np.arange(len(scale_Pupil_t)), labels=scale_Pupil_t_str)
    plt.yticks(nPup//2+nPup*np.arange(len([1])), labels=[""])
    plt.xlabel('Pupil diameter scaling factor')
    #plt.ylabel('Lyot stop scale in % of pupil diameter along y-axis')
    plt.vlines(x=nPup*np.arange(len(scale_Pupil_t)), ymin=0, ymax=Pupil_scale_all.shape[0]-1, colors='w') 
    plt.hlines(y=nPup*np.arange(len([1])), xmin=0, xmax=Pupil_scale_all.shape[0]-1, colors='w') 
    cbar_ax = fig.add_axes([0.925, 0.175, 0.03, 0.775])
    fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
    plt.tight_layout()
    plt.savefig(str(fpath), bbox_inches='tight')

#%%
"""
### Display of the differential pupil image for all the Pupil and LyotStop rotation
"""
if test_rotate_Pupil:
    #poly_corono_image1_shift_all = poly_corono_image1_shift.reshape((nImg2dbis*nshift, nImg2dbis*nshift))
    Pupil_rotate_all = np.zeros((2*nPup, nrotate_Pupil*nPup))
    
    for irotate_Pupil, rotate_Pupil in enumerate(rotate_Pupil_t):
            
        beg_x = irotate_Pupil*nPup
        end_x = (irotate_Pupil+1)*nPup

        Pupil_rotate_all[0:nPup, beg_x:end_x]= Pupil2d_rotate_t[irotate_Pupil]-Pupil2d
        Pupil_rotate_all[nPup:, beg_x:end_x]= LyotStop2d_rotate_t[irotate_Pupil]-LyotStop2d
    
    
    fname = fname_gen + '_pupil_rotate_Pupil_all.pdf'
    fpath = fdir_pdf / fname
    
    
    rotate_Pupil_t_str = [f'{+i:.1f}' for i in rotate_Pupil_t]
    
    fig = plt.figure(50, (20, 5))
    plt.clf()
    im = plt.imshow(Pupil_rotate_all, vmin = -1, vmax = 1, cmap = cm.inferno, origin='lower')
    plt.xticks(nPup//2+nPup*np.arange(len(scale_Pupil_t)), labels=rotate_Pupil_t_str)
    plt.yticks(nPup//2+nPup*np.arange(len([1])), labels=[""])
    plt.xlabel(r'Pupil rotating angle ($^\circ$)')
    #plt.ylabel('Lyot stop scale in % of pupil diameter along y-axis')
    plt.vlines(x=nPup*np.arange(len(rotate_Pupil_t)), ymin=0, ymax=Pupil_rotate_all.shape[0]-1, colors='w') 
    plt.hlines(y=nPup*np.arange(len([1])), xmin=0, xmax=Pupil_rotate_all.shape[0]-1, colors='w') 
    cbar_ax = fig.add_axes([0.925, 0.175, 0.03, 0.775])
    fig.colorbar(im, cax=cbar_ax, label='Normalized intensity in log scale')
    plt.tight_layout()
    plt.savefig(str(fpath), bbox_inches='tight')


#%%
plt.show()
