# code to predict daily convective initiation 
# Jawairia Ahmad
# 8/10/2026
# for CEH nowcasting portal

# EA CI model 

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
import pickle
from datetime import date, datetime, timedelta
import xarray as xr
import netCDF4 as nc
from u_interpolate_small import regrid_irregular_quick
import u_interpolate_small as uint
from pathlib import Path
import glob
import pandas as pd
import calendar
import os,sys,argparse
import math
import time
from netncc_functions import fill_nan_nearest, FSS_loss_gpu, create_mean_filter, get_previous_date
import warnings
import rasterio
import rioxarray
from portal_netpci import netpci
from portal_EA_realtime_dataset import RealtimeDatasetSmLSTA, RealtimeDatasetSm
from portal_EA_realtime_dataset import RealtimeDatasetNoLand
from read_CI_file import read_CI
from osgeo import gdal



# DEFAULT SETTINGS
# Input data
# use soil moisture as primary filename
sm_dir = '/mnt/HYDROLOGY_stewells/geotiff/ssa_soil_moisture_anomaly/'
# LST anomaly directory
LST_dir = '/mnt/prj/swift/SEVIRI_LST/lsta_ssa/nrt/'
# IFS dir
ifs_dir =  '/mnt/prj/swift/ecmwf_windfc/'

# test date to coorespond to Jawairias test in https://github.com/JawairiaAA/NetPCI/blob/main/EA_conv_init_0p05_1024_real_time_run.ipynb
testdate='202501172100'

# Geotiff dir on the SAN for portal
SANdir = '/mnt/HYDROLOGY_stewells/geotiff/ssa_netpci'
PCIinitdir = '/mnt/HYDROLOGY_stewells/lawis-west-africa/netpci_initiation'

# archive of geotiffs
archiveDir= "/mnt/prj/nflics/netPCI/geotiff"
# trained models directory
modelDir = '/home/stewells/AfricaNowcasting/ancils/netpci/trained_models'
# initiation files direcotry
#dir_conv = '/mnt/users/global/cmt/lsta_SSA/initiations/txt_op/NRT/'
dir_conv = '/mnt/prj/nflics/nrt_CI/'
# CI method
CI_method = 'raw' # raw (use raw files) or 'regridded' for regridded files

# get the command arguments
parser= argparse.ArgumentParser(description="Generate geotiffs of NetPCI convective initiation predictions for the CEH nowcasting portal")
# mode : realtime = pick most recently added file that has not already been processed
#        historical = pick a specific date TODO: allow for range of dates
parser.add_argument("--mode", choices=["realtime","historical"], default="realtime",help="Run mode (real time or historical)")
parser.add_argument("--hDate", type=str,default=testdate, help="Historical date to process (YYYYMMDD).")
# output directory, to be used if different from the SAN. Defaults to SAN
parser.add_argument("--outDir", type=str, default = SANdir, help="Directory to send outputs to (defaults to SAN)")
parser.add_argument("--var",choices=["init","pred","both"],default="pred",help="Variable to calculate (Initiation, Prediction or both)")
parser.add_argument("--CI_method", choices=["raw", "regridded"], default="raw", help="CI method to use")
# load them
args = parser.parse_args()
#get variables from arguments
mode = args.mode
outRoot = args.outDir
CI_method = args.CI_method

# Configure which variable to calculate
if args.var=="init":
    do_init = True
    do_pred = False
elif args.var=="pred":
    do_init = False
    do_pred = True
elif args.var=="both":
    do_init, do_pred = True,True



if mode=='realtime':
    # for initiations, chec if init file been modified
    fs= glob.glob(dir_conv+'init_*.txt')
    print(fs)
    init_files = []
    for f in fs:
        modTimesinceEpoc = os.path.getmtime(f)
        modificationTime = datetime.fromtimestamp(time.mktime(time.localtime(modTimesinceEpoc)))
        # has file been modified in the last hour
        if modificationTime > datetime.today()-timedelta(minutes=60):
            init_files.append(os.path.basename(f).split('_')[1])
    if len(init_files)>0:
        init_date = sorted(init_files)[-1] # pick the latest
    else:
        print("No new Initiations to process")
        # No initiation files to process
        init_date = None
        do_init = False
    # for predictions (run daily), jsut do most recent SM file
    pred_dates= sorted([d for d in os.listdir(sm_dir) if os.path.isdir(os.path.join(sm_dir, d))])

    current_date = pred_dates[-1]  # most recent date
elif mode=='historical':
    current_date = args.hDate
    init_date= args.hDate




### user input#########
####current_date = '20261007'   ##########read current date 


####### Define domain 
image_height= 1024 #lat
image_width= image_height #lon
out_channels = 1
runtype= 'sm_lsta' #'sm_lsta'  'sm', 'nl'

if runtype== 'sm_lsta': 
    in_channels =10
elif runtype== 'sm':
    in_channels =8
elif runtype== 'nl':
    in_channels =6

# EA grid
resolution = 0.05
end_lat = 15.50  #
start_lon = 3.0 #

###### coords
reg_lat = np.arange(end_lat-resolution*image_height, end_lat, resolution)
reg_lon = np.arange(start_lon, start_lon+resolution*(image_height), resolution) 

if do_pred:
    print(f"Running NetPCI prediction for date: {current_date} in mode: {mode}")
    #device = torch.device('cpu')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # define model 
    model = netpci(in_channels)# 
    model = nn.DataParallel(model)
    model = model.to(device)


    # load model
    if runtype== 'sm_lsta': 
        #modelFile = f'{modelDir}/EA_all_year_0p05deg_1024_LST_18km_LT_CI_resconv_unet.pth'
        modelFile = f'{modelDir}/EA_0p05deg_18km_LT_CI_fss_3x3.pth'
        model.load_state_dict(torch.load(modelFile,map_location=torch.device("cpu")))
        #model.eval()

    elif runtype== 'sm':
        model.load_state_dict(torch.load(
        f'{modelDir}/EA_all_year_0p05deg_1024_18km_LT_CI_resconv_unet.pth',
            map_location=torch.device("cpu")))
        
    elif runtype== 'nl':
        model.load_state_dict(torch.load(
        f'{modelDir}/EA_all_year_0p05deg_1024_noLandInfo_18km_LT_CI_resconv_unet.pth',
            map_location=torch.device("cpu")))


    # model input files

    filename_sm =  f'{sm_dir}{current_date}/ASCAT_dsm_{current_date}_am_6k_3857.tif'

    filename_wind_100_cape= (ifs_dir+'/'+current_date[0:4]+'/'+current_date[4:6]+'/'+
                            'uv10tcwv_'+current_date+'0000.nc')
    filename_wind_700=(ifs_dir+'/'+current_date[0:4]+'/'+current_date[4:6]+'/'+
                            'uv700_'+current_date+'0000.nc')


    filename_lst=(
        LST_dir+current_date[0:6]+'/'+
        'LSASAF_lst_anom_Daymean_withmask_withHistClim_'+current_date+'_1700.nc')
    

    filenames = [
        filename_sm,
        filename_wind_100_cape,
        filename_wind_700,
        filename_lst
    ]


    # read input data
    if runtype== 'sm_lsta': 
        inputs = RealtimeDatasetSmLSTA(current_date, filenames, in_channels)
    elif runtype== 'sm':
        inputs = RealtimeDatasetSm(current_date, filenames, in_channels)
    elif runtype== 'nl':
        inputs = RealtimeDatasetNoLand(current_date, filenames, in_channels)


    inputs = inputs.unsqueeze(0)   # Add batch dimension
    inputs.to(device)

    model.eval()
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(1)


    with torch.no_grad():
        predicted_ci = model(inputs)

    predicted_ci=predicted_ci.squeeze()#.cpu()


#if do_init:
    #regridded_ci = read_CI(current_date)
    


##### write predicted ci to geotiff for display
##### write regridded_ci ci to geotiff for display
# coords are the variables reg_lat, reg_lon

def make_geotiff(idate,image,lats,lons,name):
 
    dx = round(lats[1]-lats[0],3)
    print(dx)
    os.makedirs(os.path.join(outRoot,idate[:8]),exist_ok=True)
    os.makedirs(os.path.join(archiveDir,idate[:8]),exist_ok=True)
    
    print("Generating geotiff...")
    rasFile = os.path.join(archiveDir,idate[:8],f'NetPCI_{name}_{idate}_4326.tif')
    rasFile_3857 =  os.path.join(outRoot,idate[:8],f'NetPCI_{name}_{idate}_3857.tif')
    transform = rasterio.transform.from_origin(lons[0],lats[-1],dx,dx)
    dat_type = 'float32'
    prob_map = image
    if name=='predicted':  
        # scale to percent and round to 1dp
        prob_map = np.round(prob_map*100.,1)
    
    rasImage = rasterio.open(rasFile,'w',driver='GTiff',
                            height=image.shape[0],width=image.shape[1],
                            count=1,dtype=dat_type,
                            crs = "EPSG:4326",#origEPSG
                            nodata=-999.9,
                            transform = transform                           
                        )
    rasImage.write(np.flipud(prob_map),1)
    rasImage.close()

    # reproject
    ds = gdal.Warp(rasFile_3857, rasFile, srcSRS='EPSG:4326', dstSRS='EPSG:3857', format='GTiff',creationOptions=["COMPRESS=DEFLATE", "TILED=YES"])
    ds = None 


if do_pred:
    # Make geotiff for predicted CI
    make_geotiff(current_date,predicted_ci,reg_lat,reg_lon,'predicted')
    # smoothed_nowcasts needs to be convected into a geotiff and shown on the portal
    

if do_init:
    print(f"Running NetPCI initiations for date: {current_date} in mode: {mode}")
    print("Generating image using " + CI_method + " CI file...")
    if CI_method == 'raw':
        # read the raw CI file
        
        filename = 'init_'+init_date+'_T40_vn4_18km.txt'
        filtered_df = pd.read_csv(dir_conv+filename, sep=r'\s+')
        lats = list(filtered_df['latN_c'])
        lons = list(filtered_df['lonE_c'])
        targetDir = os.path.join(PCIinitdir,current_date)
        if not os.path.exists(targetDir):
            os.makedirs(targetDir,exist_ok=True)
        with open(os.path.join(targetDir,"netPCI_initiation_points_"+current_date+".csv"),'w') as f:
            f.write('Latitude,Longitude,Value\n')
            for pt in range(len(lats)):
                f.write(str(round(lats[pt],3))+','+str(round(lons[pt],3))+','+str(round(1.0,0))+'\n')
    else:
    
        regridded_ci = read_CI(init_date)
        # Make timeseries file for the regridded CI
        # put lats and longs as centroids
        lats = [x- 0.025 for x in reg_lat]
        lons = [x + 0.025 for x in reg_lon]
        l_inds= np.argwhere(regridded_ci)
        targetDir = os.path.join(PCIinitdir,current_date)
        if not os.path.exists(targetDir):
            os.makedirs(targetDir,exist_ok=True)
        with open(os.path.join(targetDir,"netPCI_initiation_points_"+current_date+".csv"),'w') as f:
            f.write('Latitude,Longitude,Value\n')
            for point in range(len(l_inds)):
                f.write(str(round(lats[l_inds[point][0]],3))+','+str(round(lons[l_inds[point][1]],3))+','+str(round(regridded_ci[l_inds[point][0],l_inds[point][1]],0))+'\n')

