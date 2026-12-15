# library of river functions
import sys
import csv
import os
import urllib.request
import urllib.parse
import glob
from urllib.error import URLError, HTTPError

from datetime import datetime, timedelta, timezone
import cftime
from scipy.interpolate import interp1d

import pickle
import matplotlib.pyplot as plt
import numpy as np
import requests
import netCDF4 as nc
from netCDF4 import num2date
sys.path.append('../sdpm_py_util')
import grid_functions as grdfuns
import init_funs_forecast as initfuns
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

def floor_datetime_to_nearest_6_hours(dt):
    """
    Floors a datetime object to the nearest 6-hour interval.
    The 6-hour intervals are 00:00, 06:00, 12:00, 18:00.
    """
    # Define the duration of 6 hours
    six_hours = timedelta(hours=6)

    # Calculate the total seconds from a reference point (e.g., epoch start)
    # Using timestamp() is convenient for this.
    total_seconds_since_epoch = dt.timestamp()

    # Calculate the number of 6-hour intervals since the epoch start, floored
    num_intervals = int(total_seconds_since_epoch // six_hours.total_seconds())

    # Reconstruct the datetime object from the floored number of intervals
    floored_dt = datetime.fromtimestamp(num_intervals * six_hours.total_seconds())

    return floored_dt


def make_new_nwm_files():
    
    # get the current hour in UTC
    t_now = datetime.now(timezone.utc)
    t_now_hr = t_now.hour
    if t_now_hr >=0 and t_now_hr < 6:
        t_now_floored = datetime(t_now.year,t_now.month,t_now.day,0,0,0)
    elif t_now_hr >=6 and t_now_hr < 12:
        t_now_floored = datetime(t_now.year,t_now.month,t_now.day,6,0,0)
    elif t_now_hr >=12 and t_now_hr < 18:
        t_now_floored = datetime(t_now.year,t_now.month,t_now.day,12,0,0)
    elif t_now_hr >=18 and t_now_hr < 24:
        t_now_floored = datetime(t_now.year,t_now.month,t_now.day,18,0,0)

    t_fore_last = t_now_floored - 6 * timedelta(hours=1)
    
    # get the last full forecast time...
    t0 = get_youngest_full_nwm_forecast()
    t0_dt = datetime.strptime(t0,'%Y%m%d%H') + 6 * timedelta(hours=1)
    # t_to_get is the list of times of nwm forecasts that we don't have.
    t_to_get = []
    t=t0_dt
    while t<=t_fore_last:
        t_to_get.append(t)
        t = t + 6 * timedelta(hours=1)
        
    if len(t_to_get)==0: # there are no files to get when there is only 1 full file.
        yyyymmddhh = t0
        file_out = '/scratch/PFM_Simulations/nwm_ncs/nwm_forecast_Q_'+yyyymmddhh+'.nc'
        print('the most recent nwm file is: ', file_out)
        print('do we have it...')
        have_it = os.path.exists(file_out)
        if have_it:
            print('we already have the latest file. nothing to do. exiting.')
            return


    # we reverse the order so we try and get the most recent first
    t_to_get.reverse()


    for t in t_to_get:
        yyyymmddhh = t.strftime('%Y%m%d%H')
        file_out = '/scratch/PFM_Simulations/nwm_ncs/nwm_forecast_Q_'+yyyymmddhh+'.nc'
        print('going to make: ', file_out)
        make_nwm_nc_file(yyyymmddhh,file_out)
        print('checking for missing times...')
        T = return_missing_hours_from_nwm_ncs([file_out])
        if len(T[file_out]) == 0:
            print('all times were there, done.')
            break
        else:
            print('missing times. missing ', str(len( T[file_out]) ) , ' hours')
            print('getting another forecast...')


def get_nwm_fores_we_have():

    directory_path = '/scratch/PFM_Simulations/nwm_ncs'
    all_files = os.listdir(directory_path)
    filtered_files = [s for s in all_files if "forecast" in s]
    extracted_substrings = []
    for s in filtered_files:
        # Ensure n1 and n2 are within the bounds of the current string
        start_index = 15
        end_index = 25
        extracted_substrings.append(s[start_index:end_index])
    
    # Convert to a set to get unique values, then convert back to a list
    yyyymmddhhs = list(set(extracted_substrings))
    files = []
    file0 = 'nwm_forecast_Q_'
    for date in yyyymmddhhs:
        files.append( file0 + date + '.nc')

    return yyyymmddhhs, files




def get_youngest_full_nwm_forecast():
    dates, file_names = get_nwm_fores_we_have()
    dir0 = '/scratch/PFM_Simulations/nwm_ncs/'
    fns_tot = []
    for fn in file_names:
        fns_tot.append(dir0+fn)

    T = return_missing_hours_from_nwm_ncs(fns_tot)
    ref_dict = dict(zip(dates,list(T.keys()))) 
    tf = []
    num_missing = []
    for date in dates:
        tf.append( datetime.strptime(date,'%Y%m%d%H'))
        num_missing.append( len(T[ref_dict[date] ] ))

    num_missing = np.array( num_missing ) 
    i1 = np.where(num_missing == 0)
    if len(i1)==0:
        # this means there are no full forecasts
        youngest = 'none'
    else:
        tf = np.array( tf )
        tf = tf[i1]
        tt = np.sort(tf)
        youngest = tt[-1].strftime('%Y%m%d%H')

    return youngest

def remove_unneeded_nwm_forecasts():

    tgood = get_youngest_full_nwm_forecast()
    dates, file_names = get_nwm_fores_we_have()
    ref_dict = dict(zip(dates,file_names)) 
    t0 = datetime.strptime(tgood,'%Y%m%d%H')

    dir0 = '/scratch/PFM_Simulations/nwm_ncs/'
    files_to_remove = []
    for date in dates:
        dt = datetime.strptime(date,'%Y%m%d%H')
        if dt<t0:
            files_to_remove.append( dir0 + ref_dict[date] )

    if len(files_to_remove)>0:
        for file in files_to_remove:
            cmd_lst = ['rm',file]
            print('removing unneeded nwm file: ', file)
            subprocess.run(cmd_lst)
    else:
        print('not removing any nwm files.')


def return_missing_hours_from_nwm_ncs(file_names):

    T = dict()
    for fnm in file_names:
        t_str = fnm[-13:-3]
        t_fore = cftime.DatetimeGregorian(int(t_str[0:4]),int(t_str[4:6]),int(t_str[6:8]),int(t_str[8:10]))
        t,_,_ = get_data_from_nwm_file(fnm)
        t = t.data

        t_hrs = []
        hrs_0 = list(range(1,241))
        for ti in t:
            dt = ti - t_fore
            t_hrs.append( int( dt.total_seconds() / 3600.0 ) )
        
        missing_hrs = [item for item in hrs_0 if item not in t_hrs]        
        T[fnm] = missing_hrs

    return T

# NCEP publishes NWM under a versioned path and bumps the version on upgrades;
# the old path stops publishing on cutover day. v3.0 went dark after 2026-08-18
# and v3.1 took over, which silently broke every nwm fetch. Probe newest-first
# instead of hardcoding.
NWM_NOMADS_ROOT = 'https://nomads.ncep.noaa.gov/pub/data/nccf/com/nwm'
NWM_S3_ROOT     = 'https://noaa-nwm-pds.s3.amazonaws.com'
NWM_VERSIONS    = ['v3.1', 'v3.0']   # newest first
NWM_MAX_WORKERS = 8      # parallel http fetches; nwm files are ~12.5 MB each
NWM_HTTP_TIMEOUT= 120    # seconds, per request

def get_nwm_base_url(yyyymmddhh, fore_type='medium_range_blend', versions=None):
    # returns the base url for this forecast cycle from whichever source
    # actually has it. probes the f001 file for each candidate in turn.
    # nomads first (official realtime, but only ~2 days of retention), then
    # the public S3 mirror, which carries the same files and keeps them far
    # longer -- that retention gap is what turned the v3.0 -> v3.1 bump into
    # five lost days.
    # if nothing responds, falls back to the first candidate so the caller
    # still gets a well-formed url list and the existing error paths run.
    if versions is None:
        versions = NWM_VERSIONS
    yyyymmdd = yyyymmddhh[0:8]
    hh = yyyymmddhh[8:]
    probe_fn = 'nwm.t' + hh + 'z.' + fore_type + '.channel_rt.f001.conus.nc'

    cands = [(v, NWM_NOMADS_ROOT + '/' + v + '/nwm.' + yyyymmdd + '/' + fore_type)
             for v in versions]
    cands.append(('s3', NWM_S3_ROOT + '/nwm.' + yyyymmdd + '/' + fore_type))

    for tag, base in cands:
        if file_url_exists(base + '/' + probe_fn):
            print('nwm: using ' + tag + ' for forecast ' + yyyymmddhh)
            return base
    print('nwm: no source (' + ', '.join(t for t, _ in cands) + ') has forecast '
          + yyyymmddhh + '; falling back to ' + cands[0][0])
    return cands[0][1]

def get_nwm_fore_url_list(yyyymmddhh):
    yyyymmdd = yyyymmddhh[0:8]
    hh = yyyymmddhh[8:]
    fore_type = 'medium_range_blend' # short_range, long_range, etc.
    hrs = np.arange(1,241,1) # hours go from 1 to 240...
    url = get_nwm_base_url(yyyymmddhh, fore_type)
    fname = ['nwm.t','z.'+fore_type+'.channel_rt.f','.conus.nc']

    url_list = []
    for hr in hrs:
        hr_str = str(int(hr)).zfill(3)
        fn = fname[0] + hh + fname[1] + hr_str + fname[2]
        url_tot = url + '/' + fn
        url_list.append(url_tot)

    return url_list


def load_tmp_nc_data(tmpnc):    

    reach_ids = [948070199, 20331702, 20324441]
                #SW         Otay      TJR 20324441 is last segment near ocean.

    # load the tmp file
    with nc.Dataset(tmpnc) as ds:
        # Access the data variables
        rids = ds.variables['feature_id'][:]
        t = ds.variables['time']
        qq = ds.variables['streamflow'][:]
        t2 = num2date(t[:],t.units)
        t3 = t2.data

    # note, this block of code is in the hour loop and grabs only the data for the rivers we want.
    ig = [None]*3
    cnt_rid=0 # this is the reach_id index counter
    q2 = np.zeros((1,3))
    rids_out = np.zeros((1,3))
    for rids0 in reach_ids: # loops through in order
        ig= np.argwhere(rids==rids0)
        q2[0,cnt_rid] = qq[ig]
        rids_out[0,cnt_rid] = rids[ig]
        cnt_rid=cnt_rid+1

    t4 = t3
    q2np = np.array(q2)

    return t4, q2np, rids_out


def load_nwm_bytes(buf):
    # same extraction as load_tmp_nc_data, but straight off an in-memory
    # netcdf buffer. writing each 12.5 MB file to /scratch first cost ~90 s
    # per forecast cycle and funnelled every fetch through one shared temp
    # path, which made parallel fetching impossible.
    reach_ids = [948070199, 20331702, 20324441]
                #SW         Otay      TJR 20324441 is last segment near ocean.

    with nc.Dataset('inmem', mode='r', memory=buf) as ds:
        rids = ds.variables['feature_id'][:]
        t = ds.variables['time']
        qq = ds.variables['streamflow'][:]
        t2 = num2date(t[:],t.units)
        t3 = t2.data

    cnt_rid=0
    q2 = np.zeros((1,3))
    rids_out = np.zeros((1,3))
    for rids0 in reach_ids: # loops through in order
        ig = np.argwhere(rids==rids0)
        q2[0,cnt_rid] = qq[ig]
        rids_out[0,cnt_rid] = rids[ig]
        cnt_rid=cnt_rid+1

    return t3, np.array(q2), rids_out


def  get_nwm_from_url(url, retries=3, backoff=2.0):
    # fetch one nwm channel_rt file and return (time, Q[1,3], reach_ids[1,3])
    # for our three reaches. parsed in memory -- no temp file.
    # returns ([], [], []) if the file can't be fetched after `retries`.
    last_err = None
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=NWM_HTTP_TIMEOUT)
            response.raise_for_status()
            return load_nwm_bytes(response.content)
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
    print('nwm: fetch failed for ' + url + ' after ' + str(retries) +
          ' tries: ' + type(last_err).__name__ + ': ' + str(last_err))
    return [], [], []


def get_all_nwm_fore_data(yyyymmddhh):
    # this function gets all of the possible data currently on the
    # nwm server for a specific forecast time
    # returns np arrays of time, discharge, and reach ids
    #
    # both passes are threaded: these are ~240 network-bound requests, so the
    # GIL is irrelevant and NWM_MAX_WORKERS streams cut the cycle from minutes
    # to well under one.

    url_list = get_nwm_fore_url_list(yyyymmddhh)

    # existence pass -- bail before pulling ~3 GB if the cycle is only
    # partly published.
    print('testing for nwm files...')
    with ThreadPoolExecutor(max_workers=NWM_MAX_WORKERS) as ex:
        got_url = list(ex.map(file_url_exists, url_list))
    if not all(got_url):
        missing = [u for u, g in zip(url_list, got_url) if not g]
        print('the file, ', missing[0], ' is not there.')
        print('got_it is, ', False)
        print('(' + str(len(missing)) + ' of ' + str(len(url_list)) +
              ' nwm files missing for this forecast)')
        return [], [], []

    # fetch pass -- results are stored by index so the assembled arrays stay
    # in f001..f240 order regardless of completion order.
    print('downloading ' + str(len(url_list)) + ' nwm files with ' +
          str(NWM_MAX_WORKERS) + ' workers...')
    results = [None] * len(url_list)
    with ThreadPoolExecutor(max_workers=NWM_MAX_WORKERS) as ex:
        futs = {ex.submit(get_nwm_from_url, u): i for i, u in enumerate(url_list)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                print('nwm: unexpected error on ' + url_list[i] + ': ' +
                      type(e).__name__ + ': ' + str(e))
                results[i] = ([], [], [])

    t3 = np.empty((0))
    Q3 = np.empty((0,3))
    rids = []
    for t, Q, r in results:
        if len(t) > 0:
            t3 = np.concatenate((t3,t))
            Q3 = np.concatenate((Q3,Q),axis=0)
            rids = r
        else:
            # if something wrong return nothing
            return [], [], []

    # sort times, in case they are not in increasing order.
    # NOTE: sort every discharge column, not just the first. the old loop ran
    # over len(rids), which is 1 for a (1,3) array, so columns 1 and 2 were
    # left unsorted -- harmless only while fetches were sequential.
    i_sort = np.argsort(t3)
    t4 = t3[i_sort]
    Q4 = Q3[i_sort, :]

    return t4, Q4, rids

def make_nwm_nc_file(yyyymmddhh,file_out):
    # this function makes an nc file of nwm discharge data
    # for the forecast starting at yyyymmddhh 
    # and output the data as a netcdf file in file_out    

    t, q, rids = get_all_nwm_fore_data(yyyymmddhh)
    if len(t)==0:
        return False

    # t is np array of cfdatetimeGregorians, 
    # convert to datetimes 
    # 2. Use a list comprehension to convert each cftime object
    dt_dates_list = [datetime.fromisoformat(d.isoformat()) for d in t]
    # 3. Convert the list back to a numpy array
    t_dt = np.array(dt_dates_list, dtype='object')

    nhrs = 240 # there should be 240 hours of data
    if len(t) == nhrs:
        # we only want to save the nwm file if it is full    
        print('full nwm forecast, making ', file_out)
        make_Qnc(t_dt,q,rids,file_out)
        return True
    else:
        print('not full nwm forecast, not making ',file_out)
        return False

def make_Qnc(t2,Q,rids,file_name_out):
    # makes an nc file of discharge data for multiple rivers
    # t2 is the time stamps of the flow as an array of datetimes
    # Q is the nt by n_river np array of discharge
    # rids are the reach ids of the data
    # riv_name is a np array of strings that name each river.

    #reach_ids = [948070199, 20331702, 20324441]
    # the order of reach_ids and names should correspond.
    station_ids = np.array(['Sweewater','Otay','TJRE'])
    num_stations = len(station_ids)


    with nc.Dataset(file_name_out, 'w', format='NETCDF4') as nc_file:
        # Create dimensions
        nc_file.createDimension('time', None)  # Unlimited dimension for time
        nc_file.createDimension('station', num_stations)

        # Create variables
        time_var = nc_file.createVariable('time', 'f8', ('time',))
        q_var = nc_file.createVariable('discharge', 'f8', ('time', 'station'))
        station_id_var = nc_file.createVariable('station_id', str, ('station',)) # For string station IDs
        reach_id_var = nc_file.createVariable('reach_id', int, ('station',)) # For string station IDs

        # Add attributes to variables (optional, but recommended for CF-compliance)
        time_var.units = 'days since 1999-01-01 00:00:00'
        time_var.calendar = 'gregorian'
        q_var.units = 'm^3/s'
        q_var.long_name = 'river discharge'
        station_id_var.long_name = 'river name'
        reach_id_var.long_name = 'reach ids from National Water Model'

        # Add global attributes (optional)
        nc_file.title = 'discharge from National Water Model: medium range blend forecast'
        nc_file.history = f'Created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'

        # 3. Write data to variables
        time_var[:] = nc.date2num(t2, units=time_var.units, calendar=time_var.calendar)
        q_var[:] = Q
        station_id_var[:] = station_ids
        reach_id_var[:] = rids

def check_for_enough_data(t_riv,t):
    t_beg = t_riv[0] - 45 * timedelta(minutes=1) # t_riv is 15 overlap of forecast
    t_end = t_riv[-1] + 45 * timedelta(minutes=1)
    
    t_beg_cf = datetime_to_cftime(np.array([t_beg]))
    t_beg_cf = t_beg_cf[0]
    t_end_cf = datetime_to_cftime(np.array([t_end]))
    t_end_cf = t_end_cf[0]
   
    # cant have the river times before or after the nwm times
    if t[0] > t_beg or t[-1] < t_end:
        print('river times do not coincide with nwm times. need a different file.')
        print(t[0],t[-1])
        print(t_beg,t_end)
        return False
    
    dt_riv_hrs = int( (t_end - t_beg).total_seconds() / 3600.0 )
    condition = ((t>=t_beg_cf) & (t<=t_end_cf))
    i_nwm = np.argwhere( condition )
    if len(i_nwm) == dt_riv_hrs+1:
        print('the nwm has all the the data we need.')
        return True
    elif len(i_nwm) > dt_riv_hrs / 2:
        print('we have at least half of all the hours. good.')
        return True
    else:
        print('this nwm file will not work')
        return False

def datetime_to_cftime(times):

    times_cf = []
    for dt_obj in times:
        cftime_obj = cftime.DatetimeGregorian(
                            dt_obj.year,
                            dt_obj.month,
                            dt_obj.day,
                            dt_obj.hour,
                            dt_obj.minute,
                            dt_obj.second,
                            dt_obj.microsecond
                            )
        times_cf.append(cftime_obj)
    
    return np.array(times_cf)

def convert_cftime_to_datetime_array(cftime_array):

    dt_list = []
    for cf_obj in cftime_array:
        dt_obj = datetime(
                            cf_obj.year,
                            cf_obj.month,
                            cf_obj.day,
                            cf_obj.hour,
                            cf_obj.minute,
                            cf_obj.second,
                            cf_obj.microsecond
                            )
        
        dt_list.append(dt_obj)

    return np.array(dt_list)

def get_best_Q_nwm(t_riv):
    dates, file_names = get_nwm_fores_we_have()
    file_names = np.array( file_names ) 

    # sort the dates...
    d_dt = []
    for date in dates:
        d_dt.append(datetime.strptime(date,'%Y%m%d%H'))
    
    d_dt = np.array(d_dt)
    i_sort = np.argsort(d_dt)
    d_dt = d_dt[i_sort]

    file_names = file_names[i_sort]
    # now they are sorted, reverse them to start with the most recent...
    file_names_rev = file_names[::-1]
    
    dir0 = '/scratch/PFM_Simulations/nwm_ncs/'
    for fnm in file_names_rev:
        t,Q,rid = get_data_from_nwm_file( dir0 + fnm )
        reach_ids = [948070199, 20331702, 20324441]
        #location_names = ['SW','Otay','TJR']
        # it is in this order.
        print(rid)
        got_enough_nwm = check_for_enough_data(t_riv,t)   
        if got_enough_nwm:
            print('interpolating nwm to t_riv...')
            t_dt = convert_cftime_to_datetime_array(t)
            t_nc64 = t_dt.astype('datetime64[ns]')
            t_riv64 = t_riv.astype('datetime64[ns]')
            i_sw = np.argwhere(rid == reach_ids[0])
            i_om = np.argwhere(rid == reach_ids[1])
            i_tj = np.argwhere(rid == reach_ids[2])
            q_sw = np.squeeze(Q[:,i_sw])
            q_om = np.squeeze(Q[:,i_om])
            q_tj = np.squeeze(Q[:,i_tj])
            qi_sw = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_sw)
            qi_om = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_om)
            qi_tj = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_tj)


            fig, ax = plt.subplots()
            ax.plot(t_riv, qi_tj )
            ax.plot(t, q_tj, '--' )


    return qi_sw, qi_om, qi_tj


def check_nwm_for_times(tpfm_str,fnm_full,fore_days):
    t,Q,rid = get_data_from_nwm_file( fnm_full )
    t_dt = convert_cftime_to_datetime_array(t)
    t_pfm = datetime.strptime(tpfm_str,'%Y%m%d%H')
    dt = t_dt - t_pfm # these are time deltas 

    # some checks
    if (dt[0]<=0) and (dt[-1].total_seconds()/3600.0/24.0 > fore_days):
        print('the nwm forecast in ', fnm_full)
        print('spans the times required for the pfm forecast ', tpfm_str)
        i1 = np.argwhere(t_dt == t_pfm)
        i2 = np.argwhere(t_dt == t_pfm + fore_days * timedelta(days=1))
        nt = i2-i1+1
        nmissing = 24*fore_days + 1 - nt
        return nmissing
    else:
        print('something is wrong and the nwm nc file doesnt have the right times')
        return -1
    
def make_nwm_pkl_from_nc(nwm_nc_fnm,info_pkl):
    PFM = initfuns.get_model_info(info_pkl)
    t,Q,rid = get_data_from_nwm_file( nwm_nc_fnm )
    reach_ids = [948070199, 20331702, 20324441]
    #location_names = ['SW','Otay','TJR']
    # it is in this order.
    t_dt = convert_cftime_to_datetime_array(t)
    t_nc64 = t_dt.astype('datetime64[ns]')

    t0 = PFM['fetch_time']
    nday  = PFM['forecast_days']    
    t2 = t0 + nday * timedelta(days=1)
    dt_riv = timedelta(hours=1) # this is the dt for the river file
    # needs to extend past the forecast times.
    t_riv = np.arange(t0,t2+3*dt_riv,dt_riv) # using 2 extra times on left. not sure why.
    t_riv64 = t_riv.astype('datetime64[ns]')

    i_sw = np.argwhere(rid == reach_ids[0])
    i_om = np.argwhere(rid == reach_ids[1])
    i_tj = np.argwhere(rid == reach_ids[2])
    q_sw = np.squeeze(Q[:,i_sw])
    q_om = np.squeeze(Q[:,i_om])
    q_tj = np.squeeze(Q[:,i_tj])
    qi_sw = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_sw)
    qi_om = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_om)
    qi_tj = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_tj)
    # note if t_riv64 < t_nc64, then q_sw end points are used, for example

    go = True
    if go:    
        QQ = dict()
        Q = np.zeros((len(t_riv),3))
        QQ['time'] = t_riv # t3 = list? of np.array datetimes ?
        # previous XWu LV4 simulations capped TJR Q at 150 m3/s. We might want to do that here?
        Q[:,0] = qi_sw
        Q[:,1] = qi_om
        Q[:,2] = qi_tj
        QQ['discharge'] = Q
        QQ['reach_ids'] = reach_ids
        QQ['readme'] = 'discharge is in m3/s. reach_ids correspond to Sweetwater, Otay, TJR. they are the columns of discharge'

        plot_it = 0
        if plot_it == 1:
            fig, ax = plt.subplots()
            p1=ax.plot(QQ['time'],QQ['discharge'][:,0],label='Sweet Water')
            p2=ax.plot(QQ['time'],QQ['discharge'][:,1],label='Otay Mesa')
            p3=ax.plot(QQ['time'],QQ['discharge'][:,2],label='TJ')

            plt.legend()
            plt.setp(plt.xticks()[1], rotation=30, ha='right') # ha is the same as horizontalalignment
            plt.ylabel('discharge [m3/s]')
            plt.title('PFM forecast time is: ' + t0.strftime('%Y%m%d%H') + ' | river forecast time is: ' + t_dt[0].strftime('%Y%m%d%H') )

        file_out = PFM['river_pckl_file_full']
        with open(file_out,'wb') as fp:
            pickle.dump(QQ,fp, protocol=pickle.HIGHEST_PROTOCOL)
            print('\nriver discharge data saved as pickle file')
        
        return 0



def make_nwm_q_pkl_file(info_pkl):

    PFM = initfuns.get_model_info(info_pkl)
    if 'nwm_fore_dir' not in PFM:
        PFM['nwm_fore_dir'] = '/scratch/PFM_Simulations/nwm_ncs/'
    
    dir0 = PFM['nwm_fore_dir']
    t_try = PFM['fetch_time']
    # the oldest nwm forecast we will use is from 4 days prior.
    t_last = t_try - 4 * timedelta(days=1)
    use_nwm_nc = True # we hope to use an nwm nc file we have stored

    while t_try >= t_last:
        t_try_str = t_try.strftime('%Y%m%d%H')
        nwm_nc_fnm = dir0 + 'nwm_forecast_Q_' + t_try_str + '.nc'
        print('trying to use ', nwm_nc_fnm)
        if os.path.exists(nwm_nc_fnm):
            print('for the PFM forecast starting ', PFM['fetch_time'])
            print('we will use ', nwm_nc_fnm)
            print('for the predicted SW, OM, and TJ flow.')
            t_try = t_try - 5 * timedelta(days=1)
        else:
            print('we did not have the file. trying to make ', nwm_nc_fnm)
            made_file = make_nwm_nc_file(t_try_str,nwm_nc_fnm)
            if made_file:
                print('the file ', nwm_nc_fnm, ' was made, exiting loop.')
                t_try = t_try - 10 * timedelta(days=1)
            else: # move to the previous 6 hour forecast
                print('nwm didnt have this forecast, so trying a previous one.')
                t_try = t_try - 6 * timedelta(hours=1)
                if t_try < t_last:
                    print('shouldnt really get here')
                    print('no nwm files had the data to make the nwm Q pickle file')
                    print('as a last resort, we will assume constant flow.')
                    use_nwm_nc = False
                
    if use_nwm_nc:
        print('using nc file, ', nwm_nc_fnm, ' to make river.nc file.')
        make_nwm_pkl_from_nc(nwm_nc_fnm,info_pkl)
    else:
        #make_nwm_pkl_constants(info_pkl)
        print('got here, there will be a problem and LV4 will not run!')


def get_hind_nwm_urls(t1,t2):

    urls = []
    t_cnt = t1

    url0 = (['https://storage.googleapis.com/national-water-model/nwm.',
            '/analysis_assim/nwm.t',
            'z.analysis_assim.channel_rt.tm00.conus.nc#mode=bytes'])
     #20241011/analysis_assim/nwm.t00z.analysis_assim.channel_rt.tm00.conus.nc#mode=bytes'

    urls = []
    while t_cnt <= t2:
        yyyymmdd = t_cnt.strftime('%Y%m%d')
        hh = t_cnt.strftime('%H')
        url2 = url0[0] + yyyymmdd + url0[1] + hh + url0[2]
        urls.append(url2)
        t_cnt += timedelta(hours=1)

    return urls

def get_flow_from_nwm_ds(ds,reach_ids):
    id = ds.variables['feature_id'][:]
    t =  ds.variables['time']
    t2 = nc.num2date(t[:],t.units)
    # convert t2 to a datetime object
    t3 = datetime.strptime(t2[0].isoformat(), "%Y-%m-%dT%H:%M:%S")

    mask_val1 = (id == reach_ids[0])
    mask_val2 = (id == reach_ids[1])
    mask_val3 = (id == reach_ids[2])

    # Combine the masks using logical OR
    combined_mask = mask_val1 | mask_val2 | mask_val3

    # Get the indices where the combined mask is True
    ig = np.where(combined_mask)
    # the ordering of ig is: TJ, Otay, SW - it got reversed 

    qq = ds.variables['streamflow'][ig]
    reach_ids_2 = id[ig]

    return t3, qq, reach_ids_2

def get_nwm_dates_for_simulation(t_riv):

    # first convert t_riv (np array of datetime64 objects)
    # to datetime array
    t_riv2 = np.array([dt.item() for dt in t_riv])

    # create a set of unique_date
    unique_dates = set()
    # now add to that set, this will be unique tuples of integers
    for dt_obj in t_riv2:
        unique_dates.add((dt_obj.year, dt_obj.month, dt_obj.day))

    # Convert the set of tuples to a sorted list for consistent output
    unique_list = sorted(list(unique_dates))
    #print(unique_list)

    # Initialize an empty list to store datetime objects
    datetime_list = []

    # Iterate through the tuples and convert to datetime objects
    for year, month, day in unique_list:
        dt_object = datetime(year, month, day)
        datetime_list.append(dt_object)

    return datetime_list

def get_nwm_assim_flow(urls,reach_ids):

    nt = len(urls)
    nrid = len(reach_ids)
    t2 = []
    q2 = np.zeros((nt,nrid))
    cnt = 0
    for url in urls:
        ds = nc.Dataset(url)
        t, q, rids2 = get_flow_from_nwm_ds(ds,reach_ids)
        q2[cnt,:] = q
        t2.append(t)
        cnt       = cnt+1

    t2 = np.array(t2)
    return t2, q2, rids2

def mk_q_ncfile(t2,Q,rids,riv_names,file_name_out):
    # makes an nc file of discharge data for multiple rivers
    # fore_date is the start time of the forecast as datetime eg fore_date = datetime(2024,10,11)
    # t2 is the time stamps of the flow as an array of datetimes
    # Q is the nt by n_river np array of discharge
    # rids are the reach ids of the data
    # riv_name is a np array of strings that name each river.
    num_stations = len(riv_names)
    station_ids = riv_names

    with nc.Dataset(file_name_out, 'w', format='NETCDF4') as nc_file:
        # Create dimensions
        nc_file.createDimension('time', None)  # Unlimited dimension for time
        nc_file.createDimension('station', num_stations)

        # Create variables
        time_var = nc_file.createVariable('time', 'f8', ('time',))
        q_var = nc_file.createVariable('discharge', 'f8', ('time', 'station'))
        station_id_var = nc_file.createVariable('station_id', str, ('station',)) # For string station IDs
        reach_id_var = nc_file.createVariable('reach_id', int, ('station',)) # For string station IDs

        # Add attributes to variables (optional, but recommended for CF-compliance)
        time_var.units = 'days since 1999-01-01 00:00:00'
        time_var.calendar = 'gregorian'
        q_var.units = 'm^3/s'
        q_var.long_name = 'river discharge'
        station_id_var.long_name = 'river name'
        reach_id_var.long_name = 'reach ids from National Water Model'

        # Add global attributes (optional)
        nc_file.title = 'discharge from National Water Model'
        nc_file.history = f'Created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'

        # 3. Write data to variables
        time_var[:] = nc.date2num(t2, units=time_var.units, calendar=time_var.calendar)
        q_var[:] = Q
        station_id_var[:] = station_ids
        reach_id_var[:] = rids


def make_nwm_assim_nc_file(fn):
    # this assumes the fn looks like *yyyymmdd.nc
    yyyymmdd = fn[-11:-3]    
    # we need the data for this day!
    t1 = datetime.strptime(yyyymmdd,'%Y%m%d')
    t2 = t1 + timedelta(hours=23)

    urls = get_hind_nwm_urls(t1,t2)

    reach_ids = [948070199, 20331702, 20324441]
                #SW         Otay      TJR 20324441 is last segment near ocean.
    station_ids = ['SW','Otay','TJR']
    reach_ids = np.array(reach_ids)
    station_ids = np.array(station_ids)
    
    # get the data from the urls...
    t, q, rids2 = get_nwm_assim_flow(urls,reach_ids)

    # do some sorting 
    i1 = np.argsort(reach_ids)
    i2 = np.argsort(rids2)
    i3 = np.argsort(i2)
    i0 = i1[i3]
    names2 = station_ids[i0] # the correct order of the flow in array q.

    t_str = t[0].strftime('%Y%m%d')
    file_name_out = fn
    print('now putting the data into the nc file')
    print(file_name_out)
    mk_q_ncfile(t,q,rids2,names2,file_name_out)
    print('...done with this day!')



def get_nwm_file_names(nwm_dir,fn_dates):
    
    files = []
    for dt in fn_dates:
        yyyymmdd = dt.strftime('%Y%m%d')
        fn = nwm_dir + 'nwm_assim_' + yyyymmdd + '.nc'
        files.append(fn)
    
    return files


def check_for_nwm_raw_files(nwm_dir,fn_dates):

    files = get_nwm_file_names(nwm_dir,fn_dates)

    for fn in files:
        if os.path.exists(fn):
            print(fn, ' exists. No need to download.')
        else:
            print(fn, ' does not exist. Making it...')
            make_nwm_assim_nc_file(fn) 
            print('...done!')

def get_data_from_nwm_file(fn):
    with nc.Dataset(fn) as ds:
        QQ = ds.variables['discharge'][:]
        tt = ds.variables['time']
        rid = ds.variables['reach_id'][:]
        time_values = tt[:]
        # Get the units and calendar attributes from the time variable
        time_units = tt.units
        time_calendar = getattr(tt, 'calendar', 'standard') # Default to 'standard' if no calendar attribute
        # Convert to datetime objects
        tt_dt = nc.num2date(time_values, units=time_units, calendar=time_calendar)

    return tt_dt, QQ, rid

def get_data_from_nwm_nc_files(file_names):
    # this extracts the data in file names...

    t_nc1 = np.empty((0))
    q_nc = np.empty((0,3))

    for fn in file_names:
        t, q, rid_nc = get_data_from_nwm_file(fn)
        t_nc1 = np.concatenate((t_nc1, t))
        q_nc = np.concatenate((q_nc,q),axis=0)

    # turn the cftimes to datetimes
    datetime_list = [datetime(
        dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond
        ) for dt in t_nc1]

    # Convert the list to a NumPy array of datetime.datetime objects
    t_nc = np.array(datetime_list)
        
    return t_nc, q_nc, rid_nc

def get_nwm_analysis_flow(t_riv,pkl_fnm):

    PFM = initfuns.get_model_info(pkl_fnm)

    # first get list of unique datetimes that would cover t_riv
    # separated by 1 day
    fn_dates = get_nwm_dates_for_simulation(t_riv)

    # where will the files be located...
    if 'nwm_dir' in PFM:
        nwm_dir = PFM['nwm_dir']
    else:
        nwm_dir = '/dataSIO/PHM_Simulations/raw_download/nwm_files/'

    # get the nwm .nc file names that should be archinved that are needed for the simulation
    file_names = get_nwm_file_names(nwm_dir,fn_dates)

    # now check to see if the nwm_dir has these files...
    # if the needed file does NOT exist, this gets them!
    check_for_nwm_raw_files(nwm_dir,fn_dates)
    # we should have all the files now

    # these are the reach ids that are in the .nc files
    reach_ids = [948070199, 20331702, 20324441]
    #location_names = ['SW','Otay','TJR']
    reach_ids = np.array(reach_ids)

    # 
    print('need to get the data from the nc files...')
    t_nc, q_nc, rid_nc = get_data_from_nwm_nc_files(file_names)

    t_nc64 = t_nc.astype('datetime64[ns]')

    i_sw = np.argwhere(rid_nc == reach_ids[0])
    i_om = np.argwhere(rid_nc == reach_ids[1])
    i_tj = np.argwhere(rid_nc == reach_ids[2])

    q_sw = np.squeeze(q_nc[:,i_sw])
    q_om = np.squeeze(q_nc[:,i_om])
    q_tj = np.squeeze(q_nc[:,i_tj])

    t_riv64 = t_riv.astype('datetime64[ns]')

    qi_sw = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_sw)
    qi_om = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_om)
    qi_tj = np.interp(t_riv64.astype('int64'),t_nc64.astype('int64'),q_tj)

    return qi_sw, qi_om, qi_tj

def get_tj_flow_version_PFM(t_riv,pkl_fnm):
    # load the observations...

    dt_riv = timedelta(minutes=15)
    t = np.arange(t_riv[0]-5*timedelta(days=1),t_riv[-1],dt_riv)
    t5_1 = t_riv[0]-5*timedelta(days=1)
    t1_1 = t_riv[0]-1*timedelta(days=1)
    t_2  = t_riv[0]
    mask1 = (t >= t1_1) & (t <= t_2)
    mask5 = (t >= t5_1) & (t <= t_2)
    i1 = np.where(mask1)[0]
    i5 = np.where(mask5)[0]

    q_obs = get_tj_observed_flow(t,pkl_fnm,method='raw_interp')
    Q_1 = np.mean(q_obs[i1])
    Q_5 = np.mean(q_obs[i5])

    # set up alpha
    dt = t_riv - t_riv[0]
    dt_sec = []
    for dtt in dt:
        dt_sec.append(dtt / np.timedelta64(1, 's'))
    dt_day = np.array(dt_sec) / 3600 /24
    tau_day = 0.5 # time scale to go from flow to dry
    alpha = np.exp(-dt_day / tau_day)

    _, _, q_tjnwm = get_nwm_analysis_flow(t_riv,pkl_fnm)    

    std_cut = 1
    if np.std(q_tjnwm) > std_cut:
        print('nwm suggests rain, use nwm!')
        q_pfm = q_tjnwm
    elif Q_5 > Q_1:
        print('using 1 day persistence')
        q_pfm = Q_1 * np.ones(np.shape(t_riv))
    else:
        print('using 1 day to 5 day persistence')
        q_pfm = Q_1 * alpha + Q_5 * (1 - alpha)


    return q_pfm

def get_pb_flow_and_dye(t_riv,pkl_fnm):
    
    PFM = initfuns.get_model_info(pkl_fnm)
    if 'pb_time_switch' in PFM:
        time_switch = PFM['pb_time_switch']
        print('assuming flow at PB switched on ', time_switch, ' from PFM dictionary')
    else:
        print('no time_switch in PFM, using hard coded value...')
        time_switch = datetime(2025,4,1)
        print(time_switch)

    # these are the values we were using and we are using now.
    Q1 = 2.1906
    Q2 = 2.0
    dye1 = 0.7
    dye2 = 0.5
    i1 = np.argwhere(t_riv <= time_switch)
    i2 = np.argwhere(t_riv > time_switch)
    q_pb = np.zeros(np.shape(t_riv))
    dye_pb = np.zeros(np.shape(t_riv))
    if (i1.size == 0) & (i2.size == 0):
        print('something is wrong, no times less than ', time_switch)
        print('and no times great than ', time_switch)
        sys.exit(1)
    elif not (i1.size == 0):
        q_pb[i1] = Q1
        dye_pb[i1] = dye1
    elif not (i2.size == 0):
        q_pb[i2] = Q2
        dye_pb[i2] = dye2

    return q_pb, dye_pb

def check_qtj_obs_file(fn_qtj_obs,t1,t2):
    # this function loads fn_qtj_obs, and checks to see if there
    # is data between t1 and t2...

    t_obs, _ = get_all_tj_observed_data(fn_qtj_obs)
    i_good = np.argwhere( (t_obs >= t1) & (t_obs <= t2) )
    if i_good.size == 0:
        return False
    else:
        return True

def get_more_qtj_obs_data(fn_qtj_obs,t1,t2):
    print('we are replacting the file ', fn_qtj_obs)
    print('with a new one that has more data.')
    t_obs, _ = get_all_tj_observed_data(fn_qtj_obs)
    t_min = t_obs[0]
    t_max = t_obs[-1]
    if t_min <= t1:
        t1_get = t_min
    else:
        t1_get = t1
    if t_max >= t2:
        t2_get = t_max
    else:
        t2_get = t2
    t1_str = t1_get.strftime('%Y-%m-%d')
    t2_str = t2_get.strftime('%Y-%m-%d')
    make_obs_Qtj_file(t1_str,t2_str,fn_qtj_obs)    

def make_obs_Qtj_file(t1_str,t2_str,fn_qtj_obs):    
    file_url = ('https://waterdata.ibwc.gov/AQWebportal/Export/BulkExport?DateRange=Custom&StartTime=' + 
            t1_str + '%2000%3A00&EndTime=' + 
            t2_str + '%2000%3A00&TimeZone=0&Calendar=CALENDARYEAR&Interval=PointsAsRecorded&Step=1&ExportFormat=csv&TimeAligned=True&RoundData=False&IncludeGradeCodes=False&IncludeApprovalLevels=False&IncludeQualifiers=False&IncludeInterpolationTypes=False&Datasets[0].DatasetName=Discharge.Best%20Available%4011013300&Datasets[0].Calculation=Instantaneous&Datasets[0].UnitId=128&_=1754421522237')
    local_save_path = fn_qtj_obs
    download_ibwc_file(file_url, local_save_path)


def get_tj_observed_flow(t_riv,pkl_fnm,method='raw_interp'):
    # this function returns the observed tj flow on the datetimes in t_riv

    PFM = initfuns.get_model_info(pkl_fnm)

    # first check to see if the observations exist for the times t_riv
    # for testing
#    PFM['qtj_obs_fname_full'] = '/dataSIO/PHM_Simulations/raw_download/qtj_obs_data/qtj_raw_20200101_20250901.csv'

    fn_qtj_obs = PFM['qtj_obs_fname_full']
    print('the raw tj river discharge is in the file ', fn_qtj_obs)
    print('check and see if this file has the data...')
    if os.path.exists(fn_qtj_obs):
        print(f"'{fn_qtj_obs}' exists. Checking to see if the data in it covers the time range:")
        t1 = t_riv[0]  - 7 * timedelta(days=1)
        t2 = t_riv[-1] + 7 * timedelta(days=1)
        print(f"'{t1}' to '{t2}'")
        has_data = check_qtj_obs_file(fn_qtj_obs,t1,t2)
        if has_data:
            print(f"'{fn_qtj_obs}' has the data we need. Retrieving it from the file...")
            t_tj_raw, q_tj_raw = get_all_tj_observed_data(fn_qtj_obs)
        else:
            print(f"'{fn_qtj_obs}' did not have data we need. Making a new file...")
            get_more_qtj_obs_data(fn_qtj_obs,t1,t2)
            t_tj_raw, q_tj_raw = get_all_tj_observed_data(fn_qtj_obs)

    else:    
        print(f"'{fn_qtj_obs}' does not exist. Need to make.")
        print(f"Making it based on the hindcast times and padding by 7 days on each end.")
        t1 = PFM['sim_start_time'] - 7 * timedelta(days=1)
        t2 = PFM['sim_end_time']   + 7 * timedelta(days=1)
        t1_str = t1.strftime('%Y-%m-%d')
        t2_str = t2.strftime('%Y-%m-%d')
        make_obs_Qtj_file(t1_str,t2_str,fn_qtj_obs)
        t_tj_raw, q_tj_raw = get_all_tj_observed_data(fn_qtj_obs)    

    if method == 'raw_interp':
        t_original = (t_tj_raw.astype('datetime64[ns]')).astype('int64')
        t_i = (t_riv.astype('datetime64[ns]')).astype('int64')
        q_tj = np.interp(t_i, t_original, q_tj_raw)
        # now q_tj_raw is interpolated to the time stamps of t_riv

    return q_tj


def make_flat_q(qi,qcut):
    # this flattens a time series of qi so that values don't excede qcut
    # it redistributes the flow to later times
    ib = np.argwhere(qi>qcut)
    if len(ib)>0:
        print('there was TJR flow > ', qcut, ' m3/s')
        print('so Q TJR will be capped at ', qcut, ' m3/s')
        
    # need to remove ib if it equals len(qi)
    i_last = np.argwhere( ib == len(qi)-1 )
    if len(i_last)>0:
        ib = np.delete(ib,i_last)
    
    # main loop to move q to later times...
    while len(ib)>0:
        dq = qi-qcut
        q2 = qi.copy()
        q2[ib] = qcut
        q2[ib+1] = q2[ib+1] + dq[ib]
        ib = np.argwhere(q2>qcut)

        if len(ib) > 0:
            i_last = np.argwhere( ib == len(qi)-1 )
            # remove last index.
            if len(i_last)>0:
                ib = np.delete(ib,i_last)
                # hook in case piles up at the end...
                q2[-1]=qcut
                if len(ib) == 1:
                    ib = []
 
        qi = q2

    return qi


def get_tj_observed_flow_qmax(t_riv,pkl_fnm):

    PFM = initfuns.get_model_info(pkl_fnm)

    # first check to see if the observations exist for the times t_riv
    # for testing
#    PFM['qtj_obs_fname_full'] = '/dataSIO/PHM_Simulations/raw_download/qtj_obs_data/qtj_raw_20200101_20250901.csv'

    fn_qtj_obs = PFM['qtj_obs_fname_full']
    print('the raw tj river discharge is in the file ', fn_qtj_obs)
    print('check and see if this file has the data...')
    if os.path.exists(fn_qtj_obs):
        print(f"'{fn_qtj_obs}' exists. Checking to see if the data in it covers the time range:")
        t1 = t_riv[0]  - 7 * timedelta(days=1)
        t2 = t_riv[-1] + 7 * timedelta(days=1)
        print(f"'{t1}' to '{t2}'")
        has_data = check_qtj_obs_file(fn_qtj_obs,t1,t2)
        if has_data:
            print(f"'{fn_qtj_obs}' has the data we need. Retrieving it from the file...")
            t_tj_raw, q_tj_raw = get_all_tj_observed_data(fn_qtj_obs)
        else:
            print(f"'{fn_qtj_obs}' did not have data we need. Making a new file...")
            get_more_qtj_obs_data(fn_qtj_obs,t1,t2)
            t_tj_raw, q_tj_raw = get_all_tj_observed_data(fn_qtj_obs)

    else:    
        print(f"'{fn_qtj_obs}' does not exist. Need to make.")
        print(f"Making it based on the hindcast times and padding by 7 days on each end.")
        t1 = PFM['sim_start_time'] - 7 * timedelta(days=1)
        t2 = PFM['sim_end_time']   + 7 * timedelta(days=1)
        t1_str = t1.strftime('%Y-%m-%d')
        t2_str = t2.strftime('%Y-%m-%d')
        make_obs_Qtj_file(t1_str,t2_str,fn_qtj_obs)
        t_tj_raw, q_tj_raw = get_all_tj_observed_data(fn_qtj_obs)    


    t_original = (t_tj_raw.astype('datetime64[ns]')).astype('int64')

    t0 = datetime(2025,1,1,0,0,0)
    t2 = datetime(2025,9,1,0,0,0)
    dt_riv = timedelta(minutes=15) # this is the dt for the river file
    t2 = np.arange(t0-dt_riv,t2+dt_riv,dt_riv)

    t_i = (t2.astype('datetime64[ns]')).astype('int64')
    q_tj_i = np.interp(t_i, t_original, q_tj_raw)

    if 'TJR_Qmax' in PFM:
        Qmax = PFM['TJR_Qmax']
    else:
        Qmax = 100

    print('cutting off Q with a maximum value of ', str(Qmax), ' m3/s')
    q_flat = make_flat_q(q_tj_i,Qmax)

    t_og = (t_i.astype('datetime64[ns]')).astype('int64')
    t_riv2 = (t_riv.astype('datetime64[ns]')).astype('int64')
    q_tj = np.interp(t_riv2, t_og, q_flat)
    # now q_tj_raw is interpolated to the time stamps of t_riv

    make_plot = 1
    if make_plot == 1:
        fig, ax = plt.subplots()
        p1=ax.plot(t_tj_raw,q_tj_raw,label='raw')
        p2=ax.plot(t_i,q_tj_i,label='interp')
        p3=ax.plot(t_i,q_flat,label='flattened')
        p4=ax.plot(t_riv,q_tj,color='k',label='Q_TJhind')
        t1 = np.min(t_riv) - timedelta(hours = 12)
        t2 = np.max(t_riv) + timedelta(hours = 12)
        ax.set_xlim(t1,t2)

        plt.ylabel('discharge [m3/s]')
        fn_out = '/scratch/PHM_Simulations/riv_ibwc_raw/LV4_Forecast/Plot/riv_plot.png'
        print('made figure: ', fn_out)
        plt.savefig(fn_out, dpi=300)


    return q_tj


def get_all_tj_observed_data(fn_qtj_obs):
    # this returns all of the data in fn_qtj_obs
    # both time and q [m3/s]
    data = load_csv_skip_header_footer(fn_qtj_obs, header_rows=5, footer_rows=1, delimiter=',')
    
    t_obs2 = []
    q_obs2 = []
    for row in data:
        t_obs2.append(datetime.strptime(row[0],'%Y-%m-%d %H:%M:%S'))
        q_obs2.append(float(row[1]))

    t_obs = np.array(t_obs2)
    q_obs = np.array(q_obs2)
    return t_obs, q_obs

def file_url_exists(url):
    """
    Checks if a file at the given URL exists and is accessible.

    Args:
        url (str): The URL of the file to check.

    Returns:
        bool: True if the file exists and is accessible (returns a 200, 301, or 302 status code), 
              False otherwise.
    """
    try:
        # Create a Request object and set the method to 'HEAD'
        req = urllib.request.Request(url, method='HEAD')
        
        # Open the URL and get the response
        with urllib.request.urlopen(req) as response:
            # Check for successful status codes (200 OK, 301 Moved Permanently, 302 Found)
            return response.getcode() in (200, 301, 302)
    except HTTPError as e:
        # Handle HTTP errors (e.g., 404 Not Found, 403 Forbidden)
        print(f"HTTP Error for {url}: {e.code} - {e.reason}")
        return False
    except URLError as e:
        # Handle URL errors (e.g., network issues, invalid URL)
        print(f"URL Error for {url}: {e.reason}")
        return False
    except Exception as e:
        # Catch any other unexpected errors
        print(f"An unexpected error occurred for {url}: {e}")
        return False
    
def get_river_flow_nwm(yyyymmddhh,t_pfm_str,pkl_fnm):
    # yyyymmddhh is the start time of the river forecast
    # t_pfm_str [in yyyymmddhh] is the start time of the PFM forecast
    # this is coded to work only if t_pfm is larger than yyyymmddhh, the river forecast start time
    # we will typically use t_fore = yyyymmddhh + 6 hr. Using the previous river forecast ensures 
    # that the river forecast is posted to their server
    PFM = initfuns.get_model_info(pkl_fnm)
    file_out = PFM['river_pckl_file_full']
    #file_out = '/scratch/PFM_Simulations/LV4_Forecast/Forc/river_Q.pkl'
    # this function gets the river discharge for Sweetwater, Otay, and TJR from 
    # the National Water Model. We use the reaches closest to the ocean.

    reach_ids = [948070199, 20331702, 20324441]
    reach_ids = np.array(reach_ids)
    #            SW         Otay      TJR 20324441 is last segment near ocean.

    t_nwm = datetime.strptime(yyyymmddhh,'%Y%m%d%H')
    t_pfm = datetime.strptime(t_pfm_str,'%Y%m%d%H')
    delta_t = t_pfm - t_nwm # this should be 6 in hours
    delta_t_hr = delta_t.total_seconds() / 3600 # this should be an integer 6

    yyyymmdd = yyyymmddhh[0:8]
    hh = yyyymmddhh[8:]
    fore_type = 'medium_range_blend' # short_range, long_range, etc.
    nhr = 24 * PFM['forecast_days']
    hrs = delta_t_hr + np.arange(0,nhr+3,1) # data is at 1 hr intervals, we will loop through this to get the data...
                                            # the +3 here is to get 2 extra hours of data. this is needed to get riv.nc 
                                            # to work correctly.
    url = get_nwm_base_url(yyyymmddhh, fore_type)
    fname = ['nwm.t','z.'+fore_type+'.channel_rt.f','.conus.nc']
    #nwm.t00z.medium_range_blend.channel_rt.f001.conus.nc

    tmpnc = PFM['lv4_forc_dir'] + '/river_tmp.nc'
    t3 = [None] * (len(hrs))
    Q = np.zeros((len(hrs),3))
    cnt1 = 0
    for hr in hrs:
        hr_str = str(int(hr)).zfill(3)
        fn = fname[0] + hh + fname[1] + hr_str + fname[2]
        url_tot = url + '/' + fn
        rc = file_url_exists(url)
        if rc:
            # get the file
            response = requests.get(url_tot)
            # Check if the request was successful
            if response.status_code == 200:
                # Write the content to a temporary file
                with open(tmpnc, "wb") as f:
                    f.write(response.content)

                # Open the NetCDF file using netCDF4
                with nc.Dataset(tmpnc) as ds:
                    # Access the data variables
                    rids = ds.variables['feature_id'][:]
                    t = ds.variables['time']
                    qq = ds.variables['streamflow'][:]
                    t2 = num2date(t[:],t.units)
                    t2 = np.array([datetime(year=date.year, month=date.month, day=date.day, 
                              hour=date.hour, minute=date.minute, second=date.second) for date in t2])
                    t3[cnt1] = t2
            
                # note, this block of code is in the hour loop and grabs only the data for the rivers we want.
                ig = [None]*3
                cnt=0 # this is the reach_id index counter
                for rids0 in reach_ids:
                    ig= np.argwhere(rids==rids0)
                    Q[cnt1,cnt] = qq[ig]
                    cnt=cnt+1

                cnt1 = cnt1+1 # this is the hour index counter
        else:
            print('we were trying to NWM river data from the url_tot:')
            print(url_tot)
            print('There were problems. River pickle file will not be made.')
            print('exiting this function...')
            sys.exit(1)


    plot_it = 0
    if plot_it == 1:
        fig, ax = plt.subplots()
        p1=ax.plot(t3,Q[:,0],label='Sweet Water')
        p2=ax.plot(t3,Q[:,1],label='Otay Mesa')
        p3=ax.plot(t3,Q[:,2],label='TJ')

        plt.legend()
        plt.setp(plt.xticks()[1], rotation=30, ha='right') # ha is the same as horizontalalignment
        plt.ylabel('discharge [m3/s]')
        plt.title('PFM forecast time is: ' + t_pfm_str + ' | river forecast time is: ' + yyyymmddhh )
        fn_out = PFM['lv4_plot_dir'] + '/river_discharge_' + PFM['yyyymmdd'] + PFM['hhmm'] + '.png'
        plt.savefig(fn_out, dpi=300)

    QQ = dict()
    QQ['time'] = t3 # t3 = list? of np.array datetimes ?
    # previous XWu LV4 simulations capped TJR Q at 150 m3/s. We might want to do that here?
    QQ['discharge'] = Q
    QQ['reach_ids'] = reach_ids
    QQ['readme'] = 'discharge is in m3/s. reach_ids correspond to Sweetwater, Otay, TJR. they are the columns of discharge'

    with open(file_out,'wb') as fp:
        pickle.dump(QQ,fp, protocol=pickle.HIGHEST_PROTOCOL)
        print('\nriver discharge data saved as pickle file')

    return 0

def get_river_temp(t_riv,pkl_fnm):
    # triv is days past reference time, what we interpolate to...
    PFM = initfuns.get_model_info(pkl_fnm)
    fatm = PFM['lv4_forc_dir'] + '/' + PFM['lv4_atm_file'] 
    RMG = grdfuns.roms_grid_to_dict(PFM['lv4_grid_file'])
    #print(RMG.keys())

    ds = nc.Dataset(fatm)
    temp_air = ds['Tair'][:]
    t_air = ds['tair_time'][:]
    msk2d = RMG['mask_rho']
    msk3d = np.broadcast_to( msk2d==0 , temp_air.shape)
    temp_river = np.mean(temp_air[msk3d])
    nt,_,_ = np.shape(temp_air)
    temp_river_time0 = np.zeros(nt)
    for a in np.arange(nt):
        tmp = temp_air[a,:,:]
        temp_river_time0[a] = np.mean( tmp[msk2d==0] )

    Fz = interp1d(t_air,temp_river_time0,bounds_error=False,kind='linear',fill_value=(temp_river_time0[0],temp_river_time0[-1]))
                
    temp_river_time = Fz(t_riv)
    t_riv_dt = PFM['modtime0'] + t_riv * timedelta(days=1)

    plot_it = 1
    if plot_it == 1:
        fig, ax = plt.subplots()
        p1=ax.plot(t_riv_dt,temp_river_time)
        plt.setp(plt.xticks()[1], rotation=30, ha='right') # ha is the same as horizontalalignment
        plt.ylabel('river_temperature [C]')
        plt.title('all 3 rivers have this temperature for: ' + PFM['sim_time_1'].strftime('%Y%m%d%H') )
        fn_out = PFM['lv4_plot_dir'] + '/river_temperature_' + PFM['sim_time_1'].strftime('%Y%m%d%H') + '.png'
        plt.savefig(fn_out, dpi=300)

    # temp_river is the mean over land and time
    # temp_river_time is the mean over land at each time stamp.
    return temp_river, temp_river_time

def download_ibwc_file(url, save_path):
    """
    Downloads a file from a given URL and saves it to a specified path.

    Args:
        url (str): The URL of the file to download.
        save_path (str): The local path where the file will be saved.
    """
    try:
        # Send a GET request to the URL
        response = requests.get(url, stream=True) # Use stream=True for large files

        # Check if the request was successful (status code 200)
        if response.status_code == 200:
            # Create the directory if it doesn't exist
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            # Write the content of the response to a local file
            with open(save_path, 'wb') as file:
                for chunk in response.iter_content(chunk_size=8192):
                    file.write(chunk)
            print(f"File downloaded successfully: {save_path}")
        else:
            print(f"Failed to download file. Status code: {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"Error during download: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

def load_csv_skip_header_footer(filepath, header_rows=1, footer_rows=0, delimiter=','):
    """
    Loads a CSV file, skipping a specified number of header and footer rows.

    Args:
        filepath (str): The path to the CSV file.
        header_rows (int): The number of rows to skip from the beginning (header).
                           Defaults to 1 (skipping a single header row).
        footer_rows (int): The number of rows to skip from the end (footer).
                           Defaults to 0 (no footer rows skipped).
        delimiter (str): The character used to separate values in the CSV.
                         Defaults to a comma.

    Returns:
        list: A list of lists, where each inner list represents a row of data
              from the CSV file, with header and footer rows removed.
    """
    data = []
    with open(filepath, 'r', newline='') as csvfile:
        reader = csv.reader(csvfile, delimiter=delimiter)

        # Read all rows into a temporary list
        all_rows = list(reader)

        # Determine the effective start and end indices for data rows
        start_index = header_rows
        end_index = len(all_rows) - footer_rows

        # Extract the data rows
        if start_index < end_index:  # Ensure there are data rows to extract
            data = all_rows[start_index:end_index]

    return data

def get_observed_TJriver_flow(custom_range,t1_str,t2_str,pkl_fnm):
    #t1_str = '2024-10-10'
    #t2_str = '2024-10-17'
    PFM = initfuns.get_model_info(pkl_fnm)


    if custom_range:
        file_url = ('https://waterdata.ibwc.gov/AQWebportal/Export/BulkExport?DateRange=Custom&StartTime=' + 
            t1_str + '%2000%3A00&EndTime=' + 
            t2_str + '%2000%3A00&TimeZone=0&Calendar=CALENDARYEAR&Interval=PointsAsRecorded&Step=1&ExportFormat=csv&TimeAligned=True&RoundData=False&IncludeGradeCodes=False&IncludeApprovalLevels=False&IncludeQualifiers=False&IncludeInterpolationTypes=False&Datasets[0].DatasetName=Discharge.Best%20Available%4011013300&Datasets[0].Calculation=Instantaneous&Datasets[0].UnitId=128&_=1754421522237')
    else:
        file_url = 'https://waterdata.ibwc.gov/AQWebportal/Export/BulkExport?DateRange=Days7&TimeZone=0&Calendar=CALENDARYEAR&Interval=PointsAsRecorded&Step=1&ExportFormat=csv&TimeAligned=True&RoundData=False&IncludeGradeCodes=False&IncludeApprovalLevels=False&IncludeQualifiers=False&IncludeInterpolationTypes=False&Datasets[0].DatasetName=Discharge.Best%20Available%4011013300&Datasets[0].Calculation=Instantaneous&Datasets[0].UnitId=128&_=1754417066794'


    #local_save_path = "/home/mspydell/research/LV4_river_stuff/IBWC_Qtrje_custom.csv"
    local_save_path = PFM['qtj_obs_fname_full']

    download_ibwc_file(file_url, local_save_path)
    data = load_csv_skip_header_footer(local_save_path, header_rows=5, footer_rows=1, delimiter=',')
    t_obs2 = []
    q_obs2 = []
    for row in data:
        t_obs2.append(datetime.strptime(row[0],'%Y-%m-%d %H:%M:%S'))
        q_obs2.append(float(row[1]))

    t_obs = np.array(t_obs2)
    q_obs = np.array(q_obs2)

    return t_obs, q_obs

def get_forecasted_Q_IBWC(pkl_fnm):
    #file_in = '/scratch/PFM_Simulations/LV4_Forecast/Forc/river_Q.pkl'
    PFM = initfuns.get_model_info(pkl_fnm)

    file_in= PFM['river_pckl_file_full']
    with open(file_in,'rb') as fp:
        NWM = pickle.load(fp)

    t_nwm = NWM['time']
    q_nwm = NWM['discharge'][:,2]

    # if the 1st argument below is False, then we get the most recent 7 days of data
    # if True, then from '2025-08-01' to '2025-08-08' etc
    # the last time stamp is about 1-2 hours before current time. Nice!
    tobs,Qobs = get_observed_TJriver_flow(False,'2025-08-01','2025-08-08',pkl_fnm)

    tobs_end = tobs[-1]

    #tf_dt is the start time of the forecast in datetime
    tf_dt = t_nwm[0] #datetime.strptime(t_fore,'%Y%m%d%H')
    start_time = tf_dt - 1 * timedelta(days=1)
    start_time_2 = tf_dt - 5 * timedelta(days=1)
    end_time = tf_dt

    # Create a boolean mask
    # This directly compares datetime objects within the array
    if tobs_end < start_time:
        # just use the last day. This should not be used
        mask = tobs >= (tobs_end - 1*timedelta(days=1))
        print('using just the last day of Qobs for average. Should not really be here.')
        print('as the tobs and tnwm do not overlap properly')
    else:
        mask = (tobs >= start_time) & (tobs <= end_time)

        # Get the indices where the mask is True
    indices = np.where(mask)[0]
        # take the mean over these indices
        # this is persistence!
    Qb1 = np.mean( Qobs[indices] )

    if tobs_end < start_time_2:
        # just use the last day. This should not be used
        mask = tobs >= (tobs_end - 5 *timedelta(days=1))
        print('using just the last 5 days of Qobs for average. Should not really be here.')
        print('as the tobs and tnwm do not overlap properly')
    else:
        mask3 = (tobs >= start_time_2) & (tobs <= end_time)
    
    i2 = np.where(mask3)[0]

    use_clim = 0
    if use_clim == 1:
        PFM['Q_tjr_climatology'] = 0.27
        Qb2 = PFM['Q_tjr_climatology'] # hard coded
    else:
        if len(i2) == 0:
            Qb2 = np.mean( Qobs ) # just take the mean of the whole thing for a number
        else:
            Qb2 = np.mean( Qobs[i2] ) # this is super persistence

    
    # here is the persistence forecast
    Qf_p = Qb1*np.ones(np.shape(t_nwm))
    Qf_sp = Qb2*np.ones(np.shape(t_nwm))

    # here is persistence + NMW'
    Qf_pnwm = Qf_p + q_nwm - q_nwm[0]
    
    # set up alpha
    dt = t_nwm - t_nwm[0]
    dt_sec = []
    for dtt in dt:
        dt_sec.append(dtt / np.timedelta64(1, 's'))
    dt_day = np.array(dt_sec) / 3600 /24
    tau_day = 0.5 # time scale to go from flow to dry
    alpha = np.exp(-dt_day / tau_day)

    # here is 1 day mean, to dry, with NWM' added too
    # this one does pretty well over all

    use_Qp_cut = 0
    use_Qp_nwmp = 0
    use_old = 0
    use_nwm_cut = 1

    if use_nwm_cut == 1:
        Q_cut = 1.0 # this is the cutoff for nwm std(Q). if bigger than this, rain.
    else:
        Q_cut = 4.0
        if Qb1 < Q_cut:
            Qc = Qf_p[:,0]
        elif Qb1 >= Q_cut:
            Qc = q_nwm

    if use_Qp_cut == 1 and Qb1 < Q_cut:
        QQ = Qc
        print('using Q = Qp as Qp<Qcut, Qcut=',Q_cut)
    elif use_Qp_cut == 1 and Qb1 >= Q_cut:
        QQ = Qc
        print('using Q = NWM as Qp>Qcut, Qcut=',Q_cut)
    elif use_Qp_nwmp == 1:
        QQ = Qf_pnwm
        print('using Q = Qp + NWM(t) - NWM(t=0)')
    elif use_old == 1:
        print('using NWM for Q (original method)')
        QQ = q_nwm
    elif use_nwm_cut == 1:
        std_nwm = np.std(q_nwm)
        print('using cutoff based on std NWM,  = ', std_nwm, ' m3/s')
        print('the std NWM cutoff is ', Q_cut, ' m3/s')
        if std_nwm > Q_cut:
            print('forecasted increased flow, use NWM')
            QQ = q_nwm
        else:
            print('no forecasted increased flow...')
            if Qb1 < Qb2:
                print('1 day < 5 day, use Q_1day')
                QQ = Qf_p
            else:
                print('1 day > 5 day, use Q_1 * alpha + Q_5 * (1-alpha)')
                QQ = Qf_p * alpha + Qf_sp * (1 - alpha)
    elif use_old == 1:
        QQ = q_nwm

    Q3 = dict()
    Q3['Q_nwm'] = q_nwm
    Q3['Q_p'] = Qf_p
    Q3['Q_sp'] = Qf_sp
    Q3['Q_pnwm'] = Qf_pnwm
    Q3['time'] = t_nwm

    # return both the time and discharge
    #river_pkl_2 = PFM['river_pkl2']
    #print('saving different Qs to ', river_pkl_2)
    #with open(river_pkl_2,'wb') as fp:
    #    pickle.dump(Q3,fp, protocol=pickle.HIGHEST_PROTOCOL)
    #    print('\nriver discharge varieties saved as pickle file')

    #t_nwm = NWM['time']
    #q_nwm = NWM['discharge'][:,2]

    plot_it = 1
    if plot_it == 1:
        print('plotting river discharge')
        fig, ax = plt.subplots()
        p1=ax.plot(t_nwm,NWM['discharge'][:,0],':',label='NWM Sweet Water')
        p2=ax.plot(t_nwm,NWM['discharge'][:,1],':',label='NWM Otay Mesa')
        p3=ax.plot(t_nwm,NWM['discharge'][:,2],linewidth=2,label='NWM TJ')
        p4=ax.plot(tobs,Qobs,label='IBWC',linewidth=2)        
        p5=ax.plot(tobs[i2],Qobs[i2],'-k',linewidth=.25)
        p6=ax.plot(t_nwm,Q3['Q_p'],label='Q_1day')
        p7=ax.plot(t_nwm,Q3['Q_sp'],label='Q_5day')
        p8=ax.plot(t_nwm,QQ,'--k',label='Q_forecast')


    #t_pfm = datetime.strptime(t_pfm_str,'%Y%m%d%H')

        t0 = PFM['fetch_time']
        t_pfm_str = t0.strftime('%Y%m%d%H')
        yyyymmddhh = (t0 - 0.25*timedelta(days=1)).strftime('%Y%m%d%H')
        plt.legend()
        plt.setp(plt.xticks()[1], rotation=30, ha='right') # ha is the same as horizontalalignment
        plt.ylabel('discharge [m3/s]')
        plt.title('PFM forecast time is: ' + t_pfm_str + ' | river forecast time is: ' + yyyymmddhh )
        fn_out = PFM['lv4_plot_dir'] + '/river_discharge_' + PFM['yyyymmdd'] + PFM['hhmm'] + '.png'
        plt.savefig(fn_out, dpi=300)

    return t_nwm, QQ


# =============================================================================
# Punta Bandera discharge from IBWC observations
#
# Two USIBWC telemetry gauges, pulled from the AQWebportal export endpoint:
#
#   SAB  Discharge.Telemetry-ADS-mgd@11-SAB-Pre      plant influent  -> Q_PB_tot
#   PB   Discharge.Telemetry-ADS-mgd@11-PUNTA-BANDERA beach channel  -> Q_PB_WW
#
# These are PARALLEL paths, not nested ones, but they share one term.  Flow is
# diverted to the beach channel before the influent gauge (direct bypass, D),
# and whatever reaches the plant beyond its capacity C goes back into the
# channel UPSTREAM of the channel gauge (overflow, O):
#
#     SAB = T + O        T = min(SAB, C)        treated, to the ocean
#     PB  = D + O        O = max(0, SAB - C)    raw, to the ocean
#
# So the total reaching the ocean is PB + T, NOT PB + SAB: the latter counts
# the overflow at both gauges.  All of PB is raw.  This is the flow chart in
# mspydell/research/Ent_obs/ipynb_files/make_river_flow_for_Kasia.ipynb.
# The return of O to the channel is the working picture, not a measurement,
# and C is the design rate (PB_SAB_CAPACITY).
#
# The key 'Q_PB_tot' is a misnomer kept for compatibility -- it is the
# influent alone, not the total.
#
# Both requests pass UnitID=128, so the CSVs arrive in m3/s already, and
# Timezone=0, so the stamps are UTC and compare directly with PFM['fetch_time'].
#
# Ported from mspydell/research/mexico_discharge/ipynb_files/explore_discharge.ipynb
# (pb_trailing_means).  Differences from the notebook, all deliberate:
#   - no plotting, and the Tijuana River gauge is not fetched (not needed here)
#   - the cache lives on /dataSIO, shared, rather than under one person's home
#   - a download failure falls back to the cached copy at ANY age rather than
#     raising, because a gauge or portal outage must not fail a forecast
#   - returns provenance alongside the numbers so the caller can say in the log
#     exactly which window produced them
# =============================================================================

PB_BASE = 'https://waterdata.ibwc.gov/AQWebportal/Export/DataSet'

_PB_COMMON = dict(Calendar='CALENDARYEAR', DateRange='EntirePeriodOfRecord',
                  UnitID='128',                      # <-- forces m3/s
                  Conversion='Instantaneous', IntervalPoints='PointsAsRecorded',
                  Step='1', ExportFormat='csv', Compressed='true',
                  RoundData='False', Timezone='0')   # <-- UTC

PB_SOURCES = {
    'SAB': dict(_PB_COMMON, DataSet='Discharge.Telemetry-ADS-mgd@11-SAB-Pre',
                ApprovalLevels='False', Qualifiers='False',
                GradeCodes='True', InterpolationTypes='True'),
    'PB':  dict(_PB_COMMON, DataSet='Discharge.Telemetry-ADS-mgd@11-PUNTA-BANDERA',
                ApprovalLevels='False', Qualifiers='False',
                GradeCodes='False', InterpolationTypes='False'),
}

# Shared, not under a home directory: more than one person runs PFM, and the
# Hydro_QC caches already live here.  2775 + g+w on the files, so either of us
# can refresh it.
PB_CACHE_DIR = '/dataSIO/PFM_Simulations/cache/PuntaBandera'

PB_MAX_CACHE_AGE_H = 6.0    # re-download when the cached zip is older than this.
                            # the notebook uses 24 h; a forecast wants fresher.
PB_MAX_STALE_DAYS  = 1.0    # how far the record may end BEFORE the forecast start
                            # and still be used.  Beyond this we use the static
                            # input.py values instead.  Was 0.5, which the data
                            # source cannot meet at 01:00: the IBWC portal runs
                            # ~20.5 h behind wall clock (measured 2026-11-04, last
                            # sample 02:30Z at 23:11Z).  The 01:00 PST forecast
                            # fetches at 09:00Z for a 00Z start, so a 12 h limit
                            # cleared the gate by only ~20 min and would fall back
                            # to the static values on any night the portal slipped.
                            # 24 h still rejects a genuinely dead gauge, and
                            # PB_MIN_COVERAGE below is the real quality guard.
PB_ZERO_RUN        = 8      # samples (2 h at 15 min).  A SAB zero-run at least
                            # this long is a telemetry dropout, not real zero flow.
PB_MIN_COVERAGE    = 0.8    # legacy fraction, reported in the log but no longer
                            # the gate.  See PB_MIN_HOURS: a FRACTION of the
                            # window is the wrong test, because it rejects a
                            # short window holding plenty of recent data while
                            # accepting a long one that averages across a
                            # regime change.  On 2026-12-08 the 1-day window
                            # held 16.5 contiguous hours of SAB ending at
                            # t_end -- a sound estimate of the current state --
                            # and was rejected at 69%, while the only window
                            # that reached 80% was the 7-day, which smeared the
                            # 12-01 bypass together with the week before it.
PB_WINDOW_DAYS     = (1, 2, 3)   # the ladder, shortest first.  Not 7: widening
                            # only ever dilutes the present with the past, so
                            # past 3 days a "mean" stops describing the state
                            # the forecast starts from.
PB_BG_WINDOW_DAYS  = (7, 14)     # the BACKGROUND ladder, used only when no
                            # nowcast window qualifies.  It answers a different
                            # question -- "what has this outfall been doing
                            # lately", not "what is it doing now" -- so the
                            # recency guard does not apply to it.  14 days is
                            # the last resort, and it replaces the hardcoded
                            # Q_PB / dye_PB, which were set in May 2025 and
                            # have not moved since: over the year to 2026-12-07
                            # the true 30-day mean ran from 0.78 to 1.82 m3/s
                            # and its dye from 0.044 to 0.514, so -1.5 at 0.39
                            # is not a bad fallback so much as one arbitrary
                            # point in a range that moves by 12x.  Shortest
                            # first, because 7 days tracks a regime change that
                            # 14 has already smoothed away: on 2026-12-07 the
                            # 7-day dye was 0.643 against an actual 0.668,
                            # while the 14-day read 0.392.
PB_BG_MIN_DAYS     = 3.0    # valid data a background window must hold, per
                            # gauge.  Deliberately low and absolute, not a
                            # fraction: a gauge dark for eleven of fourteen
                            # days should still give a background mean rather
                            # than drop through to a constant from last year.
PB_BG_MAX_STALE_DAYS = 7.0  # a background mean need not be current, so the
                            # record may end this far before the forecast
                            # start -- against PB_MAX_STALE_DAYS for a nowcast.
PB_MIN_HOURS       = 12.0   # valid data a window must hold, per gauge.  Half a
                            # day of 15 min samples is a solid mean; the test
                            # is absolute so a longer window is not rewarded
                            # merely for being longer.
PB_MAX_END_GAP_H   = 6.0    # the newest valid sample must be this close to the
                            # window's end.  This is what keeps the mean about
                            # NOW: data may be missing from the middle or the
                            # leading edge, but not from the end.
PB_SAB_CAPACITY    = 0.8    # m3/s the SAB plant can treat; influent beyond this
                            # overflows to the channel and is already in the
                            # PB gauge.  The 800 L/s design rate, not measured.
                            # The check is PB >= SAB - C (the bypass D cannot
                            # be negative): on daily means from 2025-12 to
                            # 2026-12-14 that fails by over 0.05 m3/s on 11% of
                            # days at 0.8, 3% at 0.9 and 1% at 1.0, so the real
                            # capacity may be a little higher.  The plant was
                            # still ramping up before 2025-12, so this constant
                            # is wrong for a hindcast earlier than that.
PB_SAB_ASSUMED     = 0.8    # m3/s of treated flow to assume when the channel is
                            # good but SAB has no usable window at all: the
                            # plant running at its design rate.  It only sets
                            # the dilution; the raw load is still measured.
PB_MGD_PER_CMS     = 22.824465


def _pb_cache_paths(key):
    zpath = os.path.join(PB_CACHE_DIR, key + '.zip')
    cdir  = os.path.join(PB_CACHE_DIR, key)
    return zpath, cdir


def _pb_share(path):
    """Group-writable, so whoever refreshes the cache next is not blocked."""
    try:
        os.chmod(path, os.stat(path).st_mode | 0o660)
    except OSError:
        pass


def _pb_fetch(key, force=False):
    """Return the CSV path for one IBWC dataset, downloading only when stale.

    Never raises on a network problem: if the portal is unreachable and we have
    any cached copy at all, that copy is used and the age is reported.  The
    caller decides whether the data is too old to use -- that is a data
    question, not a transport one.
    """
    import zipfile

    zpath, cdir = _pb_cache_paths(key)
    # group-writable, not whatever umask 022 gives us: this cache is shared and
    # the other person has to be able to refresh it.  makedirs' mode is masked
    # by the umask, so set it explicitly afterwards.
    for d in (PB_CACHE_DIR, cdir):
        os.makedirs(d, exist_ok=True)
        try:
            os.chmod(d, os.stat(d).st_mode | 0o2770)
        except OSError:
            pass

    have = os.path.isfile(zpath) and os.path.getsize(zpath) > 1000
    age_h = ((time.time() - os.path.getmtime(zpath)) / 3600.0) if have else None
    stale = (not have) or (age_h > PB_MAX_CACHE_AGE_H)

    if force or stale:
        url = PB_BASE + '?' + urllib.parse.urlencode(PB_SOURCES[key],
                                                     quote_via=urllib.parse.quote)
        try:
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            if len(r.content) < 1000:
                raise ValueError('response was only %d bytes' % len(r.content))
            # temp then rename: a half-written zip must never replace a good one
            tmp = zpath + '.part'
            with open(tmp, 'wb') as fh:
                fh.write(r.content)
            os.replace(tmp, zpath)
            _pb_share(zpath)
            print('   PB cache: %s downloaded, %.0f kB' % (key, len(r.content) / 1e3))
        except Exception as e:                                   # noqa: BLE001
            try:
                if os.path.exists(zpath + '.part'):
                    os.remove(zpath + '.part')
            except OSError:
                pass
            if not have:
                raise RuntimeError('PB cache: %s download failed (%s: %s) and '
                                   'there is no cached copy to fall back on'
                                   % (key, type(e).__name__, e))
            print('   PB cache: %s download FAILED (%s: %s) -- using the cached '
                  'copy, %.1f h old' % (key, type(e).__name__, e, age_h))
    else:
        print('   PB cache: %s cached, %.1f h old' % (key, age_h))

    with zipfile.ZipFile(zpath) as z:
        z.extractall(cdir)
    csvs = sorted(glob.glob(os.path.join(cdir, '*.csv')))
    if not csvs:
        raise RuntimeError('PB cache: no CSV inside ' + zpath)
    for c in csvs:
        _pb_share(c)
    return csvs[-1], os.path.getmtime(zpath)


def _pb_read_ibwc(path):
    """One IBWC export -> a pandas Series of m3/s indexed by UTC time."""
    import pandas as pd
    df = pd.read_csv(path, skiprows=1)
    df = df.rename(columns={df.columns[0]: 'time', df.columns[1]: 'Q'})
    df['time'] = pd.to_datetime(df['time'], errors='coerce')
    df['Q']    = pd.to_numeric(df['Q'], errors='coerce')
    # drops the trailing disclaimer row and the gap markers along with it
    df = df.dropna(subset=['time', 'Q'])
    s = df.set_index('time')['Q'].sort_index()
    return s[~s.index.duplicated(keep='first')]


def _pb_zero_run_lengths(s):
    """For each sample, the length of the run of exact zeros it belongs to."""
    import pandas as pd
    z = (s.values <= 0)
    grp = np.cumsum(np.concatenate(([1], np.diff(z.astype(int)) != 0)))
    run = pd.Series(z, index=s.index).groupby(grp).transform('size')
    return run.where(pd.Series(z, index=s.index), 0)


def _pb_load_series(force=False):
    """(sab, pb, meta).  SAB dropouts are NaN; PB zeros are kept as real flow.

    The asymmetry is the notebook's and it is deliberate: a long run of exact
    zeros on the plant influent gauge is the telemetry dropping out, while the
    beach channel genuinely does go to zero when nothing is being diverted.
    """
    import pandas as pd

    # The channel is the raw load, so nothing can stand in for it: a failure
    # here raises, and the caller keeps the static values.  The influent only
    # sets the dilution, so losing it costs an estimate and not the channel.
    pb_csv, pb_mtime = _pb_fetch('PB', force=force)
    pb_raw = _pb_read_ibwc(pb_csv)
    if pb_raw.empty:
        raise RuntimeError('the PB channel record is empty')
    try:
        sab_csv, sab_mtime = _pb_fetch('SAB', force=force)
        sab_raw = _pb_read_ibwc(sab_csv)
    except Exception as e:                                       # noqa: BLE001
        print('   PB cache: SAB could not be read (%s: %s); going on with the '
              'channel alone' % (type(e).__name__, e))
        sab_raw, sab_mtime = pd.Series(dtype=float), None
    if sab_raw.empty:
        sab_raw = pd.Series(dtype=float, index=pd.DatetimeIndex([]))

    # Masking long SAB zero-runs is right, and the 2026-12 bypass is the
    # evidence.  A real bypass does NOT zero this gauge: on 12-01 and 12-02 the
    # plant influent fell from 0.47 to 0.047 m3/s while the channel rose to
    # 0.97, with not one exact zero between them, and SAB + PB held at 1.0-1.2x
    # its two-week baseline -- flow moved, it did not vanish.  The zero-runs
    # only begin on 12-03, and through every one of them SAB + PB collapses to
    # 0.10-0.31x baseline.  Sewage generation does not fall 90% for sixteen
    # hours, so those zeros are the telemetry dropping out and masking them is
    # correct.  What was missing is saying so: a window thinned by dropout used
    # to be reported as simply too thin, which reads like a quiet gauge rather
    # than a broken one.  The mask is carried through for that.
    dropout = (sab_raw.astype(bool) if sab_raw.empty else
               _pb_zero_run_lengths(sab_raw) >= PB_ZERO_RUN)
    sab = sab_raw.mask(dropout)
    pb  = pb_raw.copy()

    meta = {'sab_mtime': sab_mtime, 'pb_mtime': pb_mtime,
            'sab_last': sab_raw.index.max(), 'pb_last': pb_raw.index.max(),
            'sab_dropout': dropout,
            'sab_dropout_frac': float(dropout.mean()) if len(dropout) else 0.0}
    return sab, pb, meta


def pb_trailing_means(yyyymmddhh, min_coverage=None, force=False):
    """Trailing 1-, 2- and 7-day mean Q_PB_tot and Q_PB_WW [m3/s] ending at t.

    Returns (means, prov).  means is keyed ('Q_PB_tot'|'Q_PB_WW', 1|2|7).
    prov carries everything needed to say in a log where the numbers came from.

    The window is (t_end - N days, t_end].  t_end is the requested time, unless
    the record stops before it -- then it is the last sample, which is the
    "use the 1 day average before the available data" case.  How far that is
    allowed to slip is the caller's policy, not this function's; prov reports
    the gap and the caller decides.

    t_end, stale_hours and everything else in prov are PER GAUGE.  The two
    share an end time while their records stop within PB_MAX_END_GAP_H of each
    other, as they do on any normal night, so water switching between the
    paths is averaged over the same hours.  When one gauge stops well before
    the other, each keeps its own end, so the live one is not dragged back.
    """
    import pandas as pd

    # resolved here, not as a default argument: a default is bound when the
    # function is defined, so PB_MIN_COVERAGE could be changed at runtime and
    # have no effect -- which silently made a test of the 2-day branch pass
    # without ever entering it.
    if min_coverage is None:
        min_coverage = PB_MIN_COVERAGE

    t_req = pd.to_datetime(str(yyyymmddhh), format='%Y%m%d%H')
    sab, pb, meta = _pb_load_series(force=force)
    series = {'Q_PB_tot': sab, 'Q_PB_WW': pb}

    last = {'Q_PB_tot': meta['sab_last'], 'Q_PB_WW': meta['pb_last']}
    ends = {k: (t_req if v >= t_req else v) for k, v in last.items()
            if not pd.isna(v)}
    if (len(ends) == 2 and max(ends.values()) - min(ends.values())
            <= pd.Timedelta(hours=PB_MAX_END_GAP_H)):
        ends = dict.fromkeys(ends, min(ends.values()))
    t_ends  = {k: ends.get(k) for k in last}
    stale_h = {k: (float('inf') if v is None else
                   max(0.0, (t_req - v).total_seconds() / 3600.0))
               for k, v in t_ends.items()}

    means, cover, validh, endgap, drop_h = {}, {}, {}, {}, {}
    windows = tuple(PB_WINDOW_DAYS) + tuple(PB_BG_WINDOW_DAYS)
    for name, s in series.items():
        t_end = t_ends[name]
        if t_end is None:                             # no record at all
            for nd in windows:
                means[name, nd] = float('nan')
                cover[name, nd] = validh[name, nd] = 0.0
                endgap[name, nd] = float('inf')
            continue
        dt = s.index.to_series().diff().median()      # nominal interval, 15 min
        for nd in windows:
            w = s[(s.index > t_end - pd.Timedelta(days=nd)) & (s.index <= t_end)]
            v = w.dropna()
            means[name, nd] = float(w.mean()) if w.notna().any() else float('nan')
            cover[name, nd] = float(w.notna().sum() * dt / pd.Timedelta(days=nd))
            # how much real data the window holds, and how close the newest of
            # it sits to the window's end.  These, not the fraction, are what
            # say whether the mean describes the present.
            validh[name, nd] = float(len(v) * dt / pd.Timedelta(hours=1))
            if name == 'Q_PB_tot':
                dmask = meta['sab_dropout']
                dw = dmask[(dmask.index > t_end - pd.Timedelta(days=nd))
                           & (dmask.index <= t_end)]
                drop_h[nd] = float(int(dw.sum()) * dt / pd.Timedelta(hours=1))
            endgap[name, nd] = (float('inf') if v.empty else
                                float((t_end - v.index.max())
                                      / pd.Timedelta(hours=1)))

    prov = {'t_requested': t_req, 't_end': t_ends, 'stale_hours': stale_h,
            'last_sample_sab': meta['sab_last'], 'last_sample_pb': meta['pb_last'],
            'coverage': cover, 'min_coverage': min_coverage,
            'valid_hours': validh, 'end_gap_h': endgap, 'windows': windows,
            'sab_dropout_hours': drop_h,
            'sab_mtime': meta['sab_mtime'], 'pb_mtime': meta['pb_mtime'],
            'sab_dropout_frac': meta['sab_dropout_frac']}
    return means, prov


def _pb_fmt_q(q):
    return '%7.4f m3/s (%5.2f MGD)' % (q, q * PB_MGD_PER_CMS)


def _pb_pick_window(name, means, prov):
    """Which trailing window to use for ONE gauge: (days, tier, why).

    tier is 'nowcast', 'background', or None when nothing qualifies; why says
    in words what ruled out each window that was passed over.
    """
    def usable(nd):
        # A negative mean is a broken gauge, not reversed flow -- neither path
        # can run backwards.
        return np.isfinite(means[name, nd]) and means[name, nd] >= 0.0

    stale, why = prov['stale_hours'][name], []
    if not np.isfinite(stale):
        return None, None, ['there is no record']
    if stale > PB_BG_MAX_STALE_DAYS * 24.0:
        return None, None, ['the record stops %.1f h before the forecast start, '
                            'over the %.1f h a background mean allows'
                            % (stale, PB_BG_MAX_STALE_DAYS * 24.0)]
    if stale <= PB_MAX_STALE_DAYS * 24.0:
        # SHORTEST first: widening trades a description of now for an average
        # over a regime change.
        for nd in PB_WINDOW_DAYS:
            vh, eg = prov['valid_hours'][name, nd], prov['end_gap_h'][name, nd]
            if not vh >= PB_MIN_HOURS:          # so a NaN fails too
                why.append('%d-day holds %.1f h of the %.1f h needed'
                           % (nd, vh, PB_MIN_HOURS))
            elif eg > PB_MAX_END_GAP_H:
                why.append('%d-day has its newest sample %.1f h before the end, '
                           'over the %.1f h allowed' % (nd, eg, PB_MAX_END_GAP_H))
            elif not usable(nd):
                why.append('%d-day mean is %.4f' % (nd, means[name, nd]))
            else:
                return nd, 'nowcast', why
    else:
        why.append('the record stops %.1f h back, too stale to nowcast' % stale)
    for nd in PB_BG_WINDOW_DAYS:
        vh = prov['valid_hours'][name, nd]
        if not vh >= PB_BG_MIN_DAYS * 24.0:
            why.append('%d-day background holds %.1f h of the %.1f h needed'
                       % (nd, vh, PB_BG_MIN_DAYS * 24.0))
        elif not usable(nd):
            why.append('%d-day background mean is %.4f' % (nd, means[name, nd]))
        else:
            return nd, 'background', why
    return None, None, why


def set_dynamic_PB(PFM):
    """Set PFM['Q_PB'] and PFM['dye_PB'] from the IBWC gauges.  In place.

    Returns True if the observations were used, False if the static values in
    the input .py were kept.  Never raises: every failure path keeps the static
    values and says so, because a gauge outage is not a reason to lose a
    forecast.

    Sign: PFM['Q_PB'] is NEGATIVE.  ocn_funs_forecast does
        D['river_transport'][:,5] = PFM['Q_PB'] + ...
    and a negative transport is flow INTO the domain, so the positive gauge
    reading is negated here.  Getting this wrong turns Punta Bandera into an
    intake, which is why it is asserted below rather than trusted.

    Formulation.  The plant treats what reaches it up to its capacity; the
    rest overflows into the channel and is already in the channel gauge.  The
    discharge is treated + channel, and the dye is the raw fraction of it:

        q_treat = min(q_sab, PB_SAB_CAPACITY)
        Q_PB    = -(q_treat + q_ww)
        dye_PB  =   q_ww / (q_treat + q_ww)

    The raw load Q*dye is q_ww whatever the capacity; the cap only removes
    dilution water that was never there.  It is applied to the window mean,
    not per sample: hour by hour PB >= SAB - C fails 27% of the time against
    11% for daily means, so the daily cycle is evidently smoothed between the
    gauges.

    Policy.  Each gauge picks its OWN window (_pb_pick_window), in tiers:
      1. NOWCAST -- record no more than PB_MAX_STALE_DAYS old, and the
         SHORTEST window in PB_WINDOW_DAYS holding at least PB_MIN_HOURS of
         valid data whose newest sample is within PB_MAX_END_GAP_H of the
         window's end.
      2. BACKGROUND -- no nowcast available, record no more than
         PB_BG_MAX_STALE_DAYS old, and the shortest window in
         PB_BG_WINDOW_DAYS holding PB_BG_MIN_DAYS of data.  The recency guard
         does not apply: this tier answers what the gauge has been doing
         lately, and says so in the log.
      3. Nothing usable.  For SAB, assume PB_SAB_ASSUMED and keep the measured
         channel.  For the CHANNEL, keep the static input .py values: it is the
         raw load, and nothing else can stand in for it.

    Separate windows because the two gauges do different jobs.  The raw load
    is the channel alone, so a SAB outage must not push the channel off its
    current reading; until 2026-12-15 it did, and the 2025-12-17 to 2026-01-08
    SAB outage ran on background or static values for both with a live channel
    gauge.  It also covers the plant being bypassed completely: SAB then reads
    true zeros, which are masked as dropout, so the treated flow is too high,
    but the raw load is right.

    The gate is absolute hours, not a fraction of the window: see
    PB_MIN_COVERAGE for why the fraction was the wrong test.  Gaps in the
    middle or at the leading edge are tolerated; a gap at the END is not,
    since that is what would make the mean describe the past.
    """
    q_static   = PFM.get('Q_PB')
    dye_static = PFM.get('dye_PB')

    def keep_static(why):
        print('*** PUNTA BANDERA: keeping the static input.py values ***')
        print('    reason   ' + why)
        print('    Q_PB     ' + str(q_static) + '   dye_PB ' + str(dye_static))
        return False

    t = PFM.get('fetch_time')
    if t is None:
        return keep_static('no fetch_time in the model info')
    yyyymmddhh = t.strftime('%Y%m%d%H')

    print('*** PUNTA BANDERA, dynamic from IBWC observations ***')
    try:
        means, prov = pb_trailing_means(yyyymmddhh)
    except Exception as e:                                       # noqa: BLE001
        return keep_static('could not read the gauges (%s: %s)'
                           % (type(e).__name__, e))

    SAB, PB = 'Q_PB_tot', 'Q_PB_WW'
    nd_ww,  tier_ww,  why_ww  = _pb_pick_window(PB,  means, prov)
    nd_sab, tier_sab, why_sab = _pb_pick_window(SAB, means, prov)
    if nd_ww is None:
        return keep_static('no usable window on the PB channel -- '
                           + '; '.join(why_ww))

    for lbl, nd, tier, why in (('PB channel', nd_ww, tier_ww, why_ww),
                               ('SAB influent', nd_sab, tier_sab, why_sab)):
        if tier == 'background':
            print('    NOTE  %s cannot nowcast; using its %d-day BACKGROUND mean'
                  % (lbl, nd))
            print('          (%s)' % '; '.join(why))
        elif tier is None:
            print('    NOTE  %s has no usable window (%s).' % (lbl, '; '.join(why)))
            print('          Assuming the plant treats %.2f m3/s; the channel, and '
                  'so the raw load, is still measured.' % PB_SAB_ASSUMED)
        elif why:
            print('    NOTE  %s is using its %d-day mean (%s)'
                  % (lbl, nd, '; '.join(why)))

    # The discharge at Punta Bandera is the treated flow plus the channel, and
    # the dye is the raw fraction of it (see the module header):
    #
    #     q_treat = min(q_sab, C)       the plant treats up to its capacity
    #     q_ocean = q_treat + q_ww      treated effluent + raw channel
    #     dye     = q_ww / q_ocean      bounded in [0,1] by construction
    #
    # Not q_sab + q_ww, which was used until 2026-12-15: the influent beyond C
    # overflows into the channel above its gauge, so that counted it twice.
    # The two agree whenever q_sab <= C, which includes the 2026-12 bypass.
    #
    # Before that it was q_ocean = q_sab with dye = q_ww / q_sab, which assumed
    # the channel was a SUBSET of the influent.  It is not.  Over the 20 days
    # to 2026-12-07 the two gauges correlate at -0.53, and during the bypass
    # that began 2026-12-01 the channel read up to 20x the influent -- which a
    # subset cannot do.  The old ratio then went above 1 and was clamped to a
    # dye of 1.0 while q_sab had collapsed, so 2026-12-04 forced ROMS with
    # 0.0383 m3/s at dye 1.0 (0.038 of dye mass against the static 0.585, 15x
    # too little) and logged it as a success.  Clamping an impossible ratio
    # hid the one fact that mattered: the formula's own assumption had failed.
    #
    # This ratio cannot leave [0,1], so there is nothing to clamp, and it
    # agrees with that old one to a few percent whenever the plant runs
    # normally and q_ww << q_sab (2026-11-29: 0.134 against 0.155).
    q_ww  = means[PB, nd_ww]             # beach channel, raw
    q_sab = PB_SAB_ASSUMED if nd_sab is None else means[SAB, nd_sab]
                                         # SAB-Pre influent, before the cap
    # _pb_pick_window has already refused a NaN or negative mean.

    q_treat = min(q_sab, PB_SAB_CAPACITY)
    q_over  = q_sab - q_treat            # already inside q_ww
    q_ocean = q_treat + q_ww
    if q_ocean <= 0.0:
        return keep_static('the total discharge is %.4f m3/s, not positive'
                           % q_ocean)

    dye = q_ww / q_ocean
    # The two tests above make this unreachable -- both terms are finite and
    # non-negative and the sum is positive, and IEEE addition of a positive to
    # q_ww never rounds below q_ww, so the ratio cannot exceed 1.  It is a
    # tripwire rather than a clamp: a value outside [0,1] here would mean the
    # reasoning above is wrong, and the forecast should not quietly run on it.
    # Still NOT an assert.  This function's contract is that it never raises,
    # because a gauge problem must not cost a forecast, and an assert would
    # also vanish under python -O.  So it falls back like every other failure.
    if not (0.0 <= dye <= 1.0):
        return keep_static('dye came out %r, outside [0,1], from sab=%.6f '
                           'ww=%.6f -- this should be impossible; the gauges '
                           'or the arithmetic need a look' % (dye, q_sab, q_ww))

    import datetime as _dt
    for lbl, nm, nd, tier, q in (
            ('SAB influent', SAB, nd_sab, tier_sab, q_sab),
            ('PB  channel ', PB,  nd_ww,  tier_ww,  q_ww)):
        if nd is None:
            print('    %s ' % lbl + _pb_fmt_q(q) + '   ASSUMED, no usable data')
            continue
        te = prov['t_end'][nm]
        print('    %s ' % lbl + _pb_fmt_q(q)
              + '   %d-day mean, %s: %s .. %s UTC'
              % (nd, tier, (te - _dt.timedelta(days=nd)).strftime('%Y-%m-%d %H:%M'),
                 te.strftime('%Y-%m-%d %H:%M')))
        print('                 %.1f h of data, newest %.1f h before the end (%.0f%%)'
              % (prov['valid_hours'][nm, nd], prov['end_gap_h'][nm, nd],
                 100 * prov['coverage'][nm, nd]))
    print('    SAB treated  ' + _pb_fmt_q(q_treat)
          + '   = min(influent, capacity %.2f)' % PB_SAB_CAPACITY)
    if q_over > 0.0:
        print('    SAB overflow ' + _pb_fmt_q(q_over)
              + '   to the channel; already in the PB gauge, not added')
    print('    total        ' + _pb_fmt_q(q_ocean) + '   (treated + channel)')
    # These two compare the gauges with each other, so both must be current.
    both_now = tier_ww == tier_sab == 'nowcast'
    if both_now and q_ww < q_over - 0.05:
        print('    NOTE  the channel carries less than the implied overflow; the '
              'plant is treating more')
        print('          than PB_SAB_CAPACITY, or a gauge is off.')
    if prov['sab_dropout_hours'].get(nd_sab, 0.0) > 0:
        print('    NOTE  SAB telemetry was out for %.1f h of its window; those '
              'samples are excluded,' % prov['sab_dropout_hours'][nd_sab])
        print('          not read as zero flow.')
    if both_now and q_ww > q_sab:
        # Worth saying out loud: the channel outrunning the influent is the
        # plant being bypassed, which is exactly the state the old nested
        # formula could not represent.
        print('    NOTE  the channel is carrying more than the plant influent'
              ' -- the plant is being bypassed,')
        print('          so most of this discharge is raw.')
    print('    -> PFM[\'Q_PB\']   = %.4f m3/s   (negative = into the domain)'
          % (-q_ocean))
    print('    -> PFM[\'dye_PB\'] = %.4f        (= channel / total)' % dye)
    print('    was static        Q_PB %s, dye_PB %s' % (q_static, dye_static))
    def _when(x, fmt='%Y-%m-%d %H:%M'):
        return 'none' if x is None else x.strftime(fmt)

    for lbl, nm, mt in (('SAB', SAB, prov['sab_mtime']), ('PB', PB, prov['pb_mtime'])):
        print('    %-3s record ends %s UTC (%.1f h before the forecast start), '
              'cache %s' % (lbl, _when(prov['t_end'][nm]), prov['stale_hours'][nm],
                            _when(None if mt is None else
                                  _dt.datetime.fromtimestamp(mt))))

    PFM['Q_PB']   = -float(q_ocean)
    PFM['dye_PB'] = float(dye)
    return True
