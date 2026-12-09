import os
import sys
import subprocess
import pickle
sys.path.append('../sdpm_py_util')
from datetime import datetime, timedelta
import run_funs as runfuns 
import init_funs_forecast as initfuns
import util_functions as utilfuns


class _SkippedStep:
    """Stand-in for a subprocess that was deliberately not run.

    The ocean steps in run_fore_LV1 are each followed by a
    "if ret.returncode != 0" check.  Returning this instead of re-indenting the
    whole block keeps those checks correct and keeps the diff small.
    """
    returncode = 0
import ocn_funs_forecast as ocnfuns_fore

# ---------------------------------------------------------------------------
# LV4 atm steps need more memory than the login node allows.
#
# The LV4 grid is 1141x486 -- 5.6x LV1 -- so stacking 9 atm fields over 101
# time steps needs ~3.8 GB. Each user is capped at 8 GiB on the login node and
# an interactive session routinely leaves only ~2.5 GiB free, so both atm
# steps get SIGKILLed (return code -9). Worse, atm_roms_dict_to_netcdf deletes
# the existing file before writing the new one, so a kill leaves NO atm file
# at all -- which is how 2026-08-31 lost LV4_ATM_FORCING.nc entirely.
#
# Originally LV4-atm-only. The hycom-to-roms step needs it too: on 2026-10-10
# make_all_tmp_pckl_ocnR_files_1hrzeta was SIGKILLed on urm and vrm (rc -9)
# after temp and salt had already written 1.17 GB each. It loads a 1.01 GB
# pickle and writes ~1.17 GB per variable, so it peaks near 4 GB -- fine at
# 02:10 when the login node is idle, not fine against an interactive session.
#
# If we are already inside an allocation, run in-process: we have the memory,
# and nesting srun inside srun invites trouble.
# ---------------------------------------------------------------------------
SRUN_PARTITION = 'fast-hiprio'
SRUN_MEM       = '64G'
SRUN_CPUS      = '2'
SRUN_TIME      = '00:40:00'

def in_slurm_allocation():
    return bool(os.environ.get('SLURM_JOB_ID'))

def run_cmd_maybe_srun(cmd_list, job_name):
    # run cmd_list, wrapping it in a slurm allocation when on the login node.
    # srun inherits cwd and environment, so the caller's chdir into
    # ../sdpm_py_util and the active conda env both carry over.
    if in_slurm_allocation():
        return subprocess.run(cmd_list)
    full = ['srun',
            '--partition='     + SRUN_PARTITION,
            '--mem='           + SRUN_MEM,
            '--cpus-per-task=' + SRUN_CPUS,
            '--time='          + SRUN_TIME,
            '--job-name='      + job_name] + cmd_list
    print('  -> ' + job_name + ' via srun (--mem=' + SRUN_MEM +
          ', --time=' + SRUN_TIME + ')')
    return subprocess.run(full)


#from make_LV1_dotin_and_SLURM import make_LV1_dotin_and_SLURM
#from run_slurm_LV1 import run_slurm_LV1
# the functions in here are used to make the 

def run_hind_LV1(t1str,pkl_fnm):

    MI = initfuns.get_model_info(pkl_fnm)

    t1 = datetime.strptime(t1str,'%Y%m%d%H')
    t2 = t1 + MI['forecast_days']*timedelta(days=1)
    t2str = t2.strftime("%Y%m%d%H")

    start_type = MI['lv1_use_restart'] # 0=new solution. 1=from a restart file
    lv1_use_restart = start_type
    level = 1

    print('getting the hycom data for this simulation...')
    os.chdir('../sdpm_py_util')
    # this will only work for 1 day chunks. need to fix?
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','get_hycom_hind_data',t1str,t2str,pkl_fnm]
    ret1 = subprocess.run(cmd_list)
    print('...done')     

    print('making the hycom pickle file from all hycom.nc files ...')
    t01 = datetime.now() 
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','hycom_hind_ncfiles_to_pickle',pkl_fnm]
    ret1 = subprocess.run(cmd_list)     
    os.chdir('../driver')
    print('did subprocess run correctly? ' + str(ret1.returncode) + ' (0=yes,1=no)')
    print('...done.')
    t02 = datetime.now() 
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_process =[]
    dt_process.append(t02-t01)

# now we are back to the previous code...
    use_ncks = 1 # flag to get data using ncks. if =0, then a pre saved pickle file is loaded.
    use_pckl_sav = 1
    sv_ocnR_pkl_file=1
    fr_ocnR_pkl_file=1
    frm_ICpkl_file = 1
    frm_BCpkl_file = 1
    fr_ocnR_pkl_file=1

    # what are we going to plot?
    plot_ocn = 1
    plot_ocnr = 1
    plot_atm = 1
    plot_all_atm = 1
    plot_ocn_icnc= 1
    load_plot_atm= 1
    t01 = datetime.now()
    dt_plotting = []


    # fix this for new pkl file usage !!!
    #if plot_ocn == 1:
    #    print('making some plots from: ' + hy_pckl)
    #    cmd_list = ['python','-W','ignore','plotting_functions.py','plot_ocn_fields_from_dict_pckl',hy_pckl]
    #    os.chdir('../sdpm_py_util')
    #    ret1 = subprocess.run(cmd_list)     
        #pltfuns.plot_ocn_fields_from_dict_pckl(fn_pckl)
    #    print('subprocess return code? ' + str(ret1.returncode) +  ' (0=good)')
    #    print('...done')
    #    os.chdir('../driver')
    #    t02= datetime.now()
    #    print('this took:')
    #    print(t02-t01)
    #    print('\n')
    #    dt_plotting.append(t02-t01)

    # put the ocn data on the roms grid
    print('starting: ocnfuns.hycom_to_roms_latlon(OCN,RMG)')
    t01 = datetime.now()
    os.chdir('../sdpm_py_util')
    hy_pckl = MI['lv1_forc_dir'] + '/' + MI['lv1_ocn_tmp_pckl_file']
    print('putting the hycom data in ' + hy_pckl + ' on the roms grid...')
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','make_all_tmp_pckl_ocnR_files_1hrzeta',pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret1 = run_cmd_maybe_srun(cmd_list, 'PFM_lv1_hy2grid')
    os.chdir('../driver')
    print('subprocess return code? ' + str(ret1.returncode) +  ' (0=good)')
    if ret1.returncode != 0:
        if ret1.returncode == -9:
            print('return code -9 = SIGKILL, almost certainly out of memory.')
        print('need to abort! Aborting simulation!')
        sys.exit(1)

    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','print_maxmin_HYrm_pickles',pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret1 = subprocess.run(cmd_list)     
    os.chdir('../driver')
    print('driver_run_forecast_LV1: done with hycom_to_roms_latlon')
    t02 = datetime.now()
    dt_process.append(t02-t01)
        
    print('...done with LV1 ocn_R')
    print('this took:')
    print(t02-t01)
    print('\n')
    t04 = datetime.now()

    # make the depth pickle file
    print('making the depth pickle file...')
    fname_depths = MI['lv1_forc_dir'] + '/' + MI['lv1_depth_file']
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','make_rom_depths_1hrzeta',fname_depths,pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret6 = subprocess.run(cmd_list)     
    os.chdir('../driver')
    print('subprocess return code? ' + str(ret6.returncode) +  ' (0=good)')
    print('\n')
    dt_process.append(datetime.now()-t04)
        
    t01 = datetime.now()
    lv1_use_restart = MI['lv1_use_restart']

    ocnIC_pckl = MI['lv1_forc_dir'] + '/' + MI['lv1_ocnIC_tmp_pckl_file']
    if lv1_use_restart==0:
        print('going to save OCN_IC to a pickle file: ' + ocnIC_pckl)
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocnr_2_ICdict_from_tmppkls',ocnIC_pckl,pkl_fnm]
        ret3 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('OCN IC data saved with pickle, correctly? ' + str(ret3.returncode) + ' (0=yes,1=no)')

        print('driver_run_forecast_LV1: done with ocn_r_2_ICdict')
        t02 = datetime.now()
        print('this took:')
        print(t02-t01)
        print('\n')

        ic_file_out = MI['lv1_forc_dir'] + '/' + MI['lv1_ini_file']
        print('making IC file from pickled IC: '+ ic_file_out)
        t03 = datetime.now()
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_IC_dict_to_netcdf_pckl',ocnIC_pckl,ic_file_out]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('OCN IC nc data saved, correctly? ' + str(ret4.returncode) + ' (0=yes)')

        print('done makeing IC file.')
        dt_ic = []
        t05 = datetime.now()
        dt_ic.append(t05-t01)
        #if plot_ocn_icnc == 1:
        #    print('plotting...')
        #    pltfuns.plot_ocn_ic_fields(ic_file_out)
        #    t04 = datetime.now()
        #    print('...done. this took:')
        #    print(t04-t03)
        #    print('\n')
        #    dt_plotting.append(t04-t05)
    else:
        print('going to use a restart file for the LV1 IC. Setting this up...')
        cmd_list = ['python','-W','ignore','init_funs_forecast.py','restart_setup','LV1',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        dt_ic = []
        t05 = datetime.now()
        print(t05-t01)
        dt_ic.append(t05-t01)
        # update the model information as we are now using restarts
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + MI['lv1_ini_file'] + ' to restart the simulation')
        print('with time index ' + str(MI['lv1_nrrec']))
        print('\n')
        if MI['lv1_nrrec'] < 0:
            print('WARNING RESTARTING LV1 WILL NOT WORK!!!')

    MI = initfuns.get_model_info(pkl_fnm) # refresh this
    # get the OCN_BC dictionary
    print('going to save OCN_BC to a pickle file to:')
    t01 = datetime.now()
    t04 = datetime.now()
    ocnBC_pckl = MI['lv1_forc_dir'] + '/' + MI['lv1_ocnBC_tmp_pckl_file']
    print(ocnBC_pckl) 
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocnr_2_BCdict_1hrzeta_from_tmppkls',ocnBC_pckl,pkl_fnm]
    ret4 = subprocess.run(cmd_list)     
    os.chdir('../driver')
    print('OCN BC data saved with pickle, correctly? ' + str(ret4.returncode) + ' (0=yes)')
        
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')

    bc_file_out = MI['lv1_forc_dir'] + '/' + MI['lv1_bc_file']
    print('making BC nc file from pickled BC: '+ bc_file_out)
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl_1hrzeta',ocnBC_pckl,bc_file_out]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)     
    os.chdir('../driver')
    print('OCN BC nc data saved, correctly? ' + str(ret5.returncode) + ' (0=yes)')
    print('done makeing BC nc file.')
    # Keep a stamped copy.  hycom_data/ holds only ~2 inits and is cleaned every
    # cycle, so without this there is no record of the ocean boundary a past
    # forecast actually ran with.  Stamped from the file's own first ocean_time,
    # not fetch_time, so a BC built for the wrong day is visible rather than
    # hidden.  Never fatal -- archive_lv1_bc swallows its own errors.
    utilfuns.archive_lv1_bc(pkl_fnm)
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_bc = []
    dt_bc.append(t02-t04)

    # now for the atm part... this function is different from MI
    dt_download_atm = []
    print('we are now getting the atm data...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','hind_functions.py','get_nam_hindcast_grb2s_v2',t1str,t2str,pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_download_atm.append(t02-t01)

    print('we are now converting the atm grb2 files to pickles...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','hind_functions.py','grb2s_to_pickles',t1str,t2str,pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')

    # put the atm data on the roms grid, and rotate the velocities
    # everything in this dict turn into the atm.nc file
    print('we are now putting the hind atm data on the roms LV1 grid...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','hind_functions.py','nam_pkls_2_romsatm_pkl',t1str,t2str,str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    # all the fields plotted with the data on roms grid
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm = []
    dt_atm.append(t02-t01)

    # fn_out is the name of the atm.nc file used by roms
    fn_atm_out = MI['lv1_forc_dir'] + '/' + MI['lv1_atm_file'] # LV1 atm forcing filename
    print('we are now saving ATM LV1 to ' + fn_atm_out + ' ...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.') 
    # put in a function to plot the atm.nc file if we want to
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm.append(t02-t01)

    print('driver_run_forecast_LV1:  making .in and .sb files...')
    t01 = datetime.now()
    #yyyymmdd = MI['yyyymmdd']
    #hhmm = MI['hhmm']
    os.chdir('../sdpm_py_util')
    runfuns.make_LV1_dotin_and_SLURM( pkl_fnm , 'hind' )
    print('...done.\n')

    # run command will be
    print('now running roms LV1 with slurm.')
    print('using ' + str(MI['gridinfo']['L1','nnodes']) + ' nodes.')
    print('Ni = ' + str(MI['gridinfo']['L1','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L1','ntilej']))
    runfuns.run_slurm_LV1( pkl_fnm , 'hind')
    print('...done.')
    os.chdir('../driver')
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_roms = []
    dt_roms.append(t02-t01)

def run_hind_LV2(t1str,pkl_fnm):

    level = 2
    MI = initfuns.get_model_info(pkl_fnm)
    t1 = datetime.strptime(t1str,'%Y%m%d%H')
    t2 = t1 + MI['forecast_days']*timedelta(days=1)
    t2str = t2.strftime('%Y%m%d%H')
    print('we are now putting the hind atm data on the roms LV2 grid...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','hind_functions.py','nam_pkls_2_romsatm_pkl',t1str,t2str,str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    # all the fields plotted with the data on roms grid
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm = []
    dt_atm.append(t02-t01)

    # fn_out is the name of the atm.nc file used by roms
    fn_atm_out = MI['lv2_forc_dir'] + '/' + MI['lv2_atm_file'] # LV1 atm forcing filename
    print('we are now saving ATM LV2 to ' + fn_atm_out + ' ...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.') 
    # put in a function to plot the atm.nc file if we want to
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm.append(t02-t01)

    # make the LV2_OCN_BC.pkl file
    t1 = datetime.now()
    t01 = datetime.now()
    print('driver_run_forcast_LV2: saving LV2_OCN_BC pickle file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_BC_dict_edges',str(level),pkl_fnm]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV2:  done with writing LV2_OCN_BC.pkl file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')

    # convert LV2_BC.pkl to LV2_BC.nc
    t1 = datetime.now()
    lv2_ocnBC_pckl = MI['lv2_forc_dir'] + '/' + MI['lv2_ocnBC_tmp_pckl_file']
    lv2_bc_file_out = MI['lv2_forc_dir'] + '/' + MI['lv2_bc_file']
    print('driver_run_forcast_LV2: saving LV2_OCN_BC netcdf file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl',lv2_ocnBC_pckl,lv2_bc_file_out]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_hind_LV2:  done with writing LV2_OCN_BC.nc file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_bc = []
    dt_bc.append(t2-t01)

    # make and save the LV2_IC.pkl file
    dt_ic = []
    t1=datetime.now()
    t01 = datetime.now()
    if MI['lv2_use_restart']==0:
        print('driver_run_forcast_LV2: making and saving LV2_OCN_IC pickle file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_IC_dict',str(level),pkl_fnm]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_hind_LV2:  done with writing LV2_OCN_IC.pkl file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')

        # convert the LV2_IC.pkl file to LV2_IC.nc
        t1=datetime.now()
        lv2_ocnIC_pckl = MI['lv2_forc_dir'] + '/' + MI['lv2_ocnIC_tmp_pckl_file']
        lv2_ic_file_out = MI['lv2_forc_dir'] + '/' + MI['lv2_ini_file']
        print('driver_run_forcast_LV2: saving LV2_OCN_IC netcdf file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_IC_dict_to_netcdf_pckl',lv2_ocnIC_pckl,lv2_ic_file_out]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_L21:  done with writing LV2_OCN_IC.nc file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')
        dt_ic.append(t2-t01)
    else:
        print('going to use a restart file for the LV2 IC. Setting this up...')
        cmd_list = ['python','-W','ignore','init_funs_forecast.py','restart_setup','LV2',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        dt_ic = []
        t05 = datetime.now()
        print(t05-t01)
        dt_ic.append(t05-t01)
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + MI['lv2_ini_file'] + ' to restart the simulation')
        print('with time index ' + str(MI['lv2_nrrec']))
        print('\n')
        if MI['lv2_nrrec'] < 0:
            print('WARNING RESTARTING LV2 WILL NOT WORK!!!')

    # now make .in and .sb for roms, and run roms...
    print('making .in and .sb...')
    t1=datetime.now()
    os.chdir('../sdpm_py_util')
    runfuns.make_LV2_dotin_and_SLURM( pkl_fnm ,'hind')
    print('...done')
    # run command will be
    print('now running roms LV2 with slurm.')
    print('using ' + str(MI['gridinfo']['L2','nnodes']) + ' nodes.')
    print('Ni = ' + str(MI['gridinfo']['L2','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L2','ntilej']))
    print('working...')
    runfuns.run_slurm_LV2( pkl_fnm ,'hind')
    os.chdir('../driver')
    print('running ROMS took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_roms = []
    dt_roms.append(t2-t1)


    print('archiving LV',str(level-1),' history file to /dataSIO/ (w Popen)...')
    utilfuns.archive_hind_nc('his',str(level-1),pkl_fnm)
    print('...done')

def run_hind_LV3(t1str,pkl_fnm):
    level = 3
    MI = initfuns.get_model_info(pkl_fnm)
    t1 = datetime.strptime(t1str,'%Y%m%d%H')
    t2 = t1 + MI['forecast_days']*timedelta(days=1)
    t2str = t2.strftime('%Y%m%d%H')
    print('we are now putting the hind atm data on the roms LV3 grid...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','hind_functions.py','nam_pkls_2_romsatm_pkl',t1str,t2str,str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    # all the fields plotted with the data on roms grid
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm = []
    dt_atm.append(t02-t01)

    # fn_out is the name of the atm.nc file used by roms
    fn_atm_out = MI['lv3_forc_dir'] + '/' + MI['lv3_atm_file'] # LV1 atm forcing filename
    print('we are now saving ATM LV2 to ' + fn_atm_out + ' ...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.') 
    # put in a function to plot the atm.nc file if we want to
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm.append(t02-t01)

    # make the LV3_OCN_BC.pkl file
    t1 = datetime.now()
    t01 = datetime.now()
    print('driver_run_forcast_LV3: saving LV3_OCN_BC pickle file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_BC_dict_edges',str(level),pkl_fnm]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV3:  done with writing LV3_OCN_BC.pkl file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')

    # convert LV3_BC.pkl to LV3_BC.nc
    t1 = datetime.now()
    lv3_ocnBC_pckl = MI['lv3_forc_dir'] + '/' + MI['lv3_ocnBC_tmp_pckl_file']
    lv3_bc_file_out = MI['lv3_forc_dir'] + '/' + MI['lv3_bc_file']
    print('driver_run_forcast_LV3: saving LV3_OCN_BC netcdf file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl',lv3_ocnBC_pckl,lv3_bc_file_out]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV3:  done with writing LV3_OCN_BC.nc file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_bc = []
    dt_bc.append(t2-t01)

    # make and save the LV2_IC.pkl file
    dt_ic = []
    t1=datetime.now()
    t01 = datetime.now()
    if MI['lv3_use_restart']==0:
        print('driver_run_forcast_LV3: making and saving LV3_OCN_IC pickle file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_IC_dict',str(level),pkl_fnm]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV3:  done with writing LV3_OCN_IC.pkl file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')

        # convert the LV2_IC.pkl file to LV2_IC.nc
        t1=datetime.now()
        lv3_ocnIC_pckl = MI['lv3_forc_dir'] + '/' + MI['lv3_ocnIC_tmp_pckl_file']
        lv3_ic_file_out = MI['lv3_forc_dir'] + '/' + MI['lv3_ini_file']
        print('driver_run_forcast_LV3: saving LV3_OCN_IC netcdf file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_IC_dict_to_netcdf_pckl',lv3_ocnIC_pckl,lv3_ic_file_out]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV3:  done with writing LV3_OCN_IC.nc file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')
        dt_ic.append(t2-t01)
    else:
        print('going to use a restart file for the LV3 IC. Setting this up...')
        cmd_list = ['python','-W','ignore','init_funs_forecast.py','restart_setup','LV3',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        dt_ic = []
        t05 = datetime.now()
        print(t05-t01)
        dt_ic.append(t05-t01)
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + MI['lv3_ini_file'] + ' to restart the simulation')
        print('with time index ' + str(MI['lv3_nrrec']))
        print('\n')
        if MI['lv3_nrrec'] < 0:
            print('WARNING RESTARTING LV3 WILL NOT WORK!!!')

    # now make .in and .sb for roms, and run roms...
    print('making .in and .sb...')
    t1=datetime.now()
    os.chdir('../sdpm_py_util')
    runfuns.make_LV3_dotin_and_SLURM( pkl_fnm ,'hind')
    print('...done')
    # run command will be
    print('now running roms LV3 with slurm.')
    print('using ' + str(MI['gridinfo']['L3','nnodes']) + ' nodes.')
    print('Ni = ' + str(MI['gridinfo']['L3','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L3','ntilej']))
    print('working...')
    runfuns.run_slurm_LV3( pkl_fnm ,'hind')
    os.chdir('../driver')
    print('running ROMS took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_roms = []
    dt_roms.append(t2-t1)

    print('archiving LV',str(level-1),' history file to /dataSIO/ (w Popen)...')
    utilfuns.archive_hind_nc('his',str(level-1),pkl_fnm)
    print('...done')


def run_hind_LV4(t1str,pkl_fnm):
    level = 4
    MI = initfuns.get_model_info(pkl_fnm)
    t1 = datetime.strptime(t1str,'%Y%m%d%H')
    t2 = t1 + MI['forecast_days']*timedelta(days=1)
    t2str = t2.strftime('%Y%m%d%H')
        
    print('we are now putting the hind atm data on the roms LV4 grid...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','hind_functions.py','nam_pkls_2_romsatm_pkl',t1str,t2str,str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    # all the fields plotted with the data on roms grid
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm = []
    dt_atm.append(t02-t01)

    # fn_out is the name of the atm.nc file used by roms
    fn_atm_out = MI['lv4_forc_dir'] + '/' + MI['lv4_atm_file'] # LV1 atm forcing filename
    print('we are now saving ATM LV4 to ' + fn_atm_out + ' ...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.') 
    # put in a function to plot the atm.nc file if we want to
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm.append(t02-t01)

    # make the LV4_OCN_BC.pkl file
    t1 = datetime.now()
    t01 = datetime.now()
    print('driver_run_forcast_LV4: saving LV4_OCN_BC pickle file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_BC_dict_edges',str(level),pkl_fnm]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV4: done with writing LV4_OCN_BC.pkl file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')

    # convert LV4_BC.pkl to LV4_BC.nc
    t1 = datetime.now()
    lv4_ocnBC_pckl = MI['lv4_forc_dir'] + '/' + MI['lv4_ocnBC_tmp_pckl_file']
    lv4_bc_file_out = MI['lv4_forc_dir'] + '/' + MI['lv4_bc_file']
    print('driver_run_forcast_LV4: saving LV4_OCN_BC netcdf file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl',lv4_ocnBC_pckl,lv4_bc_file_out]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV4:  done with writing LV4_OCN_BC.nc file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_bc = []
    dt_bc.append(t2-t01)

    # make and save the LV4_IC.pkl file
    dt_ic = []
    t1=datetime.now()
    t01 = datetime.now()
    if MI['lv4_use_restart']==0:
        print('driver_run_forcast_LV4: making and saving LV4_OCN_IC pickle file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_IC_dict',str(level),pkl_fnm]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV4:  done with writing LV4_OCN_IC.pkl file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')

        # convert the LV2_IC.pkl file to LV2_IC.nc
        t1=datetime.now()
        lv4_ocnIC_pckl = MI['lv4_forc_dir'] + '/' + MI['lv4_ocnIC_tmp_pckl_file']
        lv4_ic_file_out = MI['lv4_forc_dir'] + '/' + MI['lv4_ini_file']
        print('driver_run_forcast_LV4: saving LV4_OCN_IC netcdf file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','ocn_roms_IC_dict_to_netcdf_pckl',lv4_ocnIC_pckl,lv4_ic_file_out]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV4:  done with writing LV4_OCN_IC.nc file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')
        dt_ic.append(t2-t01)
    else:
        print('going to use a restart file for the LV4 IC. Setting this up...')
        cmd_list = ['python','-u','-W','ignore','init_funs_forecast.py','restart_setup','LV4',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        dt_ic = []
        t05 = datetime.now()
        print(t05-t01)
        dt_ic.append(t05-t01)
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + MI['lv4_ini_file'] + ' to restart the simulation')
        # restart_setup leaves lv4_nrrec UNSET when it found no usable restart,
        # so an unguarded MI['lv4_nrrec'] turns "there is no restart to fall
        # back to" into a bare KeyError far from the cause.  That is what
        # 2026-10-18 hit: the DA handoff gave LV4 no IC, the fall-through
        # restart was a dangling symlink, and the run died on a print.
        if 'lv4_nrrec' not in MI:
            raise RuntimeError(
                'LV4 has no initial condition: the DA handoff provided none and '
                'restart_setup (rc=' + str(ret4.returncode) + ') found no usable '
                'restart in ' + str(MI.get('restart_ncfiles_dir_in')) + '.  Provide '
                'a LV4 restart covering this forecast start, or rerun the DA so '
                'LV4 gets a handoff IC.')
        print('with time index ' + str(MI['lv4_nrrec']))
        print('\n')
        if MI['lv4_nrrec'] < 0:
            print('WARNING RESTARTING LV4 WILL NOT WORK!!!')

    t1=datetime.now()
    print('driver_run_forcast_LV4: making clm.nc, nud.nc, and river.nc files...')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_clm_nc',pkl_fnm]
    ret1 = subprocess.run(cmd_list)   
    print('clm return code: ' + str(ret1.returncode) + ' (0=good)')  
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_nud_nc',pkl_fnm]
    ret2 = subprocess.run(cmd_list)   
    print('nud return code: ' + str(ret2.returncode) + ' (0=good)')  
#    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_river_nc',pkl_fnm]
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_hind_river_nc',pkl_fnm]
    ret3 = subprocess.run(cmd_list)   
    print('river return code: ' + str(ret3.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    if ret1.returncode != 0 or ret2.returncode != 0:
        print('one or both clm or nud nc files were made incorrectly, aborting simulation!')
        sys.exit(1)
    if ret3.returncode != 0: 
        print('river nc file was made incorrectly, aborting simulation!')
        sys.exit(1)


    print('driver_run_forecast_L4:  done making clm, nud, and river.nc files.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_ic.append(t2-t1)

    ##############
    # make swan files
    t1=datetime.now()
    print('driver_run_forcast_LV4: making swan bnd and wnd files...')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','cdip_ncs_to_dict_hind',pkl_fnm]
    ret1 = subprocess.run(cmd_list)   
    print('cdip to dictionary return code: ' + str(ret1.returncode) + ' (0=good)')  
    fout = MI['lv4_forc_dir'] + '/' + MI['lv4_swan_bnd_file']
    print('making swan .bnd file...')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','mk_swan_bnd_file',fout,pkl_fnm]
    ret2 = subprocess.run(cmd_list)   
    print('...done. swan bnd file return code: ' + str(ret2.returncode) + ' (0=good)')  
    fout = MI['lv4_forc_dir'] + '/' + MI['lv4_swan_wnd_file']
    print('making swan wnd file...')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','mk_swan_wnd_file',fout,pkl_fnm]
    ret3 = subprocess.run(cmd_list)   
    print('...done. swan wnd file return code: ' + str(ret3.returncode) + ' (0 or 1 =good)')  
    t2 = datetime.now()

    if MI['swan_wind_wave_generation'] and ret3.returncode !=0:
        print('supposed to use winds in swan and')
        print('something bad happened making swan wind file, aborting simulation!')
        sys.exit(1)
       
    if ret1.returncode != 0 or ret2.returncode != 0: 
        print('something bad happened making swan files, aborting simulation!')
        sys.exit(1)

    print('...done. making swan .bnd and .wnd files took:')
    print(t2-t1)
    dt_sw = []
    dt_sw.append(t2-t1)


    # make all of the dotins
    t1=datetime.now()
    print('making LV4 ocean, swan, coupling .in and .sb...')
    os.chdir('../sdpm_py_util')
    runfuns.make_LV4_coawst_dotins_dotsb(pkl_fnm,'hind')
    print('...done')

    ################
    # run coawst LV4
    print('now running Coawst LV4 with slurm.')
    print('using ' + str(MI['gridinfo']['L4','nnodes']) + ' nodes (= ' + str(36 * MI['gridinfo']['L4','nnodes']) + ' CPUs.)')
    print('using ' + str( MI['gridinfo']['L4','ntilei']*MI['gridinfo']['L4','ntilej'] ) + ' CPUs for ROMS, with tiling:')
    print('Ni = ' + str(MI['gridinfo']['L4','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L4','ntilej']))
    print('and using ' + str(MI['gridinfo']['L4','np_swan']) + ' CPUs for SWAN.')
    print('working...')

    runfuns.run_slurm_LV4(pkl_fnm, 'hind')

    os.chdir('../driver')
    print('running COAWST took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_roms = []
    dt_roms.append(t2-t1)

    print('archiving LV',str(level-1),' history file to /dataSIO/ (w Popen)...')
    utilfuns.archive_hind_nc('his',str(level-1),pkl_fnm)
    print('...done')
    print('archiving LV',str(level),' history file to /dataSIO/ (w Popen)...')
    utilfuns.archive_hind_nc('his',str(level),pkl_fnm)
    print('...done')
    print('archiving river input file to /dataSIO/ (w Popen)...')
    utilfuns.archive_hind_nc('river',str(level),pkl_fnm)
    print('...done')


def run_fore_LV1(pkl_fnm):
    
    t01 = datetime.now()

    PFM = initfuns.get_model_info(pkl_fnm)

    initfuns.initialize_simulation(pkl_fnm)

    t1  = PFM['fetch_time']    # this is the first time of the PFM forecast
    t1str = t1.strftime('%Y%m%d%H%M')
    #print(t1str)
    # now a string of the time to start ROMS (and the 1st atm time too)
    yyyymmddhhmm_pfm = "%d%02d%02d%02d%02d" % (t1.year, t1.month, t1.day, t1.hour, t1.minute)
    t2  = t1 + PFM['forecast_days'] * timedelta(days=1)  # this is the last time of the PFM forecast

    print('\nGoing to do a PFM forecast from')
    print(t1)
    print('to')
    print(t2)

    t2str = "%d%02d%02d%02d%02d" % (t2.year, t2.month, t2.day, t2.hour, t2.minute)
    # get_hycom_foretime is a function that returns the lates hycom forecast date with data to span the PFM forecast from 
    # this functions cleans, then refreshes the hycom directory.
    # SKIP THE WHOLE OCEAN CHAIN when the initial condition is already in place
    # AND an archived boundary covers this window.  Everything between here and
    # the atm steps -- the hycom download, the pickles, the regridding, the IC,
    # the BC and the ocean diagnostic plots -- exists only to produce those two
    # files.  If both are already correct, none of it is needed, and on
    # 2026-10-14 it meant re-downloading 614 HYCOM files, about 110 minutes, for
    # a boundary that was sitting in the archive.
    #
    # Only ever true for a RERUN of a past forecast start: a new forecast's BC
    # has not been archived yet (archive_lv1_bc runs below, after it is built),
    # so operationally this is False and nothing changes.  The 'and'
    # short-circuits, so without lv1_ic_prebuilt the archive is not even read.
    skip_ocn = bool(PFM.get('lv1_ic_prebuilt', False)) and \
        utilfuns.reuse_archived_lv1_bc(pkl_fnm)
    if skip_ocn:
        print('*** LV1: initial condition prebuilt and archived boundary in '
              'place -- skipping the HYCOM download, the regridding, the IC/BC '
              'build and the ocean plots. ***')

    # Bring the cache up to date before choosing a cycle.
    #
    # The hourly cron normally leaves nothing to do here -- a minute or two --
    # but PFM starts at 01:00 and must not depend on the cron having worked.
    # If it has been down for a day the forecast catches up for itself rather
    # than quietly running on stale hycom or shortening itself, which is how a
    # broken cron would otherwise present.
    #
    # The cron fires at :00 and so does PFM, so these two collide head-on
    # rather than at some unpredictable offset. That is deliberate: whichever
    # takes the lock first does the work and the other aborts immediately,
    # and since both runs do exactly the same thing it does not matter which
    # wins. No special case for PFM, and no crontab exception for this hour.
    #
    # --wait exists (see hycom_grabber.py) and would make this one block
    # until the cron run finished instead of aborting. Left at 0 on purpose.
    # Set PFM['hycom_grabber_wait_min'] to e.g. 50 to turn it on, which is
    # worth doing only if the cron losing the race turns out to matter: the
    # case it covers is a cron that has been down long enough that the cache
    # cannot cover the forecast, where PFM would abort here, find the gap in
    # get_hycom_foretime_v2 and download while the cron run is still going.
    if not skip_ocn and PFM.get('hycom_use_cache', True):
        gb = PFM.get('hycom_grabber_budget_min', 45)
        print('bringing the hycom cache up to date before picking a cycle '
              '(hycom_grabber, budget ' + str(gb) + ' min)...')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-u','-W','ignore','hycom_grabber.py','fill',
                    '--budget', str(gb), '--pkl', pkl_fnm,
                    # Only what THIS forecast needs. Without it the grabber
                    # runs in cron mode and tops up all five retained cycles:
                    # on 2026-10-15 the cycle PFM needed was already complete
                    # and it still queued 641 files of backfill for two older
                    # ones, holding the forecast 45 min for data it had no use
                    # for. The cron keeps the rest of the cache current.
                    '--for-window', t1.strftime('%Y%m%d%H%M'),
                                    t2.strftime('%Y%m%d%H%M'),
                    '--wait', str(PFM.get('hycom_grabber_wait_min', 0)),
                    '--log', os.path.join(
                        os.path.dirname(os.path.dirname(
                            os.path.abspath(__file__))),
                        'log', 'hycom_grabber_YYYYMMDD.log'),
                    '--also-stdout']
        retg = subprocess.run(cmd_list)
        os.chdir('../driver')
        if retg.returncode != 0:
            print('hycom_grabber exited ' + str(retg.returncode) +
                  ' -- continuing. The coverage check in '
                  'get_hycom_foretime_v2 decides whether we actually have '
                  'enough, and will download if we do not.')

    print('getting the hycom forecast time...')
    print('this will clean, download new hycom files, then find the forecast date covering the PFM times.')
    t01 = datetime.now()
    yyyymmdd_hy = None if skip_ocn else \
        ocnfuns_fore.get_hycom_foretime_v2(yyyymmddhhmm_pfm,t2str,pkl_fnm)
    #print(yyyymmdd_hy)
 
    dt_download_ocn = []
    dt_download_ocn.append(datetime.now()-t01)
    
    start_type = PFM['lv1_use_restart'] # 0=new solution. 1=from a restart file
    lv1_use_restart = start_type
    level = 1

    print('\n\nwe will use the hycom forecast from')
    print(yyyymmdd_hy)
    print('for the PFM forecast.')
    print('...done.')
    t02 = datetime.now() # for keeping track of timing of the simulation
    print('this took:')
    print(t02-t01)
    print('\n')

    print('making the hycom pickle file from all hycom.nc files ...')
    t01 = datetime.now() 
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','hycom_ncfiles_to_pickle',yyyymmdd_hy,pkl_fnm]
    ret1 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
    os.chdir('../driver')
    if ret1.returncode != 0:
        print('FATAL')
        print('hycom_ncfiles_to_pickle did not work!')
        print('exiting driver_LV1 now!')
        sys.exit(1)

    print('did subprocess run correctly? ' + str(ret1.returncode) + ' (0=yes,1=no)')
    print('...done.')
    t02 = datetime.now() 
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_process =[]
    dt_process.append(t02-t01)

    # now we are back to the previous code...
    # now we are back to the previous code...
    use_ncks = 1 # flag to get data using ncks. if =0, then a pre saved pickle file is loaded.
    use_pckl_sav = 1
    sv_ocnR_pkl_file=1
    fr_ocnR_pkl_file=1
    frm_ICpkl_file = 1
    frm_BCpkl_file = 1
    fr_ocnR_pkl_file=1

    # what are we going to plot?
    plot_ocn = 0
    plot_ocnr = 0
    plot_atm = 0
    plot_all_atm = 0
    plot_ocn_icnc= 0
    load_plot_atm= 0

    # need the file names and locations of the pickle and .nc files we will save
    fn_pckl = PFM['lv1_forc_dir'] + '/' + PFM['lv1_ocn_tmp_pckl_file']
    ocnIC_pckl = PFM['lv1_forc_dir'] + '/' + PFM['lv1_ocnIC_tmp_pckl_file']
    ic_file_out = PFM['lv1_forc_dir'] + '/' + PFM['lv1_ini_file']
    bc_file_out = PFM['lv1_forc_dir'] + '/' + PFM['lv1_bc_file']
    ocnBC_pckl = PFM['lv1_forc_dir'] + '/' + PFM['lv1_ocnBC_tmp_pckl_file']
    fn_atm_out = PFM['lv1_forc_dir'] + '/' + PFM['lv1_atm_file'] # LV1 atm forcing filename

    t01 = datetime.now()
    dt_plotting = []

    if plot_ocn ==1:
        print('making some plots from: ' + fn_pckl)
        cmd_list = ['python','-W','ignore','plotting_functions.py','plot_ocn_fields_from_dict_pckl',fn_pckl,pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret1 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
        #pltfuns.plot_ocn_fields_from_dict_pckl(fn_pckl)
        print('subprocess return code? ' + str(ret1.returncode) +  ' (0=good)')
        print('...done')
        os.chdir('../driver')
        t02= datetime.now()
        print('this took:')
        print(t02-t01)
        print('\n')

    t02 = datetime.now()    
    dt_plotting.append(t02-t01)

    # put the ocn data on the roms grid
    t01 = datetime.now()
    os.chdir('../sdpm_py_util')
    hy_pckl = PFM['lv1_forc_dir'] + '/' + PFM['lv1_ocn_tmp_pckl_file']
    print('putting the hycom data in ' + hy_pckl + ' on the roms grid...')
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','make_all_tmp_pckl_ocnR_files_1hrzeta',pkl_fnm]
    os.chdir('../sdpm_py_util')
    # one allocation for the whole 18-variable loop: the subprocesses it spawns
    # inherit SLURM_JOB_ID, so they see in_slurm_allocation() and run in place
    # rather than each queueing an srun of its own.
    # same skip: the hycom-to-roms regrid, which main runs under srun rather
    # than subprocess.run -- a guard matching only subprocess.run misses it,
    # and it would run against pickles that were never written.
    ret1 = _SkippedStep() if skip_ocn else \
        run_cmd_maybe_srun(cmd_list, 'PFM_lv1_hy2grid')
    os.chdir('../driver')
    if ret1.returncode != 0:
        print('FATAL')
        print('make_all_tmp_pckl_ocnR_files_1hrzeta did not run correctly')
        if ret1.returncode == -9:
            print('return code -9 = SIGKILL, almost certainly out of memory.')
        print('exiting driver_LV1 now!')
        sys.exit(1)

    print('subprocess return code? ' + str(ret1.returncode) +  ' (0=good)')

    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','print_maxmin_HYrm_pickles',pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret1 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
    os.chdir('../driver')
    print('driver_run_forecast_LV1: done with hycom_to_roms_latlon')
    t02 = datetime.now()
    dt_process.append(t02-t01)
        
    if plot_ocnr == 1:
        print('plotting LV1 ocn_R_fields...')
        cmd_list = ['python','-W','ignore','plotting_functions.py','plot_ocn_R_fields_pckl',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret1 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
        os.chdir('../driver')
        print('subprocess return code? ' + str(ret1.returncode) +  ' (0=good)')

    t03 = datetime.now()    
    dt_plotting.append(t03-t02)

    t04 = datetime.now()

    # make the depth pickle file
    print('making the depth pickle file...')
    fname_depths = PFM['lv1_forc_dir'] + '/' + PFM['lv1_depth_file']
    print(fname_depths)
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','make_rom_depths_1hrzeta',fname_depths,pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret6 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
    os.chdir('../driver')
    print('...done makeing depth pickle file.')
    print('subprocess return code? ' + str(ret6.returncode) +  ' (0=good)')
    print('\n')
    dt_process.append(datetime.now()-t04)

    t01 = datetime.now()
    lv1_use_restart = PFM['lv1_use_restart']

    ocnIC_pckl = PFM['lv1_forc_dir'] + '/' + PFM['lv1_ocnIC_tmp_pckl_file']
    # ic_prebuilt: the initial condition is ALREADY in place (PFM_DA writes
    # one and apply_da_ics points lv{N}_ini_file at it).  use_restart == 0
    # does NOT mean "an IC was supplied" -- it means "build one from HYCOM
    # and write it to lv{N}_ini_file", which is the very path the DA IC
    # occupies.  Without this guard PFM silently overwrites the analysis
    # with a HYCOM cold start and runs from that, and the run still looks
    # like a complete success.
    if lv1_use_restart==0 and not PFM.get('lv1_ic_prebuilt', False):
        print('going to save OCN_IC to a pickle file: ' + ocnIC_pckl)
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocnr_2_ICdict_from_tmppkls',ocnIC_pckl,pkl_fnm]
        ret3 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
        os.chdir('../driver')
        if ret3.returncode != 0:
            print('FATAL')
            print('ocnr_2_ICdict_from_tmppkls did not run correctly')
            print('exiting driver_LV1 now!')
            sys.exit(1)
        
        print('OCN IC data saved with pickle, correctly? ' + str(ret3.returncode) + ' (0=yes,1=no)')

        print('driver_run_forecast_LV1: done with ocn_r_2_ICdict')
        t02 = datetime.now()
        print('this took:')
        print(t02-t01)
        print('\n')

        ic_file_out = PFM['lv1_forc_dir'] + '/' + PFM['lv1_ini_file']
        print('making IC file from pickled IC: '+ ic_file_out)
        t03 = datetime.now()
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_IC_dict_to_netcdf_pckl',ocnIC_pckl,ic_file_out]
        os.chdir('../sdpm_py_util')
        ret4 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
        os.chdir('../driver')
        if ret4.returncode != 0:
            print('FATAL')
            print('cn_roms_IC_dict_to_netcdf_pckl did not run correctly')
            print('exiting driver_LV1 now!')
            sys.exit(1)
        print('OCN IC nc data saved, correctly? ' + str(ret4.returncode) + ' (0=yes)')

        print('done makeing IC file.')
        dt_ic = []
        t05 = datetime.now()
        dt_ic.append(t05-t01)
    elif not PFM.get('lv1_ic_prebuilt', False):
        print('going to use a restart file for the LV1 IC. Setting this up...')
        cmd_list = ['python','-W','ignore','init_funs_forecast.py','restart_setup','LV1',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        dt_ic = []
        t05 = datetime.now()
        print(t05-t01)
        dt_ic.append(t05-t01)
        # update the model information as we are now using restarts
        PFM = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + PFM['lv1_ini_file'] + ' to restart the simulation')
        print('with time index ' + str(PFM['lv1_nrrec']))
        print('\n')
        if PFM['lv1_nrrec'] < 0:
            print('WARNING RESTARTING LV1 WILL NOT WORK!!!')

    else:
        # PFM_DA supplied this initial condition.  Do NOT call
        # restart_setup: it globs the restart directory and would
        # overwrite lv1_ini_file with 'none' (the DA IC lives in
        # the Forc directory, not among the restarts).
        dt_ic = []
        dt_ic.append(datetime.now()-t01)
        PFM = initfuns.get_model_info(pkl_fnm)
        print('\nLV1: using the PREBUILT (PFM_DA) initial condition '
              + str(PFM['lv1_ini_file']))
        print('with time index ' + str(PFM['lv1_nrrec']))
        print('\n')

    print('reloading PFM pkl info!')
    PFM = initfuns.get_model_info(pkl_fnm) # refresh this
    
    # get the OCN_BC dictionary
    print('going to save OCN_BC to a pickle file to:')
    t01 = datetime.now()
    t04 = datetime.now()
    ocnBC_pckl = PFM['lv1_forc_dir'] + '/' + PFM['lv1_ocnBC_tmp_pckl_file']
    print(ocnBC_pckl) 
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocnr_2_BCdict_1hrzeta_from_tmppkls',ocnBC_pckl,pkl_fnm]
    ret4 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
    os.chdir('../driver')
    if ret4.returncode != 0:
        print('FATAL')
        print('ocnr_2_BCdict_1hrzeta_from_tmppkls did not run correctly')
        print('exiting driver_LV1 now!')
        sys.exit(1)
    print('OCN BC data saved with pickle, correctly? ' + str(ret4.returncode) + ' (0=yes)')
        
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')

    bc_file_out = PFM['lv1_forc_dir'] + '/' + PFM['lv1_bc_file']
    print('making BC nc file from pickled BC: '+ bc_file_out)
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl_1hrzeta',ocnBC_pckl,bc_file_out]
    os.chdir('../sdpm_py_util')
    ret5 = _SkippedStep() if skip_ocn else subprocess.run(cmd_list)
    os.chdir('../driver')
    print('OCN BC nc data saved, correctly? ' + str(ret5.returncode) + ' (0=yes)')
    print('done makeing BC nc file.')
    # Keep a stamped copy.  hycom_data/ holds only ~2 inits and is cleaned every
    # cycle, so without this there is no record of the ocean boundary a past
    # forecast actually ran with.  Stamped from the file's own first ocean_time,
    # not fetch_time, so a BC built for the wrong day is visible rather than
    # hidden.  Never fatal -- archive_lv1_bc swallows its own errors.
    utilfuns.archive_lv1_bc(pkl_fnm)
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_bc = []
    dt_bc.append(t02-t04)

    # now for the atm part...
    #
    # ALWAYS FROM GRIBS.  get_atm_data_as_dict resolves the gribs itself --
    # local scratch, then the raw archive, then the server -- so a rerun of a
    # past date needs no special case here, and every level is built from the
    # same ECMWF data exactly as it always has been.
    #
    # Do NOT short-circuit this with an archived LV1_atm.  ALL FOUR levels read
    # lv1_forc_dir/atm_tmp_pckl_file.pkl, and this step is the only thing that
    # writes it, so skipping it leaves LV2/3/4 interpolating the PREVIOUS run's
    # pickle -- perfectly valid forcing for the wrong day, which is the
    # 2026-08-31 failure.  An earlier version of this did exactly that.
    # Recovery, when a grib is not on the server any more, is
    # atm_functions.ecmwf_from_archive restoring it from
    # Archive/ecmwf_raw -- which this step already consults before any
    # download, so there is nothing to wire in.  (There used to be a derived
    # LV1_atm archive here as a second fallback; it was removed on 2026-10-19,
    # see archive_lv1_atm's removal.)
    print('we are now getting the atm data and saving as a dict...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','get_atm_data_as_dict',pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')

    dt_download_atm = []
    dt_download_atm.append(t02-t01)
 
    # plot atm here, if we want.
    #if plot_atm == 1:
    #    print('we are now plotting the atm data...')
    #    t01 = datetime.now()
    #    pltfuns.plot_atm_fields()
    #    print('...done with plotting ATM fields')
    #    t02 = datetime.now()
    #    print('this took:')
    #    print(t02-t01)
    #    print('\n')
    #    dt_plotting.append(t02-t01)

    # put the atm data on the roms grid, and rotate the velocities
    # everything in this dict turn into the atm.nc file
    print('we are now putting the atm data on the roms LV1 grid...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','get_atm_data_on_roms_grid',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    # all the fields plotted with the data on roms grid
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm = []
    dt_atm.append(t02-t01)

    # more atm plotting could be done here

    # fn_out is the name of the atm.nc file used by roms
    fn_atm_out = PFM['lv1_forc_dir'] + '/' + PFM['lv1_atm_file'] # LV1 atm forcing filename
    print('we are now saving ATM LV1 to ' + fn_atm_out + ' ...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.') 
    # put in a function to plot the atm.nc file if we want to
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm.append(t02-t01)

    print('driver_run_forecast_LV1:  making .in and .sb files...')
    t01 = datetime.now()
    #yyyymmdd = MI['yyyymmdd']
    #hhmm = MI['hhmm']
    os.chdir('../sdpm_py_util')
    runfuns.make_LV1_dotin_and_SLURM( pkl_fnm , 'fore' )
    print('...done.\n')

    # run command will be
    print('now running roms LV1 with slurm.')
    print('using ' + str(PFM['gridinfo']['L1','nnodes']) + ' nodes.')
    print('Ni = ' + str(PFM['gridinfo']['L1','ntilei']) + ', NJ = ' + str(PFM['gridinfo']['L1','ntilej']))
    runfuns.run_slurm_LV1( pkl_fnm , 'fore')
    print('...done.')
    os.chdir('../driver')
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_roms = []
    dt_roms.append(t02-t01)

    t01=datetime.now()
    dt_plotting.append(datetime.now()-t01)

    dt_LV1 = {}
    dt_LV1['roms'] = dt_roms
    dt_LV1['ic'] = dt_ic
    dt_LV1['bc'] = dt_bc
    dt_LV1['atm'] = dt_atm
    dt_LV1['plotting'] = dt_plotting
    dt_LV1['process'] = dt_process
    dt_LV1['download_atm'] = dt_download_atm
    dt_LV1['download_ocn'] = dt_download_ocn
    dt_LV1['hycom_t0'] = yyyymmdd_hy

    fn_timing = PFM['lv1_run_dir'] + '/LV1_timing_info.pkl'
    with open(fn_timing,'wb') as fout:
        pickle.dump(dt_LV1,fout)
        print('OCN_LV1 timing info dict saved with pickle to: ',fn_timing)


def run_fore_LV2(pkl_fnm):
    MI = initfuns.get_model_info(pkl_fnm)

    level = 2
    print('\nwe are now putting the fore atm data on the roms LV2 grid...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','get_atm_data_on_roms_grid',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    # all the fields plotted with the data on roms grid
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm = []
    dt_atm.append(t02-t01)

    # fn_out is the name of the atm.nc file used by roms
    fn_atm_out = MI['lv2_forc_dir'] + '/' + MI['lv2_atm_file'] # LV1 atm forcing filename
    print('we are now saving ATM LV2 to ' + fn_atm_out + ' ...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.') 
    # put in a function to plot the atm.nc file if we want to
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm.append(t02-t01)

    # make the LV2_OCN_BC.pkl file
    t1 = datetime.now()
    t01 = datetime.now()
    print('driver_run_forcast_LV2: saving LV2_OCN_BC pickle file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_BC_dict_edges',str(level),pkl_fnm]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV2:  done with writing LV2_OCN_BC.pkl file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')

    # convert LV2_BC.pkl to LV2_BC.nc
    t1 = datetime.now()
    lv2_ocnBC_pckl = MI['lv2_forc_dir'] + '/' + MI['lv2_ocnBC_tmp_pckl_file']
    lv2_bc_file_out = MI['lv2_forc_dir'] + '/' + MI['lv2_bc_file']
    print('driver_run_forcast_LV2: saving LV2_OCN_BC netcdf file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl',lv2_ocnBC_pckl,lv2_bc_file_out]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV2:  done with writing LV2_OCN_BC.nc file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_bc = []
    dt_bc.append(t2-t01)

    # make and save the LV2_IC.pkl file
    dt_ic = []
    t1=datetime.now()
    t01 = datetime.now()
    # ic_prebuilt: the initial condition is ALREADY in place (PFM_DA writes
    # one and apply_da_ics points lv{N}_ini_file at it).  use_restart == 0
    # does NOT mean "an IC was supplied" -- it means "build one from HYCOM
    # and write it to lv{N}_ini_file", which is the very path the DA IC
    # occupies.  Without this guard PFM silently overwrites the analysis
    # with a HYCOM cold start and runs from that, and the run still looks
    # like a complete success.
    if MI['lv2_use_restart']==0 and not MI.get('lv2_ic_prebuilt', False):
        print('driver_run_forcast_LV2: making and saving LV2_OCN_IC pickle file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_IC_dict',str(level),pkl_fnm]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV2:  done with writing LV2_OCN_IC.pkl file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')

        # convert the LV2_IC.pkl file to LV2_IC.nc
        t1=datetime.now()
        lv2_ocnIC_pckl = MI['lv2_forc_dir'] + '/' + MI['lv2_ocnIC_tmp_pckl_file']
        lv2_ic_file_out = MI['lv2_forc_dir'] + '/' + MI['lv2_ini_file']
        print('driver_run_forcast_LV2: saving LV2_OCN_IC netcdf file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_IC_dict_to_netcdf_pckl',lv2_ocnIC_pckl,lv2_ic_file_out]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_L21:  done with writing LV2_OCN_IC.nc file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')
        dt_ic.append(t2-t01)
    elif not MI.get('lv2_ic_prebuilt', False):
        print('going to use a restart file for the LV2 IC. Setting this up...')
        cmd_list = ['python','-W','ignore','init_funs_forecast.py','restart_setup','LV2',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        dt_ic = []
        t05 = datetime.now()
        print(t05-t01)
        dt_ic.append(t05-t01)
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + MI['lv2_ini_file'] + ' to restart the simulation')
        print('with time index ' + str(MI['lv2_nrrec']))
        print('\n')
        if MI['lv2_nrrec'] < 0:
            print('WARNING RESTARTING LV2 WILL NOT WORK!!!')

    else:
        # PFM_DA supplied this initial condition.  Do NOT call
        # restart_setup: it globs the restart directory and would
        # overwrite lv2_ini_file with 'none' (the DA IC lives in
        # the Forc directory, not among the restarts).
        dt_ic = []
        dt_ic.append(datetime.now()-t01)
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nLV2: using the PREBUILT (PFM_DA) initial condition '
              + str(MI['lv2_ini_file']))
        print('with time index ' + str(MI['lv2_nrrec']))
        print('\n')

    # now make .in and .sb for roms, and run roms...
    print('making .in and .sb...')
    t1=datetime.now()
    os.chdir('../sdpm_py_util')
    runfuns.make_LV2_dotin_and_SLURM( pkl_fnm , 'fore')
    print('...done')
    # run command will be
    print('now running roms LV2 with slurm.')
    print('using ' + str(MI['gridinfo']['L2','nnodes']) + ' nodes.')
    print('Ni = ' + str(MI['gridinfo']['L2','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L2','ntilej']))
    print('working...')
    runfuns.run_slurm_LV2( pkl_fnm , 'fore')
    os.chdir('../driver')
    print('running ROMS took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_roms = []
    dt_roms.append(t2-t1)

    dt_plotting=[]
    t11=datetime.now()
    t22=datetime.now()
    dt_plotting.append(t22-t11)



    dt_LV2 = {}
    dt_LV2['roms'] = dt_roms
    dt_LV2['ic'] = dt_ic
    dt_LV2['bc'] = dt_bc
    dt_LV2['atm'] = dt_atm
    dt_LV2['plotting'] = dt_plotting

    fn_timing = MI['lv2_run_dir'] + '/LV2_timing_info.pkl'
    with open(fn_timing,'wb') as fout:
        pickle.dump(dt_LV2,fout)
        print('OCN_LV2 timing info dict saved with pickle to: ',fn_timing)


def run_fore_LV3(pkl_fnm):
    MI = initfuns.get_model_info(pkl_fnm)

    level = 3
    print('\nwe are now putting the fore atm data on the roms LV3 grid...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','get_atm_data_on_roms_grid',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.')
    # all the fields plotted with the data on roms grid
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm = []
    dt_atm.append(t02-t01)

    # fn_out is the name of the atm.nc file used by roms
    fn_atm_out = MI['lv3_forc_dir'] + '/' + MI['lv3_atm_file'] # LV1 atm forcing filename
    print('we are now saving ATM LV3 to ' + fn_atm_out + ' ...')
    t01 = datetime.now()
    cmd_list = ['python','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('...done.') 
    # put in a function to plot the atm.nc file if we want to
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm.append(t02-t01)

    # make the LV2_OCN_BC.pkl file
    t1 = datetime.now()
    t01 = datetime.now()
    print('driver_run_forcast_LV3: saving LV3_OCN_BC pickle file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_BC_dict_edges',str(level),pkl_fnm]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV3:  done with writing LV3_OCN_BC.pkl file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')

    # convert LV2_BC.pkl to LV2_BC.nc
    t1 = datetime.now()
    lv3_ocnBC_pckl = MI['lv3_forc_dir'] + '/' + MI['lv3_ocnBC_tmp_pckl_file']
    lv3_bc_file_out = MI['lv3_forc_dir'] + '/' + MI['lv3_bc_file']
    print('driver_run_forcast_LV3: saving LV3_OCN_BC netcdf file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl',lv3_ocnBC_pckl,lv3_bc_file_out]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV3:  done with writing LV2_OCN_BC.nc file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_bc = []
    dt_bc.append(t2-t01)

    # make and save the LV3_IC.pkl file
    dt_ic = []
    t1=datetime.now()
    t01 = datetime.now()
    # ic_prebuilt: the initial condition is ALREADY in place (PFM_DA writes
    # one and apply_da_ics points lv{N}_ini_file at it).  use_restart == 0
    # does NOT mean "an IC was supplied" -- it means "build one from HYCOM
    # and write it to lv{N}_ini_file", which is the very path the DA IC
    # occupies.  Without this guard PFM silently overwrites the analysis
    # with a HYCOM cold start and runs from that, and the run still looks
    # like a complete success.
    if MI['lv3_use_restart']==0 and not MI.get('lv3_ic_prebuilt', False):
        print('driver_run_forcast_LV3: making and saving LV3_OCN_IC pickle file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_IC_dict',str(level),pkl_fnm]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV3:  done with writing LV3_OCN_IC.pkl file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')

        # convert the LV2_IC.pkl file to LV2_IC.nc
        t1=datetime.now()
        lv3_ocnIC_pckl = MI['lv3_forc_dir'] + '/' + MI['lv3_ocnIC_tmp_pckl_file']
        lv3_ic_file_out = MI['lv3_forc_dir'] + '/' + MI['lv3_ini_file']
        print('driver_run_forcast_LV3: saving LV3_OCN_IC netcdf file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_IC_dict_to_netcdf_pckl',lv3_ocnIC_pckl,lv3_ic_file_out]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV3:  done with writing LV3_OCN_IC.nc file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')
        dt_ic.append(t2-t01)
    elif not MI.get('lv3_ic_prebuilt', False):
        print('going to use a restart file for the LV3 IC. Setting this up...')
        cmd_list = ['python','-W','ignore','init_funs_forecast.py','restart_setup','LV3',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        dt_ic = []
        t05 = datetime.now()
        print(t05-t01)
        dt_ic.append(t05-t01)
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + MI['lv3_ini_file'] + ' to restart the simulation')
        print('with time index ' + str(MI['lv3_nrrec']))
        print('\n')
        if MI['lv3_nrrec'] < 0:
            print('WARNING RESTARTING LV3 WILL NOT WORK!!!')

    else:
        # PFM_DA supplied this initial condition.  Do NOT call
        # restart_setup: it globs the restart directory and would
        # overwrite lv3_ini_file with 'none' (the DA IC lives in
        # the Forc directory, not among the restarts).
        dt_ic = []
        dt_ic.append(datetime.now()-t01)
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nLV3: using the PREBUILT (PFM_DA) initial condition '
              + str(MI['lv3_ini_file']))
        print('with time index ' + str(MI['lv3_nrrec']))
        print('\n')

    # now make .in and .sb for roms, and run roms...
    print('making .in and .sb...')
    t1=datetime.now()
    os.chdir('../sdpm_py_util')
    runfuns.make_LV3_dotin_and_SLURM( pkl_fnm , 'fore')
    print('...done')
    # run command will be
    print('now running roms LV3 with slurm.')
    print('using ' + str(MI['gridinfo']['L3','nnodes']) + ' nodes.')
    print('Ni = ' + str(MI['gridinfo']['L3','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L3','ntilej']))
    print('working...')
    runfuns.run_slurm_LV3( pkl_fnm , 'fore')
    os.chdir('../driver')
    print('running ROMS took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_roms = []
    dt_roms.append(t2-t1)

    dt_plotting = []
    t11=datetime.now()
    t22=datetime.now()
    dt_plotting.append(t22-t11)

    dt_LV3 = {}
    dt_LV3['roms'] = dt_roms
    dt_LV3['ic'] = dt_ic
    dt_LV3['bc'] = dt_bc
    dt_LV3['atm'] = dt_atm
    dt_LV3['plotting'] = dt_plotting

    fn_timing = MI['lv3_run_dir'] + '/LV3_timing_info.pkl'
    with open(fn_timing,'wb') as fout:
        pickle.dump(dt_LV3,fout)
        print('OCN_LV3 timing info dict saved with pickle to: ',fn_timing)


def run_fore_LV4(pkl_fnm):
    MI = initfuns.get_model_info(pkl_fnm)

    level = 4
    print('\nwe are now putting the fore atm data on the roms LV4 grid...')
    t01 = datetime.now()
    cmd_list = ['python','-u','-W','ignore','atm_functions.py','get_atm_data_on_roms_grid',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = run_cmd_maybe_srun(cmd_list, 'PFM_lv4_atm2grid')
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    if ret5.returncode != 0:
        raise RuntimeError(
            'LV4 get_atm_data_on_roms_grid FAILED (rc=' + str(ret5.returncode) +
            '). rc=-9 means the OOM killer. atm_roms_dict_to_netcdf '
            'deletes before it writes, so continuing would run ROMS '
            'with a missing or stale LV4_ATM_FORCING.nc.')
    os.chdir('../sdpm_py_util')
    print('...done.')
    # all the fields plotted with the data on roms grid
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm = []
    dt_atm.append(t02-t01)

    # fn_out is the name of the atm.nc file used by roms
    fn_atm_out = MI['lv4_forc_dir'] + '/' + MI['lv4_atm_file'] # LV1 atm forcing filename
    print('we are now saving ATM LV4 to ' + fn_atm_out + ' ...')
    t01 = datetime.now()
    cmd_list = ['python','-u','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
    os.chdir('../sdpm_py_util')
    ret5 = run_cmd_maybe_srun(cmd_list, 'PFM_lv4_atm2nc')
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    if ret5.returncode != 0:
        raise RuntimeError(
            'LV4 atm_roms_dict_to_netcdf FAILED (rc=' + str(ret5.returncode) +
            '). rc=-9 means the OOM killer. atm_roms_dict_to_netcdf '
            'deletes before it writes, so continuing would run ROMS '
            'with a missing or stale LV4_ATM_FORCING.nc.')
    os.chdir('../sdpm_py_util')
    print('...done.') 
    # put in a function to plot the atm.nc file if we want to
    t02 = datetime.now()
    print('this took:')
    print(t02-t01)
    print('\n')
    dt_atm.append(t02-t01)

    # make the LV2_OCN_BC.pkl file
    t1 = datetime.now()
    t01 = datetime.now()
    print('driver_run_forcast_LV4: saving LV4_OCN_BC pickle file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_BC_dict_edges',str(level),pkl_fnm]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV4:  done with writing LV4_OCN_BC.pkl file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')

    # convert LV4_BC.pkl to LV4_BC.nc
    t1 = datetime.now()
    lv4_ocnBC_pckl = MI['lv4_forc_dir'] + '/' + MI['lv4_ocnBC_tmp_pckl_file']
    lv4_bc_file_out = MI['lv4_forc_dir'] + '/' + MI['lv4_bc_file']
    print('driver_run_forcast_LV4: saving LV4_OCN_BC netcdf file')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl',lv4_ocnBC_pckl,lv4_bc_file_out]
    ret5 = subprocess.run(cmd_list)   
    print('return code: ' + str(ret5.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    print('driver_run_forecast_LV4:  done with writing LV4_OCN_BC.nc file.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_bc = []
    dt_bc.append(t2-t01)

    # make and save the LV3_IC.pkl file
    dt_ic = []
    t1=datetime.now()
    t01 = datetime.now()
    # ic_prebuilt: the initial condition is ALREADY in place (PFM_DA writes
    # one and apply_da_ics points lv{N}_ini_file at it).  use_restart == 0
    # does NOT mean "an IC was supplied" -- it means "build one from HYCOM
    # and write it to lv{N}_ini_file", which is the very path the DA IC
    # occupies.  Without this guard PFM silently overwrites the analysis
    # with a HYCOM cold start and runs from that, and the run still looks
    # like a complete success.
    if MI['lv4_use_restart']==0 and not MI.get('lv4_ic_prebuilt', False):
        print('driver_run_forcast_LV4: making and saving LV4_OCN_IC pickle file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_IC_dict',str(level),pkl_fnm]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV4:  done with writing LV4_OCN_IC.pkl file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')

        # convert the LV2_IC.pkl file to LV2_IC.nc
        t1=datetime.now()
        lv4_ocnIC_pckl = MI['lv4_forc_dir'] + '/' + MI['lv4_ocnIC_tmp_pckl_file']
        lv4_ic_file_out = MI['lv4_forc_dir'] + '/' + MI['lv4_ini_file']
        print('driver_run_forcast_LV4: saving LV4_OCN_IC netcdf file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','ocn_roms_IC_dict_to_netcdf_pckl',lv4_ocnIC_pckl,lv4_ic_file_out]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV4:  done with writing LV4_OCN_IC.nc file.') 
        print('this took:')
        t2 = datetime.now()
        print(t2-t1)
        print('\n')
        dt_ic.append(t2-t01)
    else:
        print('going to use a restart file for the LV4 IC. Setting this up...')
        cmd_list = ['python','-u','-W','ignore','init_funs_forecast.py','restart_setup','LV4',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        dt_ic = []
        t05 = datetime.now()
        print(t05-t01)
        dt_ic.append(t05-t01)
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + MI['lv4_ini_file'] + ' to restart the simulation')
        # restart_setup leaves lv4_nrrec UNSET when it found no usable restart,
        # so an unguarded MI['lv4_nrrec'] turns "there is no restart to fall
        # back to" into a bare KeyError far from the cause.  That is what
        # 2026-10-18 hit: the DA handoff gave LV4 no IC, the fall-through
        # restart was a dangling symlink, and the run died on a print.
        if 'lv4_nrrec' not in MI:
            raise RuntimeError(
                'LV4 has no initial condition: the DA handoff provided none and '
                'restart_setup (rc=' + str(ret4.returncode) + ') found no usable '
                'restart in ' + str(MI.get('restart_ncfiles_dir_in')) + '.  Provide '
                'a LV4 restart covering this forecast start, or rerun the DA so '
                'LV4 gets a handoff IC.')
        print('with time index ' + str(MI['lv4_nrrec']))
        print('\n')
        if MI['lv4_nrrec'] < 0:
            print('WARNING RESTARTING LV4 WILL NOT WORK!!!')

    t1=datetime.now()
    print('driver_run_forcast_LV4: making clm.nc, nud.nc, and river.nc files...')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_clm_nc',pkl_fnm]
    ret1 = subprocess.run(cmd_list)   
    print('clm return code: ' + str(ret1.returncode) + ' (0=good)')  
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_nud_nc',pkl_fnm]
    ret2 = subprocess.run(cmd_list)   
    print('nud return code: ' + str(ret2.returncode) + ' (0=good)')  
    # A RERUN of a past forecast start reuses the river file that start
    # actually ran with, instead of rebuilding it from today's NWM and IBWC
    # readings on an old time axis.  Returns False for a normal forecast --
    # tonight's file is not archived until after the run -- so this changes
    # nothing in operation.  Same pattern as reuse_archived_lv1_bc above.
    if utilfuns.reuse_archived_river(pkl_fnm):
        ret3 = None
    else:
        cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_river_nc',pkl_fnm]
        ret3 = subprocess.run(cmd_list)   
        print('river return code: ' + str(ret3.returncode) + ' (0=good)')  
    os.chdir('../sdpm_py_util')
    if ret1.returncode != 0 or ret2.returncode != 0:
        print('one or both clm or nud nc files were made incorrectly, aborting simulation!')
        sys.exit(1)
    if ret3 is not None and ret3.returncode != 0: 
        print('river nc file was made incorrectly, aborting simulation!')
        sys.exit(1)


    print('driver_run_forecast_L4:  done making clm, nud, and river.nc files.') 
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_ic.append(t2-t1)

    ##############
    # make swan files
    t1=datetime.now()
    print('driver_run_forcast_LV4: making swan bnd and wnd files...')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','cdip_ncs_to_dict','refresh',pkl_fnm]
    ret1 = subprocess.run(cmd_list)   
    print('cdip to dictionary return code: ' + str(ret1.returncode) + ' (0=good)')  
    fout = MI['lv4_forc_dir'] + '/' + MI['lv4_swan_bnd_file']
    print('making swan .bnd file...')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','mk_swan_bnd_file',fout,pkl_fnm]
    ret2 = subprocess.run(cmd_list)   
    print('...done. swan bnd file return code: ' + str(ret2.returncode) + ' (0=good)')  
    fout = MI['lv4_forc_dir'] + '/' + MI['lv4_swan_wnd_file']
    print('making swan wnd file...')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','mk_swan_wnd_file',fout,pkl_fnm]
    ret3 = subprocess.run(cmd_list)   
    print('...done. swan wnd file return code: ' + str(ret3.returncode) + ' (0 or 1=good)')  
    t2 = datetime.now()

    if MI['swan_wind_wave_generation'] and ret3.returncode !=0:
        print('supposed to use winds in swan and')
        print('something bad happened making swan wind file, aborting simulation!')
        sys.exit(1)
       
    if ret1.returncode != 0 or ret2.returncode != 0: 
        print('something bad happened making swan files, aborting simulation!')
        sys.exit(1)

    print('...done. making swan .bnd and .wnd files took:')
    print(t2-t1)
    dt_sw = []
    dt_sw.append(t2-t1)


    # make all of the dotins
    t1=datetime.now()
    print('making LV4 ocean, swan, coupling .in and .sb...')
    os.chdir('../sdpm_py_util')
    runfuns.make_LV4_coawst_dotins_dotsb(pkl_fnm,'fore')
    print('...done')

    ################
    # run coawst LV4
    print('now running Coawst LV4 with slurm.')
    print('using ' + str(MI['gridinfo']['L4','nnodes']) + ' nodes (= ' + str(36 * MI['gridinfo']['L4','nnodes']) + ' CPUs.)')
    print('using ' + str( MI['gridinfo']['L4','ntilei']*MI['gridinfo']['L4','ntilej'] ) + ' CPUs for ROMS, with tiling:')
    print('Ni = ' + str(MI['gridinfo']['L4','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L4','ntilej']))
    print('and using ' + str(MI['gridinfo']['L4','np_swan']) + ' CPUs for SWAN.')
    print('working...')

    runfuns.run_slurm_LV4(pkl_fnm, 'fore')

    os.chdir('../driver')
    print('...done.')
    print('this took:')
    t2 = datetime.now()
    print(t2-t1)
    print('\n')
    dt_roms = []
    dt_roms.append(t2-t1)

    # Archive the _024 SWAN restart -- the one the next cycle hotstarts from.
    # Only that one: check_and_move also leaves _000.._120, 21 sets per cycle,
    # and nothing reads the intermediates, so archiving them all would cost
    # ~785 GB for 10 days instead of ~25.  Pruned to 10 days, because 2.5 GB a
    # cycle is a different order from the grib and LV1_atm archives.
    # 'PFM' only for a real forecast.  A sandboxed run carries run_tag, and
    # passing the literal put its _testing restarts in the PFM archive tree --
    # harmless to a forecast (nothing reads that archive) but misleading to a
    # human and counted against the PFM side's 10-day prune.
    # Read the pkl rather than a local: this function names its model-info
    # dict MI, and 'PFM' (the name used elsewhere in this file) is not bound
    # here -- which is exactly how 2026-10-18 got a NameError AFTER a clean
    # 30-minute LV4 run, skipping the archive step.
    _mi_side = initfuns.get_model_info(pkl_fnm)
    _side = 'PFM' if not _mi_side.get('run_tag') else str(_mi_side['run_tag'])
    utilfuns.archive_lv4_swan_restarts(pkl_fnm, _side)
    utilfuns.prune_lv4_swan_restarts(days=10, which=_side)

 
    dt_plotting = []
    t1=datetime.now()
    t2=datetime.now()
    dt_plotting.append(t2-t1)


    dt_LV4 = {}
    dt_LV4['roms'] = dt_roms
    dt_LV4['ic'] = dt_ic
    dt_LV4['bc'] = dt_bc
    dt_LV4['atm'] = dt_atm
    dt_LV4['plotting'] = dt_plotting
    dt_LV4['swan'] = dt_sw
    #dt_LV4['web'] = dt_web

    fn_timing = MI['lv4_run_dir'] + '/LV4_timing_info.pkl'
    with open(fn_timing,'wb') as fout:
        pickle.dump(dt_LV4,fout)
        print('OCN_LV4 timing info dict saved with pickle to: ',fn_timing)

def run_fore_LV4_dotin_and_run(pkl_fnm):
    MI = initfuns.get_model_info(pkl_fnm)
    level = 4

    # make all of the dotins
    print('making LV4 ocean, swan, coupling .in and .sb...')
    os.chdir('../sdpm_py_util')
    runfuns.make_LV4_coawst_dotins_dotsb(pkl_fnm,'fore')
    print('...done')

    ################
    # run coawst LV4
    print('now running Coawst LV4 with slurm.')
    print('using ' + str(MI['gridinfo']['L4','nnodes']) + ' nodes (= ' + str(36 * MI['gridinfo']['L4','nnodes']) + ' CPUs.)')
    print('using ' + str( MI['gridinfo']['L4','ntilei']*MI['gridinfo']['L4','ntilej'] ) + ' CPUs for ROMS, with tiling:')
    print('Ni = ' + str(MI['gridinfo']['L4','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L4','ntilej']))
    print('and using ' + str(MI['gridinfo']['L4','np_swan']) + ' CPUs for SWAN.')
    print('working...')

    t0 = datetime.now()
    runfuns.run_slurm_LV4(pkl_fnm, 'fore')
    os.chdir('../driver')
    print('...done.')
    print('this took:')
    print(datetime.now()-t0)

def run_hind_simulation(t1str,lvl,pkl_fnm):
    if lvl == 'LV1':
        os.chdir('../driver')
        print('starting LV1 hindcast with subprocess...')
        cmd_list = ['python','-u','-W','ignore','driver_functions.py','run_hind_LV1',t1str,pkl_fnm]
        ret1 = subprocess.run(cmd_list)   
        print('...finished LV1 hindcast.')
        print('return code: ' + str(ret1.returncode) + ' (0=good)')  
        if ret1.returncode != 0:
            print('need to abort! Aborting simulation!')
            sys.exit(1)
    if lvl == 'LV2':
        os.chdir('../driver')
        print('starting LV2 hindcast with subprocess...')
        cmd_list = ['python','-u','-W','ignore','driver_functions.py','run_hind_LV2',t1str,pkl_fnm]
        ret1 = subprocess.run(cmd_list)   
        print('...finished LV2 hindcast.')
        print('return code: ' + str(ret1.returncode) + ' (0=good)')  
        if ret1.returncode != 0:
            print('need to abort! Aborting simulation!')
            sys.exit(1)
    if lvl == 'LV3':
        os.chdir('../driver')
        print('starting LV3 hindcast with subprocess...')
        cmd_list = ['python','-u','-W','ignore','driver_functions.py','run_hind_LV3',t1str,pkl_fnm]
        ret1 = subprocess.run(cmd_list)   
        print('...finished LV3 hindcast.')
        print('return code: ' + str(ret1.returncode) + ' (0=good)')  
        if ret1.returncode != 0:
            print('need to abort! Aborting simulation!')
            sys.exit(1)
    if lvl == 'LV4':
        os.chdir('../driver')
        print('starting LV4 hindcast with subprocess...')
        cmd_list = ['python','-u','-W','ignore','driver_functions.py','run_hind_LV4',t1str,pkl_fnm]
        ret1 = subprocess.run(cmd_list)   
        print('...finished LV4 hindcast.')
        print('return code: ' + str(ret1.returncode) + ' (0=good)')  
        if ret1.returncode != 0:
            print('need to abort! Aborting simulation!')
            sys.exit(1)

def run_fore_simulation(lvl,pkl_fnm):
    """Run one level as a subprocess and EXIT NON-ZERO if it failed.

    The exit is the point.  The dispatcher at the bottom of this file calls
    globals()[name](*args) and throws the return value away, so a function that
    merely returns a code leaves the process exiting 0.  That is what happened
    on 2026-11-22: hycom had published nothing since 2026-11-16T12, LV1 did
    sys.exit("there was not enough hycom data.") as designed, and this function
    printed "return code: 1" and exited 0 anyway.  driver_run_forecast_LV1234
    saw 0, reported "ran correctly? 0", and went on to run LV2 and LV3 through
    ROMS with no atmospheric forcing at all -- an hour of compute producing
    output that meant nothing, after the run had already correctly decided to
    stop.
    """
    if lvl not in ('LV1','LV2','LV3','LV4'):
        print('run_fore_simulation: unknown level ' + str(lvl))
        sys.exit(2)
    os.chdir('../driver')
    print('starting ' + lvl + ' forecast with subprocess...')
    cmd_list = ['python','-u','-W','ignore','driver_functions.py','run_fore_' + lvl,pkl_fnm]
    ret1 = subprocess.run(cmd_list)
    print('...finished ' + lvl + ' forecast.')
    print('return code: ' + str(ret1.returncode) + ' (0=good)')
    if ret1.returncode != 0:
        print(lvl + ' FAILED (exit ' + str(ret1.returncode) + ').  Not continuing.')
        sys.exit(ret1.returncode)

def run_fore_lv4_fillin(pkl_fnm):
    MI = initfuns.get_model_info(pkl_fnm)
    level = 4

    river_nc_file = MI['lv4_forc_dir'] + '/' + MI['lv4_river_file']
    if os.path.isfile(river_nc_file):  
        print('the river file file exists: '+ river_nc_file)
        print('using it')
    else:
        print('need to make the river.nc file...')
        cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_river_nc',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret3 = subprocess.run(cmd_list)   
        print('river return code: ' + str(ret3.returncode) + ' (0=good)')  

    # check for atm file:
    ATM_nc_fname = MI['lv4_forc_dir'] + '/' + MI['lv4_atm_file']
    if os.path.isfile(ATM_nc_fname):  
        print('going to use the existing atm forcing file:')  
        print(ATM_nc_fname)
    else:
        print('the atm forcing file is not in the working directory')
        print('is it stored in the Archive?')
        atm_nc = 'atm_ecmwf_LV4_' + MI['yyyymmdd'] + '00.nc'
        ATM_nc_arch_name = '/dataSIO/PFM_Simulations/Archive/Forcing/' + atm_nc
        if os.path.isfile(ATM_nc_arch_name):
            print('the archived atm.nc file exists, copying it to the working directory')
            cmd_list = ['cp',ATM_nc_arch_name,ATM_nc_fname]
        else:
            print('no working directory or archive atm file.')
            print('need to make the atm file...')
            print('\nwe are now putting the fore atm data on the roms LV4 grid...')
            cmd_list = ['python','-u','-W','ignore','atm_functions.py','get_atm_data_on_roms_grid',str(level),pkl_fnm]
            os.chdir('../sdpm_py_util')
            ret5 = run_cmd_maybe_srun(cmd_list, 'PFM_lv4_atm2grid')
            print('return code: ' + str(ret5.returncode) + ' (0=good)')  
            if ret5.returncode != 0:
                raise RuntimeError(
                    'LV4 get_atm_data_on_roms_grid FAILED (rc=' + str(ret5.returncode) +
                    '). rc=-9 means the OOM killer. atm_roms_dict_to_netcdf '
                    'deletes before it writes, so continuing would run ROMS '
                    'with a missing or stale LV4_ATM_FORCING.nc.')
            os.chdir('../sdpm_py_util')
            print('...done.')

            # fn_out is the name of the atm.nc file used by roms
            fn_atm_out = MI['lv4_forc_dir'] + '/' + MI['lv4_atm_file'] # LV1 atm forcing filename
            print('we are now saving ATM LV4 to ' + fn_atm_out + ' ...')
            cmd_list = ['python','-u','-W','ignore','atm_functions.py','atm_roms_dict_to_netcdf',str(level),pkl_fnm]
            os.chdir('../sdpm_py_util')
            ret5 = run_cmd_maybe_srun(cmd_list, 'PFM_lv4_atm2nc')
            print('return code: ' + str(ret5.returncode) + ' (0=good)')  
            if ret5.returncode != 0:
                raise RuntimeError(
                    'LV4 atm_roms_dict_to_netcdf FAILED (rc=' + str(ret5.returncode) +
                    '). rc=-9 means the OOM killer. atm_roms_dict_to_netcdf '
                    'deletes before it writes, so continuing would run ROMS '
                    'with a missing or stale LV4_ATM_FORCING.nc.')
            os.chdir('../sdpm_py_util')
            print('...done.') 

    # make the LV2_OCN_BC.pkl file
    # check to see if file exists in working directory
    BC_nc_fname = MI['lv4_forc_dir'] + '/' + MI['lv4_bc_file']
    if not os.path.isfile(BC_nc_fname):
        print('driver_run_forcast_LV4: saving LV4_OCN_BC pickle file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV2_BC_dict_edges',str(level),pkl_fnm]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV4:  done with writing LV4_OCN_BC.pkl file.') 
        print('\n')

        # convert LV4_BC.pkl to LV4_BC.nc
        lv4_ocnBC_pckl = MI['lv4_forc_dir'] + '/' + MI['lv4_ocnBC_tmp_pckl_file']
        lv4_bc_file_out = MI['lv4_forc_dir'] + '/' + MI['lv4_bc_file']
        print('driver_run_forcast_LV4: saving LV4_OCN_BC netcdf file')
        os.chdir('../sdpm_py_util')
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','ocn_roms_BC_dict_to_netcdf_pckl',lv4_ocnBC_pckl,lv4_bc_file_out]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV4:  done with writing LV4_OCN_BC.nc file.') 
    else:
        print('using existing BC.nc file: ' + BC_nc_fname)
 
    # make and save the LV3_IC.pkl file
    # ic_prebuilt: the initial condition is ALREADY in place (PFM_DA writes
    # one and apply_da_ics points lv{N}_ini_file at it).  use_restart == 0
    # does NOT mean "an IC was supplied" -- it means "build one from HYCOM
    # and write it to lv{N}_ini_file", which is the very path the DA IC
    # occupies.  Without this guard PFM silently overwrites the analysis
    # with a HYCOM cold start and runs from that, and the run still looks
    # like a complete success.
    if MI['lv4_use_restart']==0 and not MI.get('lv4_ic_prebuilt', False):
        print('driver_run_forcast_LV4: making and saving LV4_OCN_IC pickle file')
        os.chdir('../sdpm_py_util')
        lv4_ic_file_out = MI['lv4_forc_dir'] + '/' + MI['lv4_ini_file']
        cmd_list = ['python','-W','ignore','ocn_funs_forecast.py','mk_LV4_IC_nc_from_hisnc',pkl_fnm,lv4_ic_file_out]
        ret5 = subprocess.run(cmd_list)   
        print('return code: ' + str(ret5.returncode) + ' (0=good)')  
        os.chdir('../sdpm_py_util')
        print('driver_run_forecast_LV4:  done with writing LV4_OCN_IC.nc file.') 

    else:
        print('going to use a restart file for the LV4 IC. Setting this up...')
        cmd_list = ['python','-u','-W','ignore','init_funs_forecast.py','restart_setup','LV4',pkl_fnm]
        os.chdir('../sdpm_py_util')
        ret4 = subprocess.run(cmd_list)     
        os.chdir('../driver')
        print('...done setting up for restart.')
        print('this took:')
        MI = initfuns.get_model_info(pkl_fnm)
        print('\nGoing to use the file ' + MI['lv4_ini_file'] + ' to restart the simulation')
        # restart_setup leaves lv4_nrrec UNSET when it found no usable restart,
        # so an unguarded MI['lv4_nrrec'] turns "there is no restart to fall
        # back to" into a bare KeyError far from the cause.  That is what
        # 2026-10-18 hit: the DA handoff gave LV4 no IC, the fall-through
        # restart was a dangling symlink, and the run died on a print.
        if 'lv4_nrrec' not in MI:
            raise RuntimeError(
                'LV4 has no initial condition: the DA handoff provided none and '
                'restart_setup (rc=' + str(ret4.returncode) + ') found no usable '
                'restart in ' + str(MI.get('restart_ncfiles_dir_in')) + '.  Provide '
                'a LV4 restart covering this forecast start, or rerun the DA so '
                'LV4 gets a handoff IC.')
        print('with time index ' + str(MI['lv4_nrrec']))
        print('\n')
        if MI['lv4_nrrec'] < 0:
            print('WARNING RESTARTING LV4 WILL NOT WORK!!!')

    t1=datetime.now()
    print('driver_run_forcast_LV4: making clm.nc, nud.nc, and river.nc files...')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_clm_nc',pkl_fnm]
    ret1 = subprocess.run(cmd_list)   
    print('clm return code: ' + str(ret1.returncode) + ' (0=good)')  
    cmd_list = ['python','-u','-W','ignore','ocn_funs_forecast.py','mk_lv4_nud_nc',pkl_fnm]
    ret2 = subprocess.run(cmd_list)   
    print('nud return code: ' + str(ret2.returncode) + ' (0=good)')  
    if ret1.returncode != 0 or ret2.returncode != 0:
        print('one or both clm or nud nc files were made incorrectly, aborting simulation!')
        sys.exit(1)


    ##############
    # make swan files
    print('driver_run_forcast_LV4: making swan bnd and wnd files...')
    os.chdir('../sdpm_py_util')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','cdip_ncs_to_dict_fillin','no_refresh',pkl_fnm]
    ret1 = subprocess.run(cmd_list)   
    print('cdip to dictionary return code: ' + str(ret1.returncode) + ' (0=good)')  
    fout = MI['lv4_forc_dir'] + '/' + MI['lv4_swan_bnd_file']
    print('making swan .bnd file...')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','mk_swan_bnd_file',fout,pkl_fnm]
    ret2 = subprocess.run(cmd_list)   
    print('...done. swan bnd file return code: ' + str(ret2.returncode) + ' (0=good)')  
    fout = MI['lv4_forc_dir'] + '/' + MI['lv4_swan_wnd_file']
    print('making swan wnd file...')
    cmd_list = ['python','-u','-W','ignore','swan_functions.py','mk_swan_wnd_file',fout,pkl_fnm]
    ret3 = subprocess.run(cmd_list)   
    print('...done. swan wnd file return code: ' + str(ret3.returncode) + ' (0 or 1=good)')  

    if MI['swan_wind_wave_generation'] and ret3.returncode !=0:
        print('supposed to use winds in swan and')
        print('something bad happened making swan wind file, aborting simulation!')
        sys.exit(1)
       
    if ret1.returncode != 0 or ret2.returncode != 0: 
        print('something bad happened making swan files, aborting simulation!')
        sys.exit(1)

    print('...done. making swan .bnd and .wnd files took:')

    # make all of the dotins
    print('making LV4 ocean, swan, coupling .in and .sb...')
    os.chdir('../sdpm_py_util')
    runfuns.make_LV4_coawst_dotins_dotsb(pkl_fnm,'fore')
    print('...done')

    ################
    # run coawst LV4
    print('now running Coawst LV4 with slurm.')
    print('using ' + str(MI['gridinfo']['L4','nnodes']) + ' nodes (= ' + str(36 * MI['gridinfo']['L4','nnodes']) + ' CPUs.)')
    print('using ' + str( MI['gridinfo']['L4','ntilei']*MI['gridinfo']['L4','ntilej'] ) + ' CPUs for ROMS, with tiling:')
    print('Ni = ' + str(MI['gridinfo']['L4','ntilei']) + ', NJ = ' + str(MI['gridinfo']['L4','ntilej']))
    print('and using ' + str(MI['gridinfo']['L4','np_swan']) + ' CPUs for SWAN.')
    print('working...')

    runfuns.run_slurm_LV4(pkl_fnm, 'fore')

    os.chdir('../driver')
    print('...done.')


if __name__ == "__main__":
    args = sys.argv
    # args[0] = current file
    # args[1] = function name
    # args[2:] = function args : (*unpacked)
    globals()[args[1]](*args[2:])
