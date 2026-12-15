import sys
import os
import subprocess
from datetime import datetime

sys.path.append('../sdpm_py_util')
import init_funs_forecast as initfuns
import util_functions as utilfuns
sys.path.append('../driver')

def driver_run_forecast_LV1234( pkl_fnm ):
    t00 = datetime.now()
    print('code version: ' + utilfuns.code_version())
    # upon initialization, make the model_info.pkl file
    #initfuns.initialize_model( input_py_full, pkl_fnm )
    
    # print info from pickle file
    #initfuns.print_initial_model_info( pkl_fnm )
    
    # get model information
    MI = initfuns.get_model_info( pkl_fnm )

    # pre-flight: snap any ocean_time drift in the restart files so ROMS's
    # bc-time vs dstart check (compared at sub-ms precision) doesn't reject
    # a restart that's only drifted by 1 dt or float32 accumulation.
    # Runs before any level's restart_setup so nothing has file locks yet.
    initfuns.sanitize_all_restart_files( pkl_fnm )

    initfuns.remove_zero_size_files( pkl_fnm )

    # this is the loop over the levels to run
    print('Starting the loop over levels to run!')
    for lvl in MI['levels_to_run']:
        t1 = datetime.now()
        print('\n--------------------------')
        print('starting ' + lvl)
        os.chdir('../driver')
        cmd_list = ['python','-u','-W','ignore','driver_functions.py','run_fore_simulation',lvl,pkl_fnm]
        ret1 = subprocess.run(cmd_list)     
        print('done with ' + lvl)
        print(lvl, ' forecast ran correctly? ' + str(ret1.returncode) + ' (0=yes)')
        # Stop the whole forecast when a level fails.  Levels are nested --
        # LV2 takes its boundary conditions from LV1 and so on down -- so once
        # one level has failed, every level after it is running on missing or
        # stale input and whatever it writes is worthless.  Continuing also
        # costs the cluster an hour and leaves a history file that looks
        # ordinary in the archive.  See run_fore_simulation for 2026-11-22.
        if ret1.returncode != 0:
            print('\n*** ' + lvl + ' failed (exit ' + str(ret1.returncode) +
                  ').  Abandoning the forecast; later levels would run on'
                  ' missing input. ***')
            sys.exit(ret1.returncode)
        t2 = datetime.now()
        print('this took:')
        print(t2-t1)
        print('\n')
        
        print('done with level:')
        print(lvl)

        if lvl == 'LV4':
            print('making web.nc file...')
            t01 = datetime.now()
            print('current time is:')
            print(t01)
            ret = utilfuns.make_web_nc_file(pkl_fnm)
            t02 = datetime.now()
            print('...done making web nc file: ' + str(ret.returncode) + ' (0=good)')  
            print('this took:')
            print(t02-t01)
            print('current time is:')
            print(t02)

            print('copying and moving LV4 atm to Archive with Popen...')
            utilfuns.copy_mv_nc_file_v2('atm','lv4',pkl_fnm)
            print('copying and moving LV4 river to Archive with Popen...')
            utilfuns.copy_mv_nc_file_v2('river','lv4',pkl_fnm)
            print('moving on...')

    # 'LV4' made the per-frame snapshots (his_tempuv/dye_01/dye_02/Hwave_LV4_*.png)
    # that feed the LV4 movies.  Dropped 2026-12-07: in the operational those images
    # are now made by ModelQC/ForecastMovies/generate_PFM_images_LV4.py, which
    # run_postprocessing.sh runs before copy_forecast_to_dataSIO.sh.  Two generators
    # writing at once would put two sets of images in the make_movies.sh glob (the
    # run stamp differs, 12 digits here and 10 there), so only one may be enabled.
    # The DA test cycle runs no postprocessing and makes no movies, so there this
    # only stops writing images that nothing read.
    # 'LV4dye' stays: it is make_dye_plots (the hovmollers and alongshore plots).
    #lvs_to_plt = ['LV1','LV2','LV3','LV4','LV4dye']
    lvs_to_plt = ['LV4dye']
    print('making history and dye plots for levels...')
    print(lvs_to_plt)
    t01 = datetime.now()
    print('current time is:')
    print(t01)

    utilfuns.make_simulation_plots(lvs_to_plt,pkl_fnm)
    t02 = datetime.now()
    print('...done. plotting took:')
    print(t02-t01)
    print('current time is:')
    print(t02)


    print('moving files around (FFs .sh file stuff)...')
    use_FF = 1
    if use_FF == 1:
        print('going to use FFs shell script after python finishes!!! ')
        print('current time is:')
        print(datetime.now())
    else:
        print('using python the function utilfuns.end_of_sim_housekeeping...')
        utilfuns.end_of_sim_housekeeping(pkl_fnm)
        print('...done')

if __name__ == "__main__":
    args = sys.argv
    # args[0] = current file
    # args[1] = function name
    # args[2:] = function args : (*unpacked)
    globals()[args[1]](*args[2:])
#    if len(sys.argv) == 3:
#        arg1 = sys.argv[1]
#        arg2 = sys.argv[2]
#    else:
#        print("something went wrong!")
