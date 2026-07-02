import numpy as np
from macs_thermo_functions import *

def get_max_layer_dthdz(top, bottom, datavar, hght):
    max_dthdz_list = []
    for snd in datavar:
        max_dthdz = np.nanmax(snd[np.where((hght >= bottom) & (hght <= top))])
        max_dthdz_list.append(max_dthdz)
    return np.array(max_dthdz_list)

def get_mean_layer_dthdz(top, bottom, datavar, hght):
    mean_dthdz_list = []
    for snd in datavar:
        mean_dthdz = np.nanmean(snd[np.where((hght >= bottom) & (hght <= top))], axis=0)
        mean_dthdz = np.nanmean(mean_dthdz)
        mean_dthdz_list.append(mean_dthdz)
    return np.array(mean_dthdz_list)

def get_max_layer_drhdz_alt(top, bottom, datavar, hght):
    max_hght_list = []
    for snd in datavar:
        max_dthdz = np.nanmax(snd[np.where((hght >= bottom) & (hght <= top))])
        if np.isnan(max_dthdz):
            max_hght = np.nan
        else:
            max_hght = hght[np.where(snd == max_dthdz)[0][0]]
        max_hght_list.append(max_hght / 1000)
    for i in range(len(max_hght_list)):
        if np.isnan(max_hght_list[i]):
            max_hght_list[i] = np.nanmean(max_hght_list)
    return np.array(max_hght_list)

def get_max_layer_dthdz_alt(top, bottom, datavar, hght):
    max_hght_list = []
    for snd in datavar:
        max_dthdz = np.nanmax(snd[np.where((hght >= bottom) & (hght <= top))])
        if np.isnan(max_dthdz):
            max_hght = np.nan
        else:
            max_hght = hght[np.where(snd == max_dthdz)[0][0]]
        max_hght_list.append(max_hght / 1000)
    for i in range(len(max_hght_list)):
        if np.isnan(max_hght_list[i]):
            max_hght_list[i] = np.nanmean(max_hght_list)
    return np.array(max_hght_list)

def get_max_layer_dthdz_alt_meter(top, bottom, datavar, hght):
    max_hght_list = []
    for snd in datavar:
        max_dthdz = np.nanmax(snd[np.where((hght >= bottom) & (hght <= top))])
        if np.isnan(max_dthdz):
            max_hght = np.nan
        else:
            max_hght = hght[np.where(snd == max_dthdz)[0][0]]
        max_hght_list.append(max_hght)
    for i in range(len(max_hght_list)):
        if np.isnan(max_hght_list[i]):
            max_hght_list[i] = np.nanmean(max_hght_list)
    return np.array(max_hght_list)

def get_max_layer_rh(snd, halfwidth, dthdz, hght):
    list = []
    for i in range(len(snd['rh'])):
        alt = int(get_max_layer_dthdz_alt_meter(7000, 5000, dthdz, hght)[i])
        lower = int((alt-halfwidth)/10)
        upper = int((alt+halfwidth)/10)
        list.append(np.nanmax(snd['rh'][i][lower:upper]))
    return np.array(list)

def get_max_layer_drhdz(top, bottom, datavar, hght):
    max_drhdz_list = []
    for snd in datavar:
        max_drhdz = np.nanmax(snd[np.where((hght >= bottom) & (hght <= top))])
        if np.isnan(max_drhdz):
            max_drhdz = np.nanmean(max_drhdz_list)
        max_drhdz_list.append(max_drhdz)
    return np.array(max_drhdz_list)

def get_stab_index(upper, lower, datavar, hght):
    return get_max_layer_dthdz(upper, lower, datavar, hght) - get_mean_layer_dthdz(upper, lower, datavar, hght)

def get_stab_index_auto(upper, lower, width, datavar, hght):
    alt = int(get_max_layer_dthdz_alt_meter(upper, lower, datavar, hght)[0])
    return get_max_layer_dthdz(upper, lower, datavar, hght) - get_mean_layer_dthdz(alt + width, alt - width, datavar, hght)

def get_stab_binary(index, threshold):
    """
    Returns a binary array indicating whether the stability index exceeds the threshold.
    """
    return np.where(index > threshold, 1, 0)

def fill_mask(snd):
    for key in snd.keys():
        snd[key] = np.ma.filled(snd[key], np.nan)

def read_halo_soundings_lev3(ds):
    time = ds["sonde_time"].data # m
    qual_flag = ds["sonde_qc"].data # 0, 1, 2 --> good, bad, ugly
    # snd_halo["qual_flag"] = qual_flag
    # Put variables into dictionary
    snd_halo = {}
    snd_halo["times"] = time
    snd_halo["hght"] = np.ma.masked_invalid(ds["altitude"].data) # m
    # snd_halo["iwv"]  = np.ma.masked_invalid(ds["iwv"].data) # kg/m^2
    # snd_halo["lat"]  = np.ma.masked_invalid(ds["aircraft_latitude"].data) # deg
    # snd_halo["lon"]  = np.ma.masked_invalid(ds["aircraft_longitude"].data) # deg
    snd_halo["lat"]  = np.ma.masked_invalid(ds["aircraft_latitude"].data) # deg
    snd_halo["lon"]  = np.ma.masked_invalid(ds["aircraft_longitude"].data) # deg
    snd_halo["p"]    = np.ma.masked_invalid(ds["p"].data) # Pa
    sh               = np.ma.masked_invalid(ds["q"].data) # specific humidity, kg/kg
    # Convert SH to MR for consistency with METEOR soundings
    # mr = sh / (1 - sh)
    snd_halo["mr"] = sh / (1 - sh) # mixing ratio, kg/kg
    snd_halo["rh"]   = np.ma.masked_invalid(ds["rh"].data * 100) # relative humidity, 0-1
    snd_halo["tmpk"] = np.ma.masked_invalid(ds["ta"].data) # K
    snd_halo["u"]    = np.ma.masked_invalid(ds["u"].data) # m/s
    snd_halo["v"]    = np.ma.masked_invalid(ds["v"].data) # m/s
    ds.close()
    # Drop values depending on quality flag
    flag_value = 0
    indices1d = (qual_flag == flag_value).nonzero()
    indices1d_not = (qual_flag != flag_value).nonzero()
    time = np.array(time)[indices1d]
    for key in snd_halo.keys():
        if key == "hght":
            continue
        if snd_halo[key].ndim == 2:
            snd_halo[key] = np.delete(snd_halo[key], indices1d_not, axis=0)
        elif (snd_halo[key].ndim == 1) and (snd_halo[key].shape[0] == qual_flag.shape[0]):
            snd_halo[key] = snd_halo[key][indices1d]
        else:
            raise ValueError(f"Unexpected number of dimensions for {key}: shape is {snd_halo[key].shape}")
    return snd_halo

def read_soundings(sndfile, platform_str, ascent=0):

    # Print unique platforms
    # print(np.unique(platform))
    hght = np.squeeze(sndfile['alt'].data) # m
    platform = sndfile.variables['platform'].data
    ascent_flag = sndfile.variables['ascent_flag'].data # 0, 1 --> ascent, descent
    isondes = (platform == platform_str) & (ascent_flag == ascent)
    times = sndfile['launch_time'][isondes].data
    nt = len(times)

    p    = np.ma.masked_invalid(np.squeeze(sndfile['p'][isondes].data))    # Pa
    tmpk = np.ma.masked_invalid(np.squeeze(sndfile['ta'][isondes].data))   # K
    rh   = np.ma.masked_invalid(np.squeeze(sndfile['rh'][isondes].data))*1e2 # 0-1 --> %
    mr   = np.ma.masked_invalid(np.squeeze(sndfile['mr'][isondes].data))   # kg/kg
    # q[ifile,:]    = np.ma.masked_invalid(np.squeeze(sndfile['q'].data))   # kg/kg
    wdir = np.ma.masked_invalid(np.squeeze(sndfile['wdir'][isondes].data)) # deg
    u    = np.ma.masked_invalid(np.squeeze(sndfile['u'][isondes].data))    # m/s
    v    = np.ma.masked_invalid(np.squeeze(sndfile['v'][isondes].data))    # m/s
    sndfile.close()
    hght_0c= np.full(nt, np.nan)
    for isnd in range(nt):
        try:
            hght_0c[isnd]= hght[ np.where(tmpk[isnd,:] <= 273.15)[0][0] ]
        except:
            continue
        hght_0c[isnd]= hght[ np.where(tmpk[isnd,:] <= 273.15)[0][0] ]
    inan = np.where(hght_0c > 8000)[0]
    hght_0c[inan] = np.nan
    lat= np.ma.masked_invalid(np.squeeze(sndfile['launch_lat'][isondes].data))   # deg N
    lon= np.ma.masked_invalid(np.squeeze(sndfile['launch_lon'][isondes].data))   # deg

    soundings = {
        'times': times,
        'lon':lon,
        'lat':lat,
        'hght':hght,
        'hght_0c':np.ma.masked_invalid(hght_0c),
        'p': p,
        'tmpk': tmpk,
        'rh': rh,
        'mr': mr,
        # 'q': q,
        'u': u,
        'v': v,
        'wdir': wdir,
    }

    return soundings

def calc_drhdz_better(center, delta, offset, snd_asc, dthdz, hght, stable_upper, stable_lower):
    center = int(center / 10)
    delta = int(delta / 10)
    offset = int(offset / 10)
    drhdz_manual = []
    drhdz_auto = []
    snd_rh = calc_relh_K(snd_asc['mr'], snd_asc['p'], snd_asc['tmpk'], True)
    for i in range(len(snd_asc['rh'])):
        drhdz_manual.append(np.nanmean(snd_rh[i][center+offset:center+delta]) - np.nanmean(snd_rh[i][center-delta:center-offset]))
        max_dthdz = int(get_max_layer_dthdz_alt(stable_upper, stable_lower, dthdz, hght)[i]*100)
        drhdz_auto.append(np.nanmean(snd_rh[i][max_dthdz+offset:max_dthdz+delta]) - np.nanmean(snd_rh[i][max_dthdz-delta:max_dthdz-offset]))
        if np.isnan(drhdz_auto[i]):
            drhdz_auto[i] = np.nanmean(drhdz_auto)
        if np.isnan(drhdz_manual[i]):
            drhdz_manual[i] = np.nanmean(drhdz_manual)
    return np.array(drhdz_manual), np.array(drhdz_auto)