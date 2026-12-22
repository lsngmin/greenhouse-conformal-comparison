"""Corrected calendar/weather adapter for the existing GreenLight simulator.

Same weather transforms, controller, ODE and action cadence; changed input date
indexing and exact 600-second resampling grid. Project source remains untouched.
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

class CalendarWeatherRepository:
    def __init__(self, root):
        self.root=Path(root);self.cache={};self.time_grids={}

    def load(self, *, location, growth_year, start_day, season_length, pred_horizon, dt, nd):
        from gl_gym.environments.utils import rh2vaporDens,vaporDens2pres,co2ppm2dens,soilTempNl,dailLightSum,computeisDay
        key=(location,growth_year,start_day,season_length,pred_horizon,dt,nd)
        if key in self.cache:return self.cache[key]
        d=pd.read_csv(self.root/location/f'{growth_year}.csv')
        raw_t=d.time.to_numpy();raw_dt=float(np.median(np.diff(raw_t)))
        if not np.all(np.diff(raw_t)==raw_dt):raise ValueError('Irregular source weather grid')
        if start_day<1:raise ValueError('start_day is 1-based day of year')
        t0=(start_day-1)*86400
        stop=t0+(season_length+pred_horizon)*86400
        if stop>raw_t[-1]:raise ValueError('Requested weather extends beyond source; no silent wrapping')
        mask=(raw_t>=t0)&(raw_t<=stop)
        r=d.loc[mask];t=r.time.to_numpy();w=np.zeros((len(r),nd))
        if len(t)<2 or t[0]!=t0 or t[-1]!=stop:raise ValueError('Source does not cover requested boundaries exactly')
        w[:,0]=r['global radiation'];w[:,1]=r['air temperature']
        w[:,2]=vaporDens2pres(w[:,1],rh2vaporDens(w[:,1],r['RH']))
        w[:,3]=co2ppm2dens(w[:,1],400)*1e6;w[:,4]=r['wind speed'];w[:,5]=r['sky temperature']
        w[:,6]=soilTempNl(t);w[:,7]=dailLightSum(t,w[:,0],86400)
        w[:,8],w[:,9]=computeisDay(w[:,0],raw_dt)
        grid=np.arange(t0,stop+dt*.5,dt,dtype=float)
        if grid[-1]>stop:raise ValueError('End time must align with simulator step')
        result=PchipInterpolator(t,w,extrapolate=False)(grid)
        result[result[:,0]<1e-10,0]=0
        if not np.isfinite(result).all():raise ValueError('Nonfinite transformed weather')
        self.time_grids[key]=grid;self.cache[key]=result
        return result

def synchronize_clock(env,start):
    """Set calendar fields consumed by controller to exact current action time."""
    now=pd.Timestamp(start)+pd.Timedelta(seconds=env.timestep*env.dt)
    fraction=(now-now.normalize()).total_seconds()/86400
    env.day_of_year=now.dayofyear+fraction
    env.hour_of_day=fraction*24
    return now
