"""gl-gym 실행 공통: 환경 생성, 1스텝 기록(실측과 같은 9변수 + 제어 기준값)."""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import sys, os, numpy as np
from gl_gym.environments.greenlight_env import GreenLightEnv
from gl_gym.components.rule_based import RuleBasedController
from gl_gym.core.types import StepContext
from gl_gym.environments.utils import satVp
import yaml
from gl_gym.components.weather import WeatherRepository
from gl_gym.environments.utils import load_weather_data

# RL/utils.py 의 세 함수와 동일 (wandb·stable-baselines3 의존성 없이)
def load_env_params(env_id, path):
    with open(os.path.join(path, env_id + ".yml")) as f: return yaml.load(f, Loader=yaml.FullLoader)[env_id]

def build_env_kwargs(env_kwargs):
    env_kwargs = env_kwargs.copy(); w = env_kwargs.pop("weather_repository_kwargs")
    env_kwargs["weather_repository"] = WeatherRepository(weather_data_dir=w["weather_data_dir"], load_weather_data_fn=load_weather_data)
    return env_kwargs, env_kwargs.pop("eval_scenarios")

def load_model_hyperparams(algorithm, env_id):
    with open(os.path.join("configs/agents/", algorithm + ".yml")) as f: return yaml.load(f, Loader=yaml.FullLoader)[env_id]

CFG = str(code_path('simulation/configs', 'envs/'))

def make(start_day=226, year=2010, season=115):
    os.chdir(str(code_path('third_party/GreenLight-Gym', '')))  # 기상 자료 경로가 상대 경로라 이 디렉터리에서 실행
    kw = load_env_params("GreenLightEnv", CFG); kw, sc = build_env_kwargs(kw)
    kw["normalize_actions"] = False; kw["season_length"] = season
    rb = load_model_hyperparams("rule_based", "GreenLightEnv")
    env = GreenLightEnv(**kw)
    scen = {"location": "Amsterdam", "growth_year": year, "start_day": start_day}
    return env, rb, scen

def ctx_of(env):
    return StepContext(t=env.timestep, dt=env.dt, Np=env.Np, x_prev=env.x_prev, x=env.x, u=env.u, p=env.p,
                       d=env.weather_data, hour_of_day=env.hour_of_day, day_of_year=env.day_of_year)

def record(env, ctl):
    """현재 상태를 실측 9변수 형식으로. 기준값: 온도 환기 시작점(heatMax), 습도 환기 시작점(rh_max)."""
    x, d = env.x, env.weather_data[env.timestep]
    t_in = float(x[2]); rh_in = float(100 * x[15] / satVp(x[2]))
    t_out = float(d[1]); rh_out = float(100 * d[2] / satVp(d[1]))
    h = env.hour_of_day % 24
    # 규칙 제어기와 같은 방식으로 낮/밤 판정 → heatMax
    lamp = (ctl.lamps_on < h < ctl.lamps_off) if ctl.lamps_on <= ctl.lamps_off else (h > ctl.lamps_on or h < ctl.lamps_off)
    is_day = max(float(lamp and d[7] < ctl.lamp_rad_sum_limit), float(d[8]))
    heat_sp = is_day * ctl.temp_setpoint_day + (1 - is_day) * ctl.temp_setpoint_night
    return {"T_in": t_in, "RH_in": rh_in, "T_out": t_out, "RH_out": rh_out, "WS_out": float(d[4]),
            "Light_out": float(d[0]), "Vent": float(env.u[3]) * 100,
            "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
            "T_vent_sp": heat_sp + ctl.heat_deadzone, "RH_vent_sp": ctl.rh_max}
