import sys, json, glob, collections, numpy as np, mujoco as mj
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from backends import SimBackend
from sim_env import SimMatchConfig, arm_joint_ids
from config import q_home, REAL
KP, KD, LIM = np.array(REAL["kp"]), np.array(REAL["kd"]), np.array(REAL["torque_limit"])

class Model:
    """Torque-level model of the real joint controller at 1 kHz: PD on the 500 Hz ramp, then
    limitRate(rate, tau, tau_J_d reported `lag` cycles late), then the torque clamp."""
    def __init__(self, arm, cfg):
        self.b = SimBackend(arm, cfg); m = self.b.sim.model
        self.qadr, self.dadr, self.aids = arm_joint_ids(m, arm)
        for a in self.aids:
            m.actuator_gainprm[a, 0] = 1.0; m.actuator_biasprm[a, 1:3] = 0.0; m.actuator_ctrllimited[a] = 0
        self.n_sub = int(round(self.b.n_sub * m.opt.timestep / 0.001)); m.opt.timestep = 0.001
    def run(self, qt, q0, rate=1000.0, lag=0):
        b = self.b; m, d = b.sim.model, b.sim.data
        b.reset(q0); m.opt.timestep = 0.001
        hist = collections.deque([np.zeros(7)] * (lag + 1), maxlen=lag + 1)
        prev = np.asarray(q0, float); Q, DQ, TD = [], [], []
        for g in qt:
            g = np.asarray(g, float)
            for i in range(self.n_sub):
                qd = prev + (min(1.0, ((i // 2) * 2) / self.n_sub)) * (g - prev)  # 500 Hz stairs
                d.ctrl[b.aids_other] = q_home(b.other)
                tau = KP * (qd - d.qpos[self.qadr]) - KD * d.qvel[self.dadr]
                ref = hist[0]
                tau = ref + np.clip(tau - ref, -rate * 1e-3, rate * 1e-3)
                tau = np.clip(tau, -LIM, LIM); hist.append(tau)
                d.ctrl[self.aids] = tau
                b.sim.step(1)
            prev = g
            Q.append(d.qpos[self.qadr].copy()); DQ.append(d.qvel[self.dadr].copy()); TD.append(hist[-1].copy())
        return np.array(Q), np.array(DQ), np.array(TD)
