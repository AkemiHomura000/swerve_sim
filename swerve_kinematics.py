import math
import numpy as np


def limit_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi)."""
    while angle >= math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class SwerveKinematics:
    """
    基于你提供的正解算程序改写的 Python 版本
    只做：底盘速度 -> 各轮转速、舵角
    """

    def __init__(self, wheel_radius: float, half_length: float, half_width: float, invert_pivot: bool = True):
        self.r = wheel_radius
        self.l = half_length
        self.w = half_width
        self.sign = -1.0 if invert_pivot else 1.0

        self.yaw_offset_lf = 0.0
        self.yaw_offset_lr = 0.0
        self.yaw_offset_rf = 0.0
        self.yaw_offset_rr = 0.0

        self.speed_lf = 0.0
        self.speed_lr = 0.0
        self.speed_rf = 0.0
        self.speed_rr = 0.0

        self.angle_lf = 0.0
        self.angle_lr = 0.0
        self.angle_rf = 0.0
        self.angle_rr = 0.0

        self.v_lf = np.zeros(2)
        self.v_lr = np.zeros(2)
        self.v_rf = np.zeros(2)
        self.v_rr = np.zeros(2)

    def init_yaw_offset(self, yaw_lf: float, yaw_lr: float, yaw_rf: float, yaw_rr: float):
        self.yaw_offset_lf = yaw_lf
        self.yaw_offset_lr = yaw_lr
        self.yaw_offset_rf = yaw_rf
        self.yaw_offset_rr = yaw_rr

    def _convert(self, v: np.ndarray, yaw: float, yaw_offset: float):
        """
        对应 C++ 里的 convert()
        输入：
            v: 轮子在车体坐标系下的目标线速度向量 [vx_i, vy_i]
            yaw: 当前舵角
            yaw_offset: 舵零偏
        输出：
            angle: 目标舵角
            speed: 目标轮速(rad/s)
        """
        if abs(v[0]) < 1e-9 and abs(v[1]) < 1e-9:
            return yaw, 0.0

        v_angle = math.atan2(v[1], v[0])
        v_angle_flipped = limit_angle(v_angle + math.pi)
        pivot_angle = self.sign * limit_angle(yaw - yaw_offset)

        a = limit_angle(v_angle - pivot_angle)
        b = limit_angle(v_angle_flipped - pivot_angle)
        pivot_angle_set = v_angle if abs(a) < abs(b) else v_angle_flipped

        angle = limit_angle(self.sign * pivot_angle_set + yaw_offset)
        speed = math.hypot(v[0], v[1]) / self.r * math.cos(a)

        return angle, speed

    def calc(self, vx: float, vy: float, wz: float, yaw_lf: float, yaw_lr: float, yaw_rf: float, yaw_rr: float):
        """
        底盘速度 -> 各轮转速和舵角
        """
        self.v_lf = np.array([vx - wz * self.w, vy + wz * self.l], dtype=float)
        self.v_lr = np.array([vx - wz * self.w, vy - wz * self.l], dtype=float)
        self.v_rf = np.array([vx + wz * self.w, vy + wz * self.l], dtype=float)
        self.v_rr = np.array([vx + wz * self.w, vy - wz * self.l], dtype=float)

        self.angle_lf, self.speed_lf = self._convert(self.v_lf, yaw_lf, self.yaw_offset_lf)
        self.angle_lr, self.speed_lr = self._convert(self.v_lr, yaw_lr, self.yaw_offset_lr)
        self.angle_rf, self.speed_rf = self._convert(self.v_rf, yaw_rf, self.yaw_offset_rf)
        self.angle_rr, self.speed_rr = self._convert(self.v_rr, yaw_rr, self.yaw_offset_rr)

        return {
            "speed_lf": self.speed_lf,
            "speed_lr": self.speed_lr,
            "speed_rf": self.speed_rf,
            "speed_rr": self.speed_rr,
            "angle_lf": self.angle_lf,
            "angle_lr": self.angle_lr,
            "angle_rf": self.angle_rf,
            "angle_rr": self.angle_rr,
            "v_lf": self.v_lf.copy(),
            "v_lr": self.v_lr.copy(),
            "v_rf": self.v_rf.copy(),
            "v_rr": self.v_rr.copy(),
        }
