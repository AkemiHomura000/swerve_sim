import math
import numpy as np

from swerve_kinematics import SwerveKinematics


def simulate(chassis_command):
    # 参数
    wheel_radius = 0.15   # 5 cm
    half_length = 0.25    # 前后半轴距
    half_width = 0.25     # 左右半轮距
    dt = 0.05
    total_time = 30.0

    # 初始化运动学
    swerve = SwerveKinematics(
        wheel_radius=wheel_radius,
        half_length=half_length,
        half_width=half_width,
        invert_pivot=False
    )

    # 舵零偏
    swerve.init_yaw_offset(0.0, 0.0, 0.0, 0.0)

    # 假设当前舵角能够瞬时跟踪目标舵角（仿真里简化处理）
    yaw_lf = 0.0
    yaw_lr = 0.0
    yaw_rf = 0.0
    yaw_rr = 0.0

    ts = np.arange(0.0, total_time, dt)

    vx_list, vy_list, wz_list = [], [], []
    x_list, y_list, theta_list = [], [], []
    speed_lf_list, speed_lr_list, speed_rf_list, speed_rr_list = [], [], [], []
    angle_lf_list, angle_lr_list, angle_rf_list, angle_rr_list = [], [], [], []
    icr_x_list, icr_y_list = [], []
    states = []

    x = 0.0
    y = 0.0
    theta = 0.0

    eps = 1e-9  # 防止除零

    for t in ts:
        vx_world, vy_world, wz = chassis_command(t)

        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        vx_body = cos_t * vx_world + sin_t * vy_world
        vy_body = -sin_t * vx_world + cos_t * vy_world

        # 计算车体坐标系下的瞬心 ICR
        if abs(wz) < eps:
            icr_x = np.inf
            icr_y = np.inf
        else:
            icr_x = -vy_body / wz
            icr_y = vx_body / wz

        result = swerve.calc(vx_body, vy_body, wz, yaw_lf, yaw_lr, yaw_rf, yaw_rr)

        # 将瞬心添加到单步结果中
        result["icr_x"] = icr_x
        result["icr_y"] = icr_y

        # 简化：当前舵角直接更新为目标舵角
        yaw_lf = result["angle_lf"]
        yaw_lr = result["angle_lr"]
        yaw_rf = result["angle_rf"]
        yaw_rr = result["angle_rr"]

        vx_list.append(vx_world)
        vy_list.append(vy_world)
        wz_list.append(wz)

        x_list.append(x)
        y_list.append(y)
        theta_list.append(theta)

        speed_lf_list.append(result["speed_lf"])
        speed_lr_list.append(result["speed_lr"])
        speed_rf_list.append(result["speed_rf"])
        speed_rr_list.append(result["speed_rr"])

        angle_lf_list.append(result["angle_lf"])
        angle_lr_list.append(result["angle_lr"])
        angle_rf_list.append(result["angle_rf"])
        angle_rr_list.append(result["angle_rr"])

        icr_x_list.append(icr_x)
        icr_y_list.append(icr_y)

        states.append(result)

        x += vx_world * dt
        y += vy_world * dt
        theta += wz * dt

    return {
        "t": ts,
        "vx": np.array(vx_list),
        "vy": np.array(vy_list),
        "wz": np.array(wz_list),
        "x": np.array(x_list),
        "y": np.array(y_list),
        "theta": np.array(theta_list),
        "speed_lf": np.array(speed_lf_list),
        "speed_lr": np.array(speed_lr_list),
        "speed_rf": np.array(speed_rf_list),
        "speed_rr": np.array(speed_rr_list),
        "angle_lf": np.array(angle_lf_list),
        "angle_lr": np.array(angle_lr_list),
        "angle_rf": np.array(angle_rf_list),
        "angle_rr": np.array(angle_rr_list),
        "icr_x": np.array(icr_x_list),
        "icr_y": np.array(icr_y_list),
        "states": states,
    }
