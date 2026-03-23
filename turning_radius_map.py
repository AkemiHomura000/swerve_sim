import math
import numpy as np
import matplotlib.pyplot as plt

from simulate import simulate


def chassis_command_factory(speed_mag: float, heading_rate: float, wz_value: float):
    def chassis_command(t: float):
        vx = speed_mag * math.sin(heading_rate * t)  # 前进速度
        vy = speed_mag * math.cos(heading_rate * t)  # 左移速度
        wz = wz_value                                # 角速度
        return vx, vy, wz

    return chassis_command


def angle_accel_deg_s2(angle_series: np.ndarray, ts: np.ndarray) -> np.ndarray:
    angle_unwrap = np.unwrap(angle_series)
    dt_series = np.diff(ts, prepend=ts[0])
    dt_series[0] = 1.0

    rate = np.degrees(np.diff(angle_unwrap, prepend=angle_unwrap[0])) / dt_series
    accel = np.diff(rate, prepend=rate[0]) / dt_series
    accel[0] = 0.0

    return np.abs(accel)


def main():
    speed_mag = 3.5
    wz_values = np.linspace(0.0, 10.0, 101)
    radius_values = np.linspace(0.5, 15.5, 90)

    heading_rate0 = speed_mag / radius_values[0]
    data0 = simulate(chassis_command_factory(speed_mag, heading_rate0, wz_values[0]))
    ts = data0["t"]
    accel_map = np.zeros((len(radius_values), len(wz_values)), dtype=float)

    total_jobs = len(radius_values) * len(wz_values)
    completed = 0

    for i, radius in enumerate(radius_values):
        heading_rate = speed_mag / radius
        for j, wz in enumerate(wz_values):
            data = simulate(chassis_command_factory(speed_mag, heading_rate, wz))

            accel_lf = angle_accel_deg_s2(data["angle_lf"], ts)
            accel_lr = angle_accel_deg_s2(data["angle_lr"], ts)
            accel_rf = angle_accel_deg_s2(data["angle_rf"], ts)
            accel_rr = angle_accel_deg_s2(data["angle_rr"], ts)

            peak_accel = np.max(
                np.vstack([accel_lf, accel_lr, accel_rf, accel_rr])
            )
            accel_map[i, j] = peak_accel

            completed += 1
            if completed % 50 == 0 or completed == total_jobs:
                percent = completed / total_jobs * 100.0
                print(f"Progress: {completed}/{total_jobs} ({percent:.1f}%)")

    fig, ax = plt.subplots(figsize=(10, 5))
    wz_grid, radius_grid = np.meshgrid(wz_values, radius_values)
    img = ax.pcolormesh(wz_grid, radius_grid, accel_map, shading="auto")

    ax.set_title("Peak Wheel Angle Accel vs wz and Radius")
    ax.set_xlabel("wz [rad/s]")
    ax.set_ylabel("Radius [m]")
    cbar = fig.colorbar(img, ax=ax)
    cbar.set_label("Accel [deg/s^2]")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
