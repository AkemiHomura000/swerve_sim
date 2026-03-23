import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from simulate import simulate


def chassis_command(t: float):
    """
    定义一段随时间变化的底盘速度指令
    你可以按需要修改
    """
    vx = 1.0* math.sin(0.1*t)     # 前进速度
    vy = 1.0 * math.cos(0.1*t)         # 左移速度
    wz = 3.0           # 角速度
    return vx, vy, wz

def plot_icr_world_from_body(result):
    x = result["x"]
    y = result["y"]
    theta = result["theta"]

    icr_x_body = result["icr_x"]
    icr_y_body = result["icr_y"]

    icr_x_world = []
    icr_y_world = []

    for i in range(len(x)):
        if not np.isfinite(icr_x_body[i]) or not np.isfinite(icr_y_body[i]):
            icr_x_world.append(np.inf)
            icr_y_world.append(np.inf)
            continue

        cos_t = np.cos(theta[i])
        sin_t = np.sin(theta[i])

        ix = x[i] + cos_t * icr_x_body[i] - sin_t * icr_y_body[i]
        iy = y[i] + sin_t * icr_x_body[i] + cos_t * icr_y_body[i]

        icr_x_world.append(ix)
        icr_y_world.append(iy)

    icr_x_world = np.array(icr_x_world)
    icr_y_world = np.array(icr_y_world)

    # 过滤无穷
    mask = np.isfinite(icr_x_world) & np.isfinite(icr_y_world)

    return icr_x_world, icr_y_world, mask
    
def main():
    data = simulate(chassis_command)
    ts = data["t"]
    icr_x_world, icr_y_world, icr_mask = plot_icr_world_from_body(data)

    save_animation = False
    output_path = "/home/rm/Desktop/swerve_sim/output/swerve.mp4"
    output_fps = 30

    # 车体四个轮子位置
    l = 0.25
    w = 0.25
    wheel_pos = {
        "LF": np.array([+l, +w]),
        "LR": np.array([-l, +w]),
        "RF": np.array([+l, -w]),
        "RR": np.array([-l, -w]),
    }

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2)

    ax_robot = fig.add_subplot(gs[:, 0])
    ax_speed = fig.add_subplot(gs[0, 1])
    ax_angle = fig.add_subplot(gs[1, 1])
    ax_delta = fig.add_subplot(gs[2, 1])

    # 左图：底盘与轮速方向
    ax_robot.set_title("Swerve Chassis Velocity Visualization")
    ax_robot.set_aspect("equal")
    margin = 0.8
    ax_robot.set_xlim(data["x"].min() - margin, data["x"].max() + margin)
    ax_robot.set_ylim(data["y"].min() - margin, data["y"].max() + margin)
    ax_robot.grid(True)

    # 车体轮廓（占位，后续在世界系更新）
    body_line, = ax_robot.plot([], [], linewidth=1.5)
    front_line, = ax_robot.plot([], [], linewidth=2, color="red")

    traj_line, = ax_robot.plot([], [], linestyle="--", linewidth=1)
    icr_traj_line, = ax_robot.plot([], [], linestyle=":", linewidth=1, label="ICR Trajectory")
    icr_scatter = ax_robot.scatter([], [], s=10, label="ICR (world)")

    body_text = ax_robot.text(0.0, 0.0, "Body", ha="center", va="center")

    wheel_markers = {}
    wheel_lines = {}
    marker_size = 8
    wheel_vec_scale = 0.25
    chassis_vec_scale = 0.3
    for name, pos in wheel_pos.items():
        wheel_markers[name], = ax_robot.plot(0.0, 0.0, "o", markersize=marker_size)
        line, = ax_robot.plot([], [], linewidth=2)
        wheel_lines[name] = line
        ax_robot.text(0.0, 0.0, name, ha="center")

    chassis_line, = ax_robot.plot([], [], linewidth=2)

    # 右上：轮速
    ax_speed.set_title("Wheel Speed")
    ax_speed.set_xlabel("Time [s]")
    ax_speed.set_ylabel("Speed [rad/s]")
    ax_speed.grid(True)

    line_speed_lf, = ax_speed.plot(ts, data["speed_lf"], label="LF")
    line_speed_lr, = ax_speed.plot(ts, data["speed_lr"], label="LR")
    line_speed_rf, = ax_speed.plot(ts, data["speed_rf"], label="RF")
    line_speed_rr, = ax_speed.plot(ts, data["speed_rr"], label="RR")
    speed_cursor = ax_speed.axvline(ts[0], linestyle="--")
    ax_speed.legend()

    wheel_colors = {
        "LF": line_speed_lf.get_color(),
        "LR": line_speed_lr.get_color(),
        "RF": line_speed_rf.get_color(),
        "RR": line_speed_rr.get_color(),
    }
    for name in ["LF", "LR", "RF", "RR"]:
        wheel_lines[name].set_color(wheel_colors[name])
        wheel_markers[name].set_color(wheel_colors[name])

    # 中右：舵角
    ax_angle.set_title("Wheel Angle")
    ax_angle.set_xlabel("Time [s]")
    ax_angle.set_ylabel("Angle [deg]")
    ax_angle.grid(True)

    angle_lf_deg = np.degrees(data["angle_lf"])
    angle_lr_deg = np.degrees(data["angle_lr"])
    angle_rf_deg = np.degrees(data["angle_rf"])
    angle_rr_deg = np.degrees(data["angle_rr"])
    line_angle_lf, = ax_angle.plot(ts, angle_lf_deg, label="LF")
    line_angle_lr, = ax_angle.plot(ts, angle_lr_deg, label="LR")
    line_angle_rf, = ax_angle.plot(ts, angle_rf_deg, label="RF")
    line_angle_rr, = ax_angle.plot(ts, angle_rr_deg, label="RR")
    line_vx, = ax_angle.plot(ts, data["vx"], linestyle=":", label="vx")
    line_vy, = ax_angle.plot(ts, data["vy"], linestyle=":", label="vy")
    line_wz, = ax_angle.plot(ts, data["wz"], linestyle=":", label="wz")
    angle_cursor = ax_angle.axvline(ts[0], linestyle="--")
    ax_angle.legend(ncol=2)

    # 右下：舵角角加速度峰值
    ax_delta.set_title("Wheel Angle Accel (Peak)")
    ax_delta.set_xlabel("Time [s]")
    ax_delta.set_ylabel("Accel [deg/s^2]")
    ax_delta.grid(True)

    angle_lf_unwrap = np.unwrap(data["angle_lf"])
    angle_lr_unwrap = np.unwrap(data["angle_lr"])
    angle_rf_unwrap = np.unwrap(data["angle_rf"])
    angle_rr_unwrap = np.unwrap(data["angle_rr"])

    dt_series = np.diff(ts, prepend=ts[0])
    dt_series[0] = 1.0

    rate_lf = np.degrees(np.diff(angle_lf_unwrap, prepend=angle_lf_unwrap[0])) / dt_series
    rate_lr = np.degrees(np.diff(angle_lr_unwrap, prepend=angle_lr_unwrap[0])) / dt_series
    rate_rf = np.degrees(np.diff(angle_rf_unwrap, prepend=angle_rf_unwrap[0])) / dt_series
    rate_rr = np.degrees(np.diff(angle_rr_unwrap, prepend=angle_rr_unwrap[0])) / dt_series

    accel_lf = np.diff(rate_lf, prepend=rate_lf[0]) / dt_series
    accel_lr = np.diff(rate_lr, prepend=rate_lr[0]) / dt_series
    accel_rf = np.diff(rate_rf, prepend=rate_rf[0]) / dt_series
    accel_rr = np.diff(rate_rr, prepend=rate_rr[0]) / dt_series

    accel_lf[0] = 0.0
    accel_lr[0] = 0.0
    accel_rf[0] = 0.0
    accel_rr[0] = 0.0

    ax_delta.plot(ts, np.abs(accel_lf), label="LF")
    ax_delta.plot(ts, np.abs(accel_lr), label="LR")
    ax_delta.plot(ts, np.abs(accel_rf), label="RF")
    ax_delta.plot(ts, np.abs(accel_rr), label="RR")
    delta_cursor = ax_delta.axvline(ts[0], linestyle="--")
    ax_delta.legend(ncol=2)

    def update(frame):
        nonlocal chassis_line
        state = data["states"][frame]
        x = data["x"][frame]
        y = data["y"][frame]
        theta = data["theta"][frame]
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # 更新底盘速度线段
        chassis_dx = data["vx"][frame] * chassis_vec_scale
        chassis_dy = data["vy"][frame] * chassis_vec_scale
        chassis_line.set_data([x, x + chassis_dx], [y, y + chassis_dy])

        body_local = np.array([
            [-l, -w],
            [l, -w],
            [l, w],
            [-l, w],
            [-l, -w],
        ])
        rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        body_world = body_local @ rot.T + np.array([x, y])
        body_line.set_data(body_world[:, 0], body_world[:, 1])

        front_local = np.array([
            [l, -w],
            [l, w],
        ])
        front_world = front_local @ rot.T + np.array([x, y])
        front_line.set_data(front_world[:, 0], front_world[:, 1])
        body_text.set_position((x, y))

        traj_line.set_data(data["x"][:frame + 1], data["y"][:frame + 1])

        icr_mask_frame = icr_mask[:frame + 1]
        icr_x_frame = icr_x_world[:frame + 1][icr_mask_frame]
        icr_y_frame = icr_y_world[:frame + 1][icr_mask_frame]
        icr_traj_line.set_data(icr_x_frame, icr_y_frame)

        if icr_mask[frame]:
            icr_scatter.set_offsets(np.array([[icr_x_world[frame], icr_y_world[frame]]]))
        else:
            icr_scatter.set_offsets(np.empty((0, 2)))

        # 更新四个轮子速度线段
        for name, vec in zip(
            ["LF", "LR", "RF", "RR"],
            [state["v_lf"], state["v_lr"], state["v_rf"], state["v_rr"]]
        ):
            pos = wheel_pos[name]
            pos_world = np.array([x, y]) + rot @ pos
            vec_world = rot @ vec
            wheel_markers[name].set_data([pos_world[0]], [pos_world[1]])
            line = wheel_lines[name]
            dx = vec_world[0] * wheel_vec_scale
            dy = vec_world[1] * wheel_vec_scale
            line.set_data([pos_world[0], pos_world[0] + dx], [pos_world[1], pos_world[1] + dy])

        ax_robot.set_title(
            f"Swerve Chassis Velocity Visualization\n"
            f"t={ts[frame]:.2f}s, vx={data['vx'][frame]:.2f}, vy={data['vy'][frame]:.2f}, wz={data['wz'][frame]:.2f}"
        )

        speed_cursor.set_xdata([ts[frame], ts[frame]])
        angle_cursor.set_xdata([ts[frame], ts[frame]])
        delta_cursor.set_xdata([ts[frame], ts[frame]])

        return []

    ani = FuncAnimation(fig, update, frames=len(ts), interval=10, blit=False, repeat=True)

    if save_animation:
        total_frames = len(ts)

        def progress_callback(current_frame, total_frames_arg):
            if total_frames_arg <= 0:
                return
            percent = (current_frame + 1) / total_frames_arg * 100.0
            print(f"Rendering: {current_frame + 1}/{total_frames_arg} ({percent:.1f}%)")

        ani.save(
            output_path,
            fps=output_fps,
            dpi=150,
            progress_callback=progress_callback,
        )
        plt.close(fig)
        return

    paused = {"value": False}

    def on_key(event):
        if event.key in {" ", "p"}:
            if paused["value"]:
                ani.event_source.start()
            else:
                ani.event_source.stop()
            paused["value"] = not paused["value"]

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
