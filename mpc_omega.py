"""
MPC 角速度控制器（软约束 NMPC，基于 CasADi/IPOPT）

对比：原始仿真固定 wz vs MPC 优化后的 wz
"""

import math
import numpy as np
import matplotlib.pyplot as plt
import casadi as ca
from matplotlib.animation import FuncAnimation

from simulate import simulate
from swerve_kinematics import SwerveKinematics

# ─────────────────────────────────────────────
# 1. 仿真参数（与 simulate.py 保持一致）
# ─────────────────────────────────────────────
DT          = 0.05          # 时间步长 [s]
TOTAL_TIME  = 30.0           # 仿真总时长 [s]
HALF_LENGTH = 0.25          # 前后半轴距 l [m]
HALF_WIDTH  = 0.25          # 左右半轮距 w [m]
# ICR 安全距离：车轮到底盘中心的距离 sqrt(l^2 + w^2)
ICR_SAFE_RADIUS = math.sqrt(HALF_LENGTH**2 + HALF_WIDTH**2)  # ≈ 0.3536 m

# ─────────────────────────────────────────────
# 2. MPC 超参数
# ─────────────────────────────────────────────
N          = 20             # 预测步长
Q_OMEGA    = 10.0            # 跟踪参考角速度权重
R_U        = 0.1            # 控制输入（角加速度）平滑权重
Q_B        = 5.5            # ICR 安全屏障权重（避免 ρ ≈ r）
Q_F        = 2.0            # 终端代价权重
EPSILON    = 1e-4           # 屏障数值稳定项

OMEGA_MIN  = 0.5            # 角速度下限 [rad/s]
OMEGA_MAX  = 6.0            # 角速度上限 [rad/s]
U_MIN      = -5.0          # 角加速度下限 [rad/s²]
U_MAX      = 5.0           # 角加速度上限 [rad/s²]


# ─────────────────────────────────────────────
# 3. 底盘速度指令（与 main.py 一致）
# ─────────────────────────────────────────────
def chassis_command_base(t: float):
    vx = 2.0 * math.sin(0.7*t)
    vy = 1.0*math.cos(0.5*t)
    wz = 3.0        # 原始固定角速度，作为参考
    return vx, vy, wz


# ─────────────────────────────────────────────
# 3b. 辅助工具函数
# ─────────────────────────────────────────────
def icr_world_from_body(result):
    """将体坐标系下的瞬心变换到世界坐标系（与 main.py 逻辑完全一致）。"""
    xa  = result["x"]
    ya  = result["y"]
    th  = result["theta"]
    ixb = result["icr_x"]
    iyb = result["icr_y"]

    ixw = np.full(len(xa), np.inf)
    iyw = np.full(len(xa), np.inf)
    for i in range(len(xa)):
        if not (np.isfinite(ixb[i]) and np.isfinite(iyb[i])):
            continue
        c, s = np.cos(th[i]), np.sin(th[i])
        ixw[i] = xa[i] + c * ixb[i] - s * iyb[i]
        iyw[i] = ya[i] + s * ixb[i] + c * iyb[i]
    mask = np.isfinite(ixw) & np.isfinite(iyw)
    return ixw, iyw, mask


def resimulate_with_mpc_wz(vx_w_arr, vy_w_arr, wz_mpc_arr):
    """
    用 MPC 角速度重新积分机器人位姿，线速度指令保持与原始仿真一致。
    返回与 simulate() 兼容的结果字典。
    """
    swerve = SwerveKinematics(
        wheel_radius=0.15,
        half_length=HALF_LENGTH,
        half_width=HALF_WIDTH,
        invert_pivot=False,
    )
    swerve.init_yaw_offset(0.0, 0.0, 0.0, 0.0)

    T = len(vx_w_arr)
    yaw_lf = yaw_lr = yaw_rf = yaw_rr = 0.0
    x = y = theta = 0.0
    eps = 1e-9

    x_list, y_list, theta_list = [], [], []
    icr_x_list, icr_y_list = [], []
    states = []

    for k in range(T):
        vxw = float(vx_w_arr[k])
        vyw = float(vy_w_arr[k])
        wz  = float(wz_mpc_arr[k])

        c, s = math.cos(theta), math.sin(theta)
        vxb =  c * vxw + s * vyw
        vyb = -s * vxw + c * vyw

        icr_x = (-vyb / wz) if abs(wz) >= eps else np.inf
        icr_y = ( vxb / wz) if abs(wz) >= eps else np.inf

        res = swerve.calc(vxb, vyb, wz, yaw_lf, yaw_lr, yaw_rf, yaw_rr)
        res["icr_x"] = icr_x
        res["icr_y"] = icr_y

        yaw_lf = res["angle_lf"]
        yaw_lr = res["angle_lr"]
        yaw_rf = res["angle_rf"]
        yaw_rr = res["angle_rr"]

        x_list.append(x);  y_list.append(y);  theta_list.append(theta)
        icr_x_list.append(icr_x);  icr_y_list.append(icr_y)
        states.append(res)

        x     += vxw * DT
        y     += vyw * DT
        theta += wz  * DT

    return {
        "x":      np.array(x_list),
        "y":      np.array(y_list),
        "theta":  np.array(theta_list),
        "vx":     vx_w_arr,
        "vy":     vy_w_arr,
        "wz":     wz_mpc_arr,
        "icr_x":  np.array(icr_x_list),
        "icr_y":  np.array(icr_y_list),
        "states": states,
    }


# ─────────────────────────────────────────────
# 4. 构建 CasADi NMPC 求解器（离线构建一次）
# ─────────────────────────────────────────────
def build_mpc_solver():
    """
    离线构建 CasADi NLP，返回可复用的 solver 对象。
    参数化输入：
        p = [omega_current, v_0..v_{N-1}, omega_ref_0..omega_ref_N]
            共 1 + N + (N+1) = 2N+2 个参数
    优化变量：
        x_var = [omega_0..omega_N, u_0..u_{N-1}]
    """
    omega_var = ca.SX.sym("omega", N + 1)   # 状态变量
    u_var     = ca.SX.sym("u",     N)       # 控制变量

    # 参数向量：[omega_init, v[0..N-1], omega_ref[0..N]]
    p = ca.SX.sym("p", 1 + N + (N + 1))

    omega_init     = p[0]
    v_seq          = p[1 : 1 + N]          # 预测窗口内的线速度大小
    omega_ref_seq  = p[1 + N : 1 + N + (N + 1)]

    r = ICR_SAFE_RADIUS

    # ── 代价函数 ──
    J = 0
    for k in range(N):
        rho     = v_seq[k] / omega_var[k]
        barrier = 1.0 / ((rho - r) ** 2 + EPSILON)

        J += (
            Q_OMEGA * (omega_var[k] - omega_ref_seq[k]) ** 2
            + R_U   * u_var[k] ** 2
            + Q_B   * barrier
        )
    # 终端代价
    J += Q_F * (omega_var[N] - omega_ref_seq[N]) ** 2

    # ── 约束 ──
    g = []
    # 初始条件
    g.append(omega_var[0] - omega_init)
    # 动力学约束
    for k in range(N):
        g.append(omega_var[k + 1] - (omega_var[k] + DT * u_var[k]))

    g_expr = ca.vertcat(*g)                 # 长度 N+1

    # ── NLP 定义 ──
    x_var_all = ca.vertcat(omega_var, u_var)

    nlp = {
        "x": x_var_all,
        "f": J,
        "g": g_expr,
        "p": p,
    }

    opts = {
        "ipopt.print_level": 0,
        "ipopt.max_iter":    200,
        "ipopt.tol":         1e-6,
        "print_time":        False,
    }

    solver = ca.nlpsol("mpc_solver", "ipopt", nlp, opts)

    # 约束上下界（等式约束 → lbg = ubg = 0）
    lbg = [0.0] * (N + 1)
    ubg = [0.0] * (N + 1)

    # 变量上下界
    lbx = [OMEGA_MIN] * (N + 1) + [U_MIN] * N
    ubx = [OMEGA_MAX] * (N + 1) + [U_MAX] * N

    return solver, lbg, ubg, lbx, ubx


# ─────────────────────────────────────────────
# 5. 单步 MPC 求解
# ─────────────────────────────────────────────
def solve_mpc(solver, lbg, ubg, lbx, ubx,
              omega_current: float,
              v_seq: np.ndarray,
              omega_ref_seq: np.ndarray,
              x0: np.ndarray = None):
    """
    求解一步 MPC，返回 (omega_opt[0..N], u_opt[0..N-1], 完整解向量)
    v_seq          : 长度 N 的线速度预测序列
    omega_ref_seq  : 长度 N+1 的参考角速度序列
    """
    p_val = np.concatenate([[omega_current], v_seq, omega_ref_seq])

    if x0 is None:
        x0 = np.array(
            [omega_current] * (N + 1) + [0.0] * N
        )

    sol = solver(
        x0=x0,
        lbx=lbx,
        ubx=ubx,
        lbg=lbg,
        ubg=ubg,
        p=p_val,
    )

    sol_x = np.array(sol["x"]).flatten()
    omega_opt = sol_x[: N + 1]
    u_opt     = sol_x[N + 1 :]

    return omega_opt, u_opt, sol_x


# ─────────────────────────────────────────────
# 6. 完整轨迹运行 MPC（滚动时域）
# ─────────────────────────────────────────────
def run_mpc_simulation():
    """
    先跑原始仿真获取参考轨迹（vx, vy, wz_ref），
    再用 MPC 在相同轨迹上滚动控制角速度，
    返回 (result_orig, t_arr, wz_mpc, icr_rho_orig, icr_rho_mpc)
    """
    # ── 原始仿真 ──
    result_orig = simulate(chassis_command_base)
    ts   = result_orig["t"]
    vx_w = result_orig["vx"]
    vy_w = result_orig["vy"]
    wz_ref_arr = result_orig["wz"]          # 原始固定角速度，作为参考
    theta_arr  = result_orig["theta"]

    # 每步线速度大小（世界系 = 体系模长相同）
    v_arr = np.sqrt(vx_w ** 2 + vy_w ** 2)

    T = len(ts)

    # ── 构建求解器 ──
    print("Building MPC solver ...")
    solver, lbg, ubg, lbx, ubx = build_mpc_solver()
    print("Solver ready. Starting receding-horizon simulation ...")

    wz_mpc = np.zeros(T)
    omega_current = float(np.clip(wz_ref_arr[0], OMEGA_MIN, OMEGA_MAX))
    x0 = None          # 热启动向量

    for k in range(T):
        # 预测窗口索引（超出范围用最后一步填充）
        idx = np.minimum(np.arange(k, k + N),     T - 1)
        idx_ref = np.minimum(np.arange(k, k + N + 1), T - 1)

        v_seq         = v_arr[idx]
        omega_ref_seq = wz_ref_arr[idx_ref]

        # 求解 MPC
        omega_opt, u_opt, sol_x = solve_mpc(
            solver, lbg, ubg, lbx, ubx,
            omega_current, v_seq, omega_ref_seq, x0
        )

        # 应用第一个控制量（receding horizon）
        u0 = float(u_opt[0])
        omega_current = float(np.clip(omega_current + DT * u0, OMEGA_MIN, OMEGA_MAX))
        wz_mpc[k] = omega_current

        # 热启动：向前移动一步
        # 移位：[ω1..ωN, ωN, u1..uN-1, 0]
        x0_omega = np.append(omega_opt[1:], omega_opt[-1])
        x0_u     = np.append(u_opt[1:], 0.0)
        x0 = np.concatenate([x0_omega, x0_u])

        if k % 20 == 0:
            print(f"  step {k:3d}/{T}  omega_mpc={omega_current:.3f}  omega_ref={wz_ref_arr[k]:.3f}")

    # ── 计算 ICR 距离 ρ = v / ω ──
    icr_rho_orig = v_arr / np.maximum(np.abs(wz_ref_arr), 1e-9)
    icr_rho_mpc  = v_arr / np.maximum(np.abs(wz_mpc),     1e-9)

    # ── MPC 重仿真（相同线速度，MPC 角速度重新积分位姿）──
    print("Re-simulating robot pose with MPC omega ...")
    data_mpc = resimulate_with_mpc_wz(vx_w, vy_w, wz_mpc)

    return result_orig, data_mpc, ts, wz_mpc, icr_rho_orig, icr_rho_mpc, v_arr


# ─────────────────────────────────────────────
# 7. 对比绘图
# ─────────────────────────────────────────────
def plot_comparison(result_orig, ts, wz_mpc,
                    icr_rho_orig, icr_rho_mpc, v_arr):

    wz_orig = result_orig["wz"]
    r = ICR_SAFE_RADIUS

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.suptitle("MPC Angular Velocity Control vs Reference", fontsize=13, fontweight="bold")

    # -- Panel 1: angular velocity comparison --
    ax = axes[0]
    ax.plot(ts, wz_orig, color="steelblue", linewidth=1.8,
            label="Reference $\\omega$ (fixed 4.1 rad/s)")
    ax.plot(ts, wz_mpc,  color="tomato",    linewidth=1.8,
            linestyle="--", label="MPC optimised $\\omega$")
    ax.axhline(OMEGA_MIN, color="gray", linewidth=0.8, linestyle=":")
    ax.axhline(OMEGA_MAX, color="gray", linewidth=0.8, linestyle=":",
               label="$\\omega$ bounds")
    ax.set_ylabel("Angular velocity $\\omega$ [rad/s]")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, OMEGA_MAX + 0.5)

    # -- Panel 2: ICR distance rho = v/omega, highlight danger zone --
    ax = axes[1]
    ax.plot(ts, icr_rho_orig, color="steelblue", linewidth=1.8,
            label="Reference $\\rho = v/\\omega$")
    ax.plot(ts, icr_rho_mpc,  color="tomato",    linewidth=1.8,
            linestyle="--", label="MPC $\\rho = v/\\omega$")
    ax.axhline(r, color="red", linewidth=1.2, linestyle="-.",
               label=f"ICR safe radius $r = {r:.4f}$ m = $\\sqrt{{l^2+w^2}}$ (danger)")
    # danger band (+-30% r)
    ax.axhspan(r * 0.7, r * 1.3, alpha=0.12, color="red",
               label="ICR danger zone [$0.7r$, $1.3r$]")
    ax.set_ylabel("ICR distance $\\rho$ [m]")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, min(np.percentile(icr_rho_orig, 99) * 1.5, 5.0))

    # -- Panel 3: linear speed (used by MPC for planning) --
    ax = axes[2]
    ax.plot(ts, v_arr, color="seagreen", linewidth=1.8,
            label="Linear speed $v$ [m/s]")
    ax.set_ylabel("Speed [m/s]")
    ax.set_xlabel("Time [s]")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("output/mpc_comparison.png", dpi=150)
    print("Saved: output/mpc_comparison.png")
    plt.show()


# ─────────────────────────────────────────────
# 8. 动画对比：机体位置 + 瞬心轨迹
# ─────────────────────────────────────────────
def plot_animation_comparison(data_ref, data_mpc, ts,
                               icr_rho_orig, icr_rho_mpc,
                               save_animation: bool = False,
                               output_path: str = "output/mpc_comparison.mp4",
                               output_fps: int = 30):
    """
    左右并列动画：
      左上  — 原始仿真   机体轮廓 + 瞬心轨迹
      右上  — MPC 仿真   机体轮廓 + 瞬心轨迹
      下左  — ω 时序对比
      下右  — ICR ρ 时序对比
    空格 / p 键暂停/恢复。
    save_animation=True 时渲染并保存为 MP4，不弹出交互窗口。
    """
    icr_xw_ref, icr_yw_ref, mask_ref = icr_world_from_body(data_ref)
    icr_xw_mpc, icr_yw_mpc, mask_mpc = icr_world_from_body(data_mpc)

    l = HALF_LENGTH
    w = HALF_WIDTH
    WHEEL_KEYS  = ["LF", "LR", "RF", "RR"]
    wheel_local = {
        "LF": np.array([+l, +w]),
        "LR": np.array([-l, +w]),
        "RF": np.array([+l, -w]),
        "RR": np.array([-l, -w]),
    }
    VEC_SC     = 0.25
    CHASSIS_SC = 0.30

    # ── 布局 ─────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 11))
    gs  = fig.add_gridspec(3, 2, height_ratios=[2.5, 1, 1],
                           hspace=0.45, wspace=0.30)
    ax_ref   = fig.add_subplot(gs[0, 0])
    ax_mpc   = fig.add_subplot(gs[0, 1])
    ax_omega = fig.add_subplot(gs[1, :])
    ax_rho   = fig.add_subplot(gs[2, :])
    fig.suptitle("MPC",
                 fontsize=13, fontweight="bold")

    # ── 机体坐标轴范围（以轨迹为中心，留 1.5m 余量） ──
    tx, ty = data_ref["x"], data_ref["y"]      # x, y 轨迹两者相同
    margin = 1.5
    xlim = (tx.min() - margin, tx.max() + margin)
    ylim = (ty.min() - margin, ty.max() + margin)
    for ax, title in [(ax_ref, "Reference  (fixed \u03c9 = 4.1 rad/s)"),
                      (ax_mpc, "MPC Optimised \u03c9")]:
        ax.set_xlim(*xlim);  ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x [m]");  ax.set_ylabel("y [m]")
        ax.set_title(title)

    # ── 创建机体绘图对象的工厂函数 ────────────────────────
    def make_robot_artists(ax, c_body, c_icr):
        body_line,    = ax.plot([], [], "-",  color=c_body, linewidth=1.5)
        front_line,   = ax.plot([], [], "-",  color="red",  linewidth=2.5)
        chassis_line, = ax.plot([], [], "-",  color=c_body, linewidth=1.5, alpha=0.7)
        traj_line,    = ax.plot([], [], "--", color=c_body, linewidth=1.0, alpha=0.55,
                                label="body trajectory")
        icr_traj,     = ax.plot([], [], ":",  color=c_icr,  linewidth=1.0, alpha=0.7,
                                label="ICR path")
        icr_dot       = ax.scatter([], [], s=50, color=c_icr,
                                   zorder=6, label="ICR (current)")
        danger_circle = plt.Circle((0, 0), ICR_SAFE_RADIUS,
                                   fill=False, color="red", linewidth=1.0,
                                   linestyle="--", alpha=0.6,
                                   label=f"safe r={ICR_SAFE_RADIUS:.3f} m")
        ax.add_patch(danger_circle)
        wm, wl = {}, {}
        for k in WHEEL_KEYS:
            wm[k], = ax.plot([], [], "o", markersize=6)
            wl[k], = ax.plot([], [], "-", linewidth=2)
        ax.legend(fontsize=7, loc="upper right")
        return (body_line, front_line, chassis_line,
                traj_line, icr_traj, icr_dot, danger_circle, wm, wl)

    ref_arts = make_robot_artists(ax_ref, "steelblue", "darkorange")
    mpc_arts = make_robot_artists(ax_mpc, "tomato",    "purple")

    # ── 时序子图 ──────────────────────────────────────────
    ax_omega.plot(ts, data_ref["wz"], color="steelblue", linewidth=1.5,
                  label="Reference \u03c9")
    ax_omega.plot(ts, data_mpc["wz"], color="tomato",    linewidth=1.5,
                  linestyle="--", label="MPC \u03c9")
    ax_omega.axhline(OMEGA_MIN, color="gray", linewidth=0.8, linestyle=":")
    ax_omega.axhline(OMEGA_MAX, color="gray", linewidth=0.8, linestyle=":")
    ax_omega.set_ylabel("\u03c9 [rad/s]");  ax_omega.legend(fontsize=8)
    ax_omega.grid(True, alpha=0.3)
    cur_omega = ax_omega.axvline(ts[0], color="k", linewidth=1.0, linestyle="--")

    r = ICR_SAFE_RADIUS
    ax_rho.plot(ts, icr_rho_orig, color="steelblue", linewidth=1.5,
                label="Reference \u03c1")
    ax_rho.plot(ts, icr_rho_mpc,  color="tomato",    linewidth=1.5,
                linestyle="--", label="MPC \u03c1")
    ax_rho.axhline(r, color="red", linewidth=1.2, linestyle="-.",
                   label=f"safe radius r={r:.3f} m")
    ax_rho.axhspan(r * 0.7, r * 1.3, alpha=0.10, color="red")
    ax_rho.set_ylim(0, min(np.percentile(icr_rho_orig, 99) * 1.5, 5.0))
    ax_rho.set_ylabel("\u03c1 = v/\u03c9 [m]")
    ax_rho.set_xlabel("Time [s]")
    ax_rho.legend(fontsize=8)
    ax_rho.grid(True, alpha=0.3)
    cur_rho = ax_rho.axvline(ts[0], color="k", linewidth=1.0, linestyle="--")

    # ── 单帧绘制辅助 ──────────────────────────────────────
    def draw_robot(frame, data, icr_xw, icr_yw, mask, arts):
        (body_line, front_line, chassis_line,
         traj_line, icr_traj, icr_dot, danger_circle, wm, wl) = arts

        xf    = data["x"][frame]
        yf    = data["y"][frame]
        theta = data["theta"][frame]
        c, s  = math.cos(theta), math.sin(theta)
        rot   = np.array([[c, -s], [s, c]])

        # 机体矩形
        body_local = np.array([[-l, -w], [l, -w], [l, w], [-l, w], [-l, -w]])
        bw = body_local @ rot.T + np.array([xf, yf])
        body_line.set_data(bw[:, 0], bw[:, 1])

        # 前边缘（红色）
        front_local = np.array([[l, -w], [l, w]])
        fw = front_local @ rot.T + np.array([xf, yf])
        front_line.set_data(fw[:, 0], fw[:, 1])

        # 底盘速度箭头
        cdx = data["vx"][frame] * CHASSIS_SC
        cdy = data["vy"][frame] * CHASSIS_SC
        chassis_line.set_data([xf, xf + cdx], [yf, yf + cdy])

        # 轨迹
        traj_line.set_data(data["x"][:frame + 1], data["y"][:frame + 1])

        # 瞬心轨迹
        fm = mask[:frame + 1]
        icr_traj.set_data(icr_xw[:frame + 1][fm], icr_yw[:frame + 1][fm])
        if mask[frame]:
            icr_dot.set_offsets([[icr_xw[frame], icr_yw[frame]]])
        else:
            icr_dot.set_offsets(np.empty((0, 2)))

        # 危险圆（以机体中心为圆心，半径 ICR_SAFE_RADIUS）
        danger_circle.center = (xf, yf)

        # 四轮速度方向箭头
        state = data["states"][frame]
        for k in WHEEL_KEYS:
            pw = np.array([xf, yf]) + rot @ wheel_local[k]
            vw = rot @ state[f"v_{k.lower()}"]
            wm[k].set_data([pw[0]], [pw[1]])
            wl[k].set_data([pw[0], pw[0] + vw[0] * VEC_SC],
                           [pw[1], pw[1] + vw[1] * VEC_SC])

    def update(frame):
        draw_robot(frame, data_ref, icr_xw_ref, icr_yw_ref, mask_ref, ref_arts)
        draw_robot(frame, data_mpc, icr_xw_mpc, icr_yw_mpc, mask_mpc, mpc_arts)

        ax_ref.set_title(
            f"Reference  \u03c9={data_ref['wz'][frame]:.2f} rad/s    "
            f"\u03c1={icr_rho_orig[frame]:.3f} m    t={ts[frame]:.2f} s"
        )
        ax_mpc.set_title(
            f"MPC  \u03c9={data_mpc['wz'][frame]:.2f} rad/s    "
            f"\u03c1={icr_rho_mpc[frame]:.3f} m    t={ts[frame]:.2f} s"
        )
        cur_omega.set_xdata([ts[frame], ts[frame]])
        cur_rho.set_xdata([ts[frame], ts[frame]])
        return []

    ani = FuncAnimation(fig, update, frames=len(ts),
                        interval=50, blit=False, repeat=True)

    if save_animation:
        total_frames = len(ts)

        def progress_cb(current, total):
            if total > 0:
                print(f"  Rendering: {current + 1}/{total} ({(current + 1) / total * 100:.1f}%)",
                      end="\r")

        print(f"Saving animation to {output_path} ...")
        ani.save(
            output_path,
            fps=output_fps,
            dpi=150,
            progress_callback=progress_cb,
        )
        print(f"\nAnimation saved: {output_path}")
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
    plt.savefig("output/mpc_animation_snapshot.png", dpi=100)
    print("Snapshot saved: output/mpc_animation_snapshot.png")
    plt.show()


# ─────────────────────────────────────────────
# 9. ICR 安全性统计
# ─────────────────────────────────────────────
def print_safety_stats(icr_rho_orig, icr_rho_mpc):
    r = ICR_SAFE_RADIUS
    danger_margin = 0.3 * r   # ±30%

    def near_r(rho_arr):
        return np.sum(np.abs(rho_arr - r) < danger_margin)

    n_orig = near_r(icr_rho_orig)
    n_mpc  = near_r(icr_rho_mpc)
    T = len(icr_rho_orig)

    print("\n--- ICR Safety Statistics ---")
    print(f"  Danger steps where |rho - r| < {danger_margin:.3f} m:")
    print(f"    Reference : {n_orig:4d} / {T}  ({100*n_orig/T:.1f}%)")
    print(f"    MPC       : {n_mpc:4d} / {T}  ({100*n_mpc/T:.1f}%)")
    print(f"  Reference rho  mean: {np.mean(icr_rho_orig):.4f} m  std: {np.std(icr_rho_orig):.4f}")
    print(f"  MPC       rho  mean: {np.mean(icr_rho_mpc):.4f} m  std: {np.std(icr_rho_mpc):.4f}")
    print("------------------------------")


# ─────────────────────────────────────────────
# 10. 主入口
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # ── 是否保存为视频 ──
    SAVE_VIDEO   = False                               # True = 保存 MP4，False = 交互动画
    VIDEO_PATH   = "output/mpc_comparison.mp4"
    VIDEO_FPS    = 30

    result_orig, data_mpc, ts, wz_mpc, icr_rho_orig, icr_rho_mpc, v_arr = run_mpc_simulation()
    print_safety_stats(icr_rho_orig, icr_rho_mpc)
    plot_comparison(result_orig, ts, wz_mpc, icr_rho_orig, icr_rho_mpc, v_arr)
    plot_animation_comparison(
        result_orig, data_mpc, ts, icr_rho_orig, icr_rho_mpc,
        save_animation=SAVE_VIDEO,
        output_path=VIDEO_PATH,
        output_fps=VIDEO_FPS,
    )
