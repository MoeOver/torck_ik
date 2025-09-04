import argparse
import time
import sys
import numpy as np
import torch
from model import IKNet
import mujoco
import mujoco.viewer

# --------- numpy 四元数工具（w,x,y,z） ---------
def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n

def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw
    ], dtype=np.float64)

def axis_angle_quat(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = axis / axis_norm
    half = angle * 0.5
    s = np.sin(half)
    return np.array([np.cos(half), axis[0]*s, axis[1]*s, axis[2]*s], dtype=np.float64)

# --------- 键盘（keyboard 库） ---------
try:
    import keyboard as kb
except Exception:
    kb = None

# --------- 目标/实际位姿坐标轴可视化（User Scene 绘制箭头） ---------
def _draw_axes_begin(viewer):
    # 清空上一帧自定义几何体
    viewer.user_scn.ngeom = 0


def _draw_axes(viewer, pos, quat, axis_len=0.08, radius=0.004, colors=None):
    # colors: [(r,g,b,a) for x,y,z]
    if colors is None:
        colors = [
            (1.0, 0.0, 0.0, 1.0),  # X 红
            (0.0, 1.0, 0.0, 1.0),  # Y 绿
            (0.0, 0.0, 1.0, 1.0),  # Z 蓝
        ]
    # 旋转矩阵
    mat9 = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat9, quat)
    R = mat9.reshape(3, 3)
    # 三个轴方向（列向量）
    axes = [R[:, 0], R[:, 1], R[:, 2]]
    # 添加三根箭头（使用 mjv_connector(geom, ...)）
    for i in range(3):
        if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
            break
        p0 = np.asarray(pos, dtype=np.float64).reshape(3)
        p1 = (p0 + axis_len * np.asarray(axes[i], dtype=np.float64)).reshape(3)
        # 取一个可写的 geom 槽位
        g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, float(radius), p0, p1)
        rgba = np.asarray(colors[i], dtype=np.float32)
        g.rgba[:4] = rgba
        viewer.user_scn.ngeom += 1

def build_argparser():
    p = argparse.ArgumentParser(description="IK 模型实时测试（键盘控制目标位姿）")
    p.add_argument("--model", default="./outputs/best_ik_model.pth", help="模型权重路径")
    p.add_argument("--xml", default="./mjcf/mjmodel.xml", help="MuJoCo MJCF 路径")
    p.add_argument("--eef_site", default="eef_site", help="末端 site 名称，用于读取实际位姿")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="推理设备")
    p.add_argument("--pos_step", type=float, default=0.01, help="平移步长(米) WASD/RF")
    p.add_argument("--ang_step_deg", type=float, default=5.0, help="旋转步长(度) U/O(roll) I/K(pitch) J/L(yaw)")
    return p


def main():
    args = build_argparser().parse_args()

    # 设备
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"使用设备: {device}")

    # 加载模型与标准化统计
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    input_dim = ckpt.get('input_dim')
    output_dim = ckpt.get('output_dim')
    std_stats = ckpt.get('standardize_stats', {})
    x_mean = torch.tensor(std_stats.get('x_mean'), dtype=torch.float32)
    x_std  = torch.tensor(std_stats.get('x_std'),  dtype=torch.float32)
    y_mean = torch.tensor(std_stats.get('y_mean'), dtype=torch.float32)
    y_std  = torch.tensor(std_stats.get('y_std'),  dtype=torch.float32)
    joint_lower = std_stats.get('joint_lower')
    joint_upper = std_stats.get('joint_upper')
    joint_lower = torch.tensor(joint_lower, dtype=torch.float32) if joint_lower is not None else None
    joint_upper = torch.tensor(joint_upper, dtype=torch.float32) if joint_upper is not None else None

    model = IKNet(input_dim, output_dim).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # MuJoCo 模型
    mj_model = mujoco.MjModel.from_xml_path(args.xml)
    mj_data = mujoco.MjData(mj_model)
    # 末端 site id
    try:
        eef_site_id = mj_model.site(args.eef_site).id
    except Exception:
        print(f"警告：找不到 site '{args.eef_site}'，将无法读取实际末端位姿。")
        eef_site_id = None

    # 初始参考关节（q_ref）与目标位姿（从当前 qpos 计算）
    q_ref = np.zeros(output_dim, dtype=np.float64)
    mj_data.qpos[:output_dim] = q_ref
    mujoco.mj_forward(mj_model, mj_data)
    p_target = mj_data.site_xpos[eef_site_id].copy() if eef_site_id is not None else np.array([0.4, 0.0, 0.3])
    # site_xmat 是 3x3（flatten 9）
    o_target = np.empty(4, dtype=np.float64)
    if eef_site_id is not None:
        mujoco.mju_mat2Quat(o_target, mj_data.site_xmat[eef_site_id])
    else:
        o_target[:] = np.array([1.0, 0.0, 0.0, 0.0])

    # 可视化目标：需要 mocap body
    have_mocap = getattr(mj_model, 'nmocap', 0) > 0
    if not have_mocap:
        print("提示：MJCF 未定义 mocap body，将无法以小球显示目标位姿，仅在终端打印位姿信息。")

    # 键盘说明
    if kb is None:
        print("提示：未安装或无法加载 keyboard 库，键盘控制不可用。可安装 `keyboard` 并在 Windows 管理员权限下运行以启用键控。")
    print("键位: WASD 平面移动, R/F 上下, U/O roll -, +, I/K pitch +, -, J/L yaw -, +, Space 重置目标, Q 或 Esc 退出")

    # 推理循环（被动 viewer）
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        last_print_t = 0.0
        space_down = False
        while viewer.is_running():
            # 键盘处理（keyboard 按住生效）
            if kb is not None:
                step_p = args.pos_step
                step_a = np.deg2rad(args.ang_step_deg)
                if kb.is_pressed('w'):
                    p_target[1] += step_p
                if kb.is_pressed('s'):
                    p_target[1] -= step_p
                if kb.is_pressed('a'):
                    p_target[0] -= step_p
                if kb.is_pressed('d'):
                    p_target[0] += step_p
                if kb.is_pressed('r'):
                    p_target[2] += step_p
                if kb.is_pressed('f'):
                    p_target[2] -= step_p
                if kb.is_pressed('u'):
                    o_target = quat_mul(axis_angle_quat([1,0,0], -step_a), o_target)
                if kb.is_pressed('o'):
                    o_target = quat_mul(axis_angle_quat([1,0,0], +step_a), o_target)
                if kb.is_pressed('i'):
                    o_target = quat_mul(axis_angle_quat([0,1,0], +step_a), o_target)
                if kb.is_pressed('k'):
                    o_target = quat_mul(axis_angle_quat([0,1,0], -step_a), o_target)
                if kb.is_pressed('j'):
                    o_target = quat_mul(axis_angle_quat([0,0,1], -step_a), o_target)
                if kb.is_pressed('l'):
                    o_target = quat_mul(axis_angle_quat([0,0,1], +step_a), o_target)
                # Space 触发一次
                if kb.is_pressed('space') and not space_down:
                    mj_data.qpos[:output_dim] = q_ref
                    mujoco.mj_forward(mj_model, mj_data)
                    if eef_site_id is not None:
                        p_target = mj_data.site_xpos[eef_site_id].copy()
                        mujoco.mju_mat2Quat(o_target, mj_data.site_xmat[eef_site_id])
                    else:
                        p_target = np.array([0.4, 0.0, 0.3])
                        o_target = np.array([1.0, 0.0, 0.0, 0.0])
                    space_down = True
                elif not kb.is_pressed('space') and space_down:
                    space_down = False
                # 退出
                if kb.is_pressed('q') or kb.is_pressed('esc'):
                    break
                # 归一化
                o_target = quat_normalize(o_target)

            # 组装模型输入并标准化：X = [q_ref, p_target, o_target]
            X = np.concatenate([
                q_ref.astype(np.float32),
                p_target.astype(np.float32),
                o_target.astype(np.float32)
            ], axis=0)
            X_t = torch.from_numpy(X).unsqueeze(0)  # (1, input_dim)
            X_std = (X_t - x_mean) / x_std

            # 推理计时
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                q_pred_std = model(X_std.to(device))
            if device.type == 'cuda':
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # 反标准化输出
            q_pred = (q_pred_std.cpu() * y_std + y_mean).squeeze(0)
            # 关节范围
            if joint_lower is not None and joint_upper is not None:
                q_pred = torch.max(torch.min(q_pred, joint_upper), joint_lower)

            # 应用到 MuJoCo（实际位姿）
            q_np = q_pred.numpy().astype(np.float64)
            mj_data.qpos[:output_dim] = q_np
            # 目标位姿（如有 mocap）
            if have_mocap:
                mj_data.mocap_pos[0] = p_target.astype(np.float64)
                mj_data.mocap_quat[0] = o_target.astype(np.float64)
            mujoco.mj_forward(mj_model, mj_data)

            # 读取实际末端位姿
            if eef_site_id is not None:
                p_act = mj_data.site_xpos[eef_site_id]
                # 误差
                pos_err = np.linalg.norm(p_act - p_target)
            else:
                p_act = None
                pos_err = np.nan

            now = time.time()
            if now - last_print_t > 0.1:
                last_print_t = now
                if p_act is not None:
                    print(f"latency: {dt_ms:.2f} ms | p_tgt: {p_target} | p_act: {p_act} | pos_err: {pos_err:.4f}", end="\r", flush=True)
                else:
                    print(f"latency: {dt_ms:.2f} ms | p_tgt: {p_target}", end="\r", flush=True)

            # 画出目标与实际末端坐标轴
            _draw_axes_begin(viewer)
            # 目标坐标轴（实心、稍粗）
            _draw_axes(viewer, p_target, o_target,
                       axis_len=0.10, radius=0.006,
                       colors=[(1.0, 0.0, 0.0, 0.9), (0.0, 1.0, 0.0, 0.9), (0.0, 0.0, 1.0, 0.9)])
            # 实际坐标轴（半透明）
            if eef_site_id is not None and p_act is not None:
                o_act = np.empty(4, dtype=np.float64)
                mujoco.mju_mat2Quat(o_act, mj_data.site_xmat[eef_site_id])
                _draw_axes(viewer, p_act, o_act,
                           axis_len=0.10, radius=0.004,
                           colors=[(1.0, 0.5, 0.5, 0.6), (0.5, 1.0, 0.5, 0.6), (0.5, 0.5, 1.0, 0.6)])

            # 同步刷新 viewer（很重要，否则画面不更新/事件不处理）
            viewer.sync()

        # 退出时换行，避免覆盖一行输出
        print()

if __name__ == "__main__":
    main()
