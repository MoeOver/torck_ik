import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from model import IKNet
from dataset import get_data_loaders
import mujoco
import mujoco.viewer
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IK 模型多样本测试与可视化")
    parser.add_argument("--split", choices=["train", "val"], default="val", help="选择测试集：train 或 val")
    parser.add_argument("--indices", type=str, default=None, help="逗号分隔的样本索引，例如: 0,5,12；与 --count 互斥")
    parser.add_argument("--count", type=int, default=1, help="测试前 N 条样本（当未指定 --indices 时生效）")
    args = parser.parse_args()

    ckpt = torch.load("./outputs/best_ik_model.pth", map_location="cpu", weights_only=False)
    input_dim = ckpt.get('input_dim', 14)
    output_dim = ckpt.get('output_dim', 7)
    std_stats = ckpt.get('standardize_stats', {})
    # 反标准化所需统计
    x_mean = std_stats.get('x_mean')
    x_std = std_stats.get('x_std')
    y_mean = std_stats.get('y_mean')
    y_std = std_stats.get('y_std')

    x_mean_t = torch.tensor(x_mean, dtype=torch.float32) if x_mean is not None else None
    x_std_t = torch.tensor(x_std, dtype=torch.float32) if x_std is not None else None
    y_mean_t = torch.tensor(y_mean, dtype=torch.float32) if y_mean is not None else None
    y_std_t = torch.tensor(y_std, dtype=torch.float32) if y_std is not None else None

    joint_lower = std_stats.get('joint_lower')
    joint_upper = std_stats.get('joint_upper')
    if joint_lower is not None:
        joint_lower = torch.tensor(joint_lower, dtype=torch.float32)
    if joint_upper is not None:
        joint_upper = torch.tensor(joint_upper, dtype=torch.float32)

    model = IKNet(input_dim, output_dim)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 这里的 loader 仅用于拿到样本（标准化空间）
    train_loader, val_loader, input_dim_, output_dim_ = get_data_loaders(
        './datasets/bxi_arm_ik_dataset.npz', 1
    )
    loader = train_loader if args.split == 'train' else val_loader
    num_joints = output_dim

    # 解析 indices 或 count
    target_indices = None
    if args.indices:
        try:
            target_indices = [int(i.strip()) for i in args.indices.split(',') if i.strip() != ""]
        except ValueError:
            raise ValueError("--indices 需要是逗号分隔的整数，如 0,5,12")
        target_indices_set = set(target_indices)
    else:
        target_count = max(1, int(args.count))

    # 加载 MuJoCo 模型（复用）
    model_path = "./mjcf/mjmodel.xml"
    mj_model = mujoco.MjModel.from_xml_path(model_path)

    processed = 0
    for idx, (batch_X, batch_Y_target) in enumerate(loader):
        if target_indices is not None:
            if idx not in target_indices_set:
                continue
        else:
            if processed >= target_count:
                break

        # 预测（标准化空间）
        q_pred_std = model(batch_X)
        # 反标准化到原空间（输出）
        if y_mean_t is not None and y_std_t is not None:
            q_pred = q_pred_std * y_std_t + y_mean_t
            y_target = batch_Y_target * y_std_t + y_mean_t
        else:
            q_pred = q_pred_std
            y_target = batch_Y_target

        # 约束到关节范围
        if joint_lower is not None and joint_upper is not None:
            q_pred = torch.max(torch.min(q_pred, joint_upper), joint_lower)

        # 从输入中还原出期望末端位姿 (p_target, o_target)
        if x_mean_t is not None and x_std_t is not None:
            X_real = batch_X * x_std_t + x_mean_t
        else:
            X_real = batch_X
        # X = [q_ref (num_joints), p_target(3), o_target(4)]
        p_target = X_real[:, num_joints:num_joints+3].squeeze(0).numpy()
        o_target = X_real[:, num_joints+3:num_joints+7].squeeze(0).numpy()
        # 规范化四元数
        norm = np.linalg.norm(o_target)
        if norm > 1e-8:
            o_target = o_target / norm
        else:
            o_target = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        print(f"\n===== 样本 {idx} ({args.split}) =====")
        print("预测关节角(原始量纲):\n", q_pred)
        print("目标关节角(原始量纲):\n", y_target)
        print("目标末端位置 p_target:", p_target)
        print("目标末端姿态四元数 o_target:", o_target)

        # 准备 MuJoCo data，并设置关节
        mj_data = mujoco.MjData(mj_model)
        q_pred_np = q_pred.detach().numpy().flatten()
        mj_data.qpos[:len(q_pred_np)] = q_pred_np

        # 若存在 mocap body，则用其指示目标点
        if getattr(mj_model, 'nmocap', 0) > 0:
            mj_data.mocap_pos[0] = p_target.astype(np.float64)
            mj_data.mocap_quat[0] = o_target.astype(np.float64)
        else:
            print("警告：模型中未定义 mocap body，无法用 mocap 显示目标点。请在 MJCF 中添加一个 body mocap='true' 并在其下添加 site 作为标记。")

        # 前向运动学计算
        mujoco.mj_forward(mj_model, mj_data)
        
        # 可视化（逐样本弹窗）
        with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
            print("按 Ctrl+C 或关闭窗口退出当前样本可视化，随后将加载下一个样本（如有）")
            try:
                while viewer.is_running():
                    pass
            except KeyboardInterrupt:
                print("退出当前样本可视化")

        processed += 1
        if target_indices is not None and processed >= len(target_indices):
            break