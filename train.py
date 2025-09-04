# train.py

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from model import IKNet
from dataset import get_data_loaders, STANDARDIZE_STATS
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import genesis as gs

# 在使用 Genesis 之前先初始化（优先 GPU，回退 CPU）
try:
    backend = gs.gpu if torch.cuda.is_available() else gs.cpu
except Exception:
    backend = gs.cpu
gs.init(backend=backend)
# 防止 DataLoader 随机采样在 CUDA 默认设备下的生成器设备不匹配
try:
    torch.set_default_device('cpu')
except Exception:
    pass

# --- 1. 超参数和配置 ---
CONFIG = {
    "dataset_path": "./datasets/bxi_arm_ik_dataset.npz",
    "model_save_path": "./outputs/best_ik_model.pth",
    "learning_rate": 1e-3,
    "batch_size": 512,
    "epochs": 100,
    # 位姿损失权重
    "pos_weight": 1.0,
    "ori_weight": 0.5,
    # 平衡项：可先保持较小（标准化空间与参考关节接近）
    "lambda_smooth": 0.01,
    # 梯度裁剪
    "max_grad_norm": 2.0,
    # Adam 衰减
    "weight_decay": 1e-5,
    # Genesis 相关
    "xml_path": "./mjcf/mjmodel.xml",  # 与数据集一致
    "ee_link_name": "",               # 可填末端链接名；留空则取最后一个链接
    "fk_envs": 512,                     # 正运动学并行环境数，需 >= batch_size
}

# --- 2. 训练设置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 加载数据（含标准化）
train_loader, val_loader, input_dim, output_dim = get_data_loaders(
    CONFIG["dataset_path"], CONFIG["batch_size"]
)
num_joints = output_dim

# 将标准化统计转为Tensor（放到device）
x_mean = torch.from_numpy(STANDARDIZE_STATS["x_mean"]).to(device)
x_std = torch.from_numpy(STANDARDIZE_STATS["x_std"]).to(device)
y_mean = torch.from_numpy(STANDARDIZE_STATS["y_mean"]).to(device)
y_std = torch.from_numpy(STANDARDIZE_STATS["y_std"]).to(device)

# 目标位姿在 X 中的切片（X = [q_ref(num_joints), p(3), o(4)])
pos_slice = slice(num_joints, num_joints + 3)
quat_slice = slice(num_joints + 3, num_joints + 7)

# --- Genesis 场景与机器人（一次性初始化，可复用到所有batch）---
scene = gs.Scene(show_viewer=False)
robot = scene.add_entity(gs.morphs.MJCF(file=CONFIG["xml_path"], requires_jac_and_IK=True))
scene.build(n_envs=CONFIG["fk_envs"])

# 解析末端链接索引：优先按名查找，找不到则默认最后一个链接
if CONFIG.get("ee_link_name"):
    try:
        ee_idx = next(i for i, lk in enumerate(robot.links) if getattr(lk, "name", None) == CONFIG["ee_link_name"])
    except StopIteration:
        print(f"警告: 未找到链接名 '{CONFIG['ee_link_name']}'，使用最后一个链接作为末端。")
        ee_idx = robot.n_links - 1
else:
    ee_idx = robot.n_links - 1

# 四元数工具（w,x,y,z）
def quat_conj(q):
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)

def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw
    ), dim=-1)

def quat_to_rotvec(q, eps=1e-8):
    q = F.normalize(q, p=2, dim=-1)
    w = q[..., 0:1]  # 保持为 (B,1)
    v = q[..., 1:]
    v_norm = v.norm(dim=-1, keepdim=True).clamp(min=eps)  # (B,1)
    angle = 2.0 * torch.atan2(v_norm, (w.abs() + eps))    # (B,1)
    axis = v / v_norm                                     # (B,3)
    return angle * axis                                   # (B,3)

# 批量 FK + 雅可比（基于 Genesis）。注意：要求 B <= fk_envs。
@torch.no_grad()
def fk_and_jac(qpos_batch: torch.Tensor):
    B = qpos_batch.shape[0]
    if B > CONFIG["fk_envs"]:
        raise RuntimeError(f"当前批大小 {B} 超过 fk_envs={CONFIG['fk_envs']}，请增大 CONFIG['fk_envs'] 或减小 batch_size")
    q_cpu = qpos_batch.detach().cpu()
    envs_idx = torch.arange(B, dtype=torch.long)
    robot.set_qpos(q_cpu, envs_idx=envs_idx, zero_velocity=True)
    pos = robot.get_links_pos(links_idx_local=[ee_idx], envs_idx=envs_idx)  # (B,1,3)
    quat = robot.get_links_quat(links_idx_local=[ee_idx], envs_idx=envs_idx) # (B,1,4)
    J = robot.get_jacobian(robot.links[ee_idx])                               # (fk_envs,6,N)
    # 只取前 B 个环境
    Jb = J[:B]
    pos = pos[:, 0, :]
    quat = F.normalize(quat[:, 0, :], p=2, dim=-1)
    return pos.to(device), quat.to(device), Jb.to(device)

# 实例化模型、损失函数和优化器
model = IKNet(input_dim, output_dim).to(device)
optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
# 平滑度损失: 预测关节角和参考关节角（同样在标准化空间）的差距
loss_smooth_fn = nn.MSELoss()

# 学习率调度：监控验证损失，停滞则降 lr
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-6)

# --- 3. 训练和验证循环 ---
train_losses = []
val_losses = []
best_val_loss = float('inf')

print("\n--- 开始训练 ---")
for epoch in tqdm(range(CONFIG["epochs"])):
    # -- 训练阶段 --
    model.train()
    running_train_loss = 0.0
    for batch_X, batch_Y_target in train_loader:
        batch_X = batch_X.to(device)
        batch_Y_target = batch_Y_target.to(device)
        
        # 参考关节角（标准化空间）
        q_ref_std = batch_X[:, :num_joints]

        # 前向传播 -> 标准化空间的关节
        q_pred_std = model(batch_X)
        
        # 反标准化到物理关节空间
        q_pred = q_pred_std * y_std + y_mean  # (B, num_joints)

        # 反标准化获得目标位姿（位置+四元数）
        X_denorm = batch_X * x_std + x_mean
        p_tgt = X_denorm[:, pos_slice]
        q_tgt = F.normalize(X_denorm[:, quat_slice], p=2, dim=-1)

        # Genesis 批量正运动学 + 雅可比
        p_pred, q_pred_quat, J = fk_and_jac(q_pred)

        # 末端位姿误差
        e_pos = p_pred - p_tgt                            # (B,3)
        q_err = quat_mul(q_tgt, quat_conj(q_pred_quat))   # 目标相对预测
        e_rot = quat_to_rotvec(q_err)                     # (B,3)

        # 标量损失（仅用于记录）
        pose_loss_scalar = 0.5 * (
            CONFIG["pos_weight"] * (e_pos.pow(2).sum(dim=-1)) +
            CONFIG["ori_weight"] * (e_rot.pow(2).sum(dim=-1))
        ).mean()

        # 对关节的梯度：grad_q = J^T * [w_pos*e_pos, w_ori*e_rot]
        e6 = torch.cat([
            CONFIG["pos_weight"] * e_pos,
            CONFIG["ori_weight"] * e_rot
        ], dim=-1)                                         # (B,6)
        grad_q = torch.bmm(J.transpose(1, 2), e6.unsqueeze(-1)).squeeze(-1)  # (B,N)
        grad_q = grad_q / e6.shape[0]  # 平均化 batch

        # 平滑正则（在标准化空间）用于辅助收敛
        loss_smooth = loss_smooth_fn(q_pred_std, q_ref_std)

        # 反向传播与更新：对 q_pred 手动反传，再对平滑正则正常 backprop
        optimizer.zero_grad()
        q_pred.backward(grad_q, retain_graph=True)
        (CONFIG["lambda_smooth"] * loss_smooth).backward()
        if CONFIG["max_grad_norm"] is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["max_grad_norm"])
        optimizer.step()
        
        total_loss_scalar = pose_loss_scalar.item() + CONFIG["lambda_smooth"] * loss_smooth.item()
        running_train_loss += total_loss_scalar
    
    avg_train_loss = running_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # -- 验证阶段 --
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for batch_X, batch_Y_target in val_loader:
            batch_X = batch_X.to(device)
            batch_Y_target = batch_Y_target.to(device)

            q_ref_std = batch_X[:, :num_joints]
            q_pred_std = model(batch_X)
            q_pred = q_pred_std * y_std + y_mean

            X_denorm = batch_X * x_std + x_mean
            p_tgt = X_denorm[:, pos_slice]
            q_tgt = F.normalize(X_denorm[:, quat_slice], p=2, dim=-1)

            p_pred, q_pred_quat, J = fk_and_jac(q_pred)

            e_pos = p_pred - p_tgt
            q_err = quat_mul(q_tgt, quat_conj(q_pred_quat))
            e_rot = quat_to_rotvec(q_err)

            pose_loss_scalar = 0.5 * (
                CONFIG["pos_weight"] * (e_pos.pow(2).sum(dim=-1)) +
                CONFIG["ori_weight"] * (e_rot.pow(2).sum(dim=-1))
            ).mean()
            loss_smooth = loss_smooth_fn(q_pred_std, q_ref_std)
            total_loss_scalar = pose_loss_scalar.item() + CONFIG["lambda_smooth"] * loss_smooth.item()
            
            running_val_loss += total_loss_scalar
            
    avg_val_loss = running_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    # 调度学习率
    scheduler.step(avg_val_loss)

    # 打印 epoch 信息
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Epoch [{epoch+1}/{CONFIG['epochs']}], 训练损失: {avg_train_loss:.6f}, 验证损失: {avg_val_loss:.6f}, LR: {current_lr:.2e}")

    # 保存表现最好的模型
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save({
            'model_state_dict': model.state_dict(),
            'standardize_stats': STANDARDIZE_STATS,
            'input_dim': input_dim,
            'output_dim': output_dim,
        }, CONFIG["model_save_path"])
        print(f"  -> 验证损失降低，模型已保存至 '{CONFIG['model_save_path']}'")

print("\n--- 训练完成 ---")

# --- 4. 绘制损失曲线 ---
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='训练损失')
plt.plot(val_losses, label='验证损失')
plt.title('训练过程中的损失变化')
plt.xlabel('Epochs')
plt.ylabel('损失')
plt.legend()
plt.grid(True)
plt.savefig("loss_curve.png")
print("损失曲线图已保存为 'loss_curve.png'")