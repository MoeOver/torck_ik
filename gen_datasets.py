import mujoco
import numpy as np
from tqdm import tqdm
import pathlib
CONFIG = {
    # 替换为你的 MuJoCo XML/MJCF 文件路径
    "xml_path": "./mjcf/mjmodel.xml", 
    # 在你的 XML 文件中为末端执行器定义的 <site> 的名字
    "eef_site_name": "eef_site", 
    # 你想生成的数据样本数量
    "num_samples": 1e6, 
    # 输出文件的路径
    "output_path": "./datasets/bxi_arm_ik_dataset.npz" 
}

class DatasetGenerator:
    """
    使用 MuJoCo 为逆运动学神经网络生成数据集。
    采用正向运动学优先和碰撞拒绝采样的方法。
    """
    def __init__(self, xml_path: str, eef_site_name: str):
        """
        初始化生成器并加载 MuJoCo 模型。
        """
        try:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
            self.data = mujoco.MjData(self.model)
            print(f"模型 '{xml_path}' 加载成功。")
        except Exception as e:
            raise IOError(f"无法加载或解析模型文件: {xml_path}\nError: {e}")

        # 获取关节信息 (我们只关心可动的关节)
        self.joint_ids = [i for i, jnt_type in enumerate(self.model.jnt_type) if jnt_type != mujoco.mjtJoint.mjJNT_FREE and jnt_type != mujoco.mjtJoint.mjJNT_BALL]
        self.q_indices = [self.model.jnt_qposadr[i] for i in self.joint_ids]
        self.num_joints = len(self.joint_ids)
        self.joint_limits = self.model.jnt_range[self.joint_ids]
        
        print(f"找到 {self.num_joints} 个可动关节。")

        # 获取末端执行器的 site ID
        try:
            self.eef_site_id = self.model.site(eef_site_name).id
        except KeyError:
            raise ValueError(f"在模型中找不到名为 '{eef_site_name}' 的 site。请检查你的 XML 文件。")
            
    def _sample_q(self) -> np.ndarray:
        """在关节限制内随机采样一个关节配置 q。"""
        low, high = self.joint_limits.T
        return np.random.uniform(low, high)

    def _is_in_collision(self, q: np.ndarray) -> bool:
        """
        检查给定的关节配置 q 是否会导致碰撞。
        """
        # 注意：这里需要确保 q 的维度与 self.data.qpos 的可动部分匹配
        self.data.qpos[self.q_indices] = q
        mujoco.mj_forward(self.model, self.data)
        
        # data.ncon > 0 表示存在至少一个接触（碰撞）
        # 注意：你可能需要更复杂的逻辑来忽略例如“手指接触物体”等良性接触
        return self.data.ncon > 0

    def generate(self, num_samples: int, output_path: str):
        """
        生成并保存数据集。
        """
        # 确保为整数
        num_samples = int(num_samples)

        X_data = []  # 输入: [q_ref, p_target, o_target]
        Y_data = []  # 标签: q_solution

        print(f"开始生成 {num_samples} 个数据样本...")
        
        pbar = tqdm(total=num_samples)
        low, high = self.joint_limits.T
        joint_span = (high - low)
        # 相对关节跨度的噪声强度（5% 作为默认）
        noise_scale = 0.05

        while len(Y_data) < num_samples:
            # 1. 随机采样一个候选的 q_solution
            q_solution_candidate = self._sample_q()
            
            # 2. 检查碰撞。如果碰撞，则丢弃并重试
            if self._is_in_collision(q_solution_candidate):
                continue
            
            # --- 如果样本有效 (无碰撞) ---
            
            # 3. 正向运动学：计算末端位姿 (p_target, o_target)
            # 已经在 _is_in_collision 中设置了 qpos 并调用了 mj_forward
            p_target = self.data.site_xpos[self.eef_site_id].copy()
            # 使用四元数表示姿态，对神经网络更友好
            site_rotation_matrix = self.data.site_xmat[self.eef_site_id]
            
            # 3b. 创建一个空数组来存储转换后的四元数
            o_target = np.empty(4)
            
            # 3c. 调用 mujoco 工具函数将旋转矩阵转换为四元数
            mujoco.mju_mat2Quat(o_target, site_rotation_matrix)
            
            # 4. 生成一个“接近真实解”的 q_ref（上一时刻的关节位置）
            noise = np.random.normal(loc=0.0, scale=noise_scale * joint_span, size=self.num_joints)
            q_ref = q_solution_candidate + noise
            # 裁剪到关节范围
            q_ref = np.clip(q_ref, low, high)
            
            # 5. 组合数据
            # 输入向量: (q_ref, p_target, o_target)
            x = np.concatenate([q_ref, p_target, o_target])
            # 标签: q_solution
            y = q_solution_candidate
            
            X_data.append(x)
            Y_data.append(y)
            pbar.update(1)
            
        pbar.close()

        # 6. 保存数据集（包含关节上下限，便于后续约束或反标准化）
        output_file = pathlib.Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        np.savez_compressed(
            output_file,
            X=np.array(X_data, dtype=np.float32),
            Y=np.array(Y_data, dtype=np.float32),
            joint_lower=low.astype(np.float32),
            joint_upper=high.astype(np.float32)
        )
        print(f"\n数据集成功生成并保存到: {output_file}")
        print(f"输入数据 X 的维度: {np.array(X_data).shape}")
        print(f"标签数据 Y 的维度: {np.array(Y_data).shape}")

if __name__ == "__main__":
    generator = DatasetGenerator(
        xml_path=CONFIG["xml_path"],
        eef_site_name=CONFIG["eef_site_name"]
    )
    generator.generate(
        num_samples=CONFIG["num_samples"],
        output_path=CONFIG["output_path"]
    )