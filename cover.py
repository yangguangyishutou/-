import numpy as np
import matplotlib.pyplot as plt
# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
class SmokeOcclusion:
    def __init__(self):
        # 目标参数
        self.t_center = np.array([0, 200, 0])
        self.t_radius = 7.0
        self.t_height = 10.0
        self.theta_samples = np.linspace(0, 2 * np.pi, 50)
        self.z_samples = np.linspace(0, self.t_height, 10)

        # 导弹参数
        self.m0_pos = np.array([20000, 0, 2000])
        self.m_speed = 300.0
        self.m_dir = -self.m0_pos / np.linalg.norm(self.m0_pos)

        # 无人机与烟幕参数
        self.u0_pos = np.array([17800, 0, 1800])
        self.smoke_radius = 10.0
        self.smoke_sink_speed = 3.0
        self.smoke_valid_time = 20.0

        # 重力加速度
        self.g = 9.8

        # 生成目标网格点
        theta, z, r = np.meshgrid(self.theta_samples, self.z_samples, self.t_radius, indexing='ij')
        t_pos_x = self.t_center[0] + r * np.cos(theta)
        t_pos_y = self.t_center[1] + r * np.sin(theta)
        t_pos_z = z
        self.t_pos = np.stack([t_pos_x, t_pos_y, t_pos_z], axis=-1).reshape(-1, 3)

    def get_missile_pos(self, t):
        """计算时刻t的导弹位置"""
        if t < 0:
            raise ValueError("时间 t 不能为负数")
        return self.m0_pos + self.m_speed * self.m_dir * t

    def get_smoke_pos(self, t, release_time, detonation_time, u_dir, u_speed):
        """计算时刻t的烟幕中心位置"""
        if release_time < 0 or detonation_time < 0 or u_speed < 0:
            raise ValueError("release_time, detonation_time 和 u_speed 不能为负数")
        drop_pos = self.u0_pos + u_dir * u_speed * release_time
        x = drop_pos[0] + u_dir[0] * u_speed * detonation_time
        y = drop_pos[1] + u_dir[1] * u_speed * detonation_time
        z = drop_pos[2] - 0.5 * self.g * detonation_time ** 2

        # 计算z轴下降距离
        delta_t = t - detonation_time - release_time
        z -= self.smoke_sink_speed * delta_t
        return np.array([x, y, z])

    def is_occluded(self, t, release_time, detonation_time, u_dir, u_speed, return_occluded_points=False):
        """优化加速版：判断遮蔽状态，减少冗余计算并提升向量运算效率"""
        smoke_start_time = detonation_time + release_time
        smoke_end_time = smoke_start_time + self.smoke_valid_time

        # 1. 快速排除烟幕未生效时段
        if t < smoke_start_time or t > smoke_end_time:
            return (False, np.array([])) if return_occluded_points else False

        # 2. 一次性获取所有位置参数（减少函数调用开销）
        m_pos = self.get_missile_pos(t)
        smoke_pos = self.get_smoke_pos(t, release_time, detonation_time, u_dir, u_speed)
        m_minus_s = m_pos - smoke_pos  # 预计算导弹到烟幕中心向量

        # 3. 射线参数向量化计算（避免中间变量复制）
        dir_vec = self.t_pos - m_pos  # 目标点到导弹的向量 (N,3)
        A = np.einsum('ij,ij->i', dir_vec, dir_vec)  # 高效计算模长平方（替代sum+平方）

        # 4. 有效点筛选（直接获取索引而非掩码，减少内存占用）
        valid_indices = np.where(A >= 1e-6)[0]
        if not len(valid_indices):
            return (False, np.array([])) if return_occluded_points else False

        # 5. 仅对有效点计算核心参数（减少计算量）
        dir_vec_valid = dir_vec[valid_indices]
        A_valid = A[valid_indices]
        B_valid = 2 * np.einsum('ij,j->i', dir_vec_valid, m_minus_s)  # 点积优化
        C_valid = np.dot(m_minus_s, m_minus_s) - self.smoke_radius ** 2  # 标量计算

        # 6. 判别式计算与交点检测（合并逻辑，减少条件判断）
        delta_valid = B_valid ** 2 - 4 * A_valid * C_valid
        mask = delta_valid >= 0
        if not np.any(mask):
            # 无交点时直接返回
            return (False, np.array([])) if return_occluded_points else False

        # 7. 交点参数λ计算（仅对有交点的点）
        sqrt_delta = np.sqrt(delta_valid[mask])
        A_eff = A_valid[mask]
        B_eff = B_valid[mask]
        lambda1 = (-B_eff - sqrt_delta) / (2 * A_eff)
        lambda2 = (-B_eff + sqrt_delta) / (2 * A_eff)

        # 8. 有效交点判断（0 < λ < 1）
        has_intersection = np.logical_or(
            (lambda1 > 0) & (lambda1 < 1),
            (lambda2 > 0) & (lambda2 < 1)
        )

        # 9. 结果整合（映射回原始目标点索引）
        is_occluded_per_point = np.zeros(len(self.t_pos), dtype=bool)
        is_occluded_per_point[valid_indices[mask]] = has_intersection
        all_occluded = np.all(is_occluded_per_point[valid_indices])

        # 10. 返回结果（按需提取被遮蔽点）
        if return_occluded_points:
            occluded_points = self.t_pos[is_occluded_per_point]
            return all_occluded, occluded_points
        return all_occluded
