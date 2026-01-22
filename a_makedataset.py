import os
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm # 进度条库，如果没有请 pip install tqdm

# ================= 配置参数 =================
CSV_PATH = '/home/xps/NeuralSymbol_AI/src/fmauch_universal_robot/ur_real_robot/ur_control/scripts/true_cutting/202512IL_workdir/data_clean2/20251216_2.csv'
IMAGE_DIR = '/home/xps/NeuralSymbol_AI/src/fmauch_universal_robot/ur_real_robot/ur_control/scripts/true_cutting/202512IL_workdir/data_clean2/rgb'
OUTPUT_HDF5 = '/home/xps/NeuralSymbol_AI/src/fmauch_universal_robot/ur_real_robot/ur_control/scripts/true_cutting/202512IL_workdir/data_clean2/cutting_dataset_2.hdf5'

# 频率与窗口设置
CONTROL_FREQ = 10     # Hz
OBS_HORIZON = 2       # 观测历史: 当前帧 + 上一帧
PRED_HORIZON = 8      # 预测未来: 未来8帧 (0.8秒)
ACTION_HORIZON = 8    # 动作长度: 我们通常预测8步，执行前几步

# 归一化参数 (根据你的切割机额定电流修改)
MAX_CURRENT = 32767   # 假设最大电流10A，用于归一化到 [0, 1]

def process_pose_data(row):
    """
    将CSV的一行转换为4x4齐次变换矩阵
    UR机器人通常使用旋转向量 (rx, ry, rz)
    """
    pos = np.array([row['tcp_x'], row['tcp_y'], row['tcp_z']])
    rot_vec = np.array([row['tcp_rx'], row['tcp_ry'], row['tcp_rz']])
    
    # 旋转向量 -> 旋转矩阵
    r = R.from_rotvec(rot_vec)
    matrix = np.eye(4)
    matrix[:3, :3] = r.as_matrix()
    matrix[:3, 3] = pos
    return matrix

def matrix_to_6d_vector(matrix):
    """
    将4x4相对变换矩阵转为 6维向量 [dx, dy, dz, drx, dry, drz]
    这里的 drx, dry, drz 是旋转向量
    """
    pos = matrix[:3, 3]
    rot = R.from_matrix(matrix[:3, :3])
    rot_vec = rot.as_rotvec()
    return np.concatenate([pos, rot_vec])

def main():
    print(f"正在读取 {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)
    
    # 1. 预计算所有的 Pose Matrix 和 归一化电流
    # 这样在循环里就不需要重复计算，速度更快
    all_matrices = []
    all_currents = []
    valid_indices = [] # 记录有对应图片的索引
    
    print("正在预处理位姿和电流数据...")
    for idx, row in tqdm(df.iterrows(), total=df.shape[0]):
        # 检查图片是否存在
        ts = int(row['timestamp_ros'])
        print(ts)
        # 注意：这里假设时间戳是字符串还是数字，根据实际文件名格式调整
        # 如果文件名是 "163123.123.png"，请保持格式一致
        img_name = f"{ts}.png" 
        img_path = os.path.join(IMAGE_DIR, img_name)
        
        if not os.path.exists(img_path):
            # print(1)
            # 如果某一行没有对应图片，跳过（或者标记为不可用）
            continue
            
        all_matrices.append(process_pose_data(row))
        
        # 电流归一化
        curr = row['end_effector_current'] / MAX_CURRENT
        all_currents.append(np.array([curr], dtype=np.float32))
        
        valid_indices.append(idx)

    total_frames = len(all_matrices)
    print(f"有效数据帧数: {total_frames}")

    # 2. 构建数据集容器
    data_dict = {
        'obs_image_paths': [], # 存路径，训练时再读取，节省内存
        'obs_pose': [],        # 存绝对位姿 (7维: xyz + quat) 给PINN做初始状态
        'obs_current': [],     # 存历史电流
        'action': []           # 存相对动作序列
    }

    print("正在构建滑动窗口样本...")
    # 循环范围：
    # start: OBS_HORIZON - 1 (确保有足够的历史数据)
    # end: total_frames - PRED_HORIZON (确保有足够的未来数据)
    
    for i in tqdm(range(OBS_HORIZON - 1, total_frames - PRED_HORIZON)):
        
        # --- A. 获取 Observation (观测) ---
        
        # 1. 图像路径 (历史 T_obs 帧)
        # 例如 OBS_HORIZON=2, i=10 -> 取 index 9, 10
        img_seq = []
        for j in range(OBS_HORIZON):
            idx_ptr = valid_indices[i - (OBS_HORIZON - 1) + j]
            ts = df.iloc[idx_ptr]['timestamp_ros']
            img_seq.append(f"{ts}.png")
        
        # 2. 电流历史 (历史 T_obs 帧)
        curr_seq = []
        for j in range(OBS_HORIZON):
            # 直接取预处理好的列表
            curr_seq.append(all_currents[i - (OBS_HORIZON - 1) + j])
        curr_seq = np.concatenate(curr_seq) # shape: (OBS_HORIZON, )
        
        # 3. 本体感知 Pose (当前时刻 i 的绝对位姿)
        # 存成 [x, y, z, qx, qy, qz, qw] 格式
        curr_matrix = all_matrices[i]
        curr_pos = curr_matrix[:3, 3]
        curr_quat = R.from_matrix(curr_matrix[:3, :3]).as_quat() # (x,y,z,w)
        proprio = np.concatenate([curr_pos, curr_quat])

        # --- B. 获取 Action (未来轨迹) ---
        
        # 计算相对于当前时刻 (i) 的未来 PRED_HORIZON 步的变化
        # Action[k] = Inverse(Pose_i) * Pose_{i+k}
        
        action_seq = []
        curr_matrix_inv = np.linalg.inv(curr_matrix) # 当前时刻的逆矩阵
        
        for k in range(1, PRED_HORIZON + 1):
            target_matrix = all_matrices[i + k]
            
            # 核心计算：工具坐标系下的相对位姿
            rel_matrix = curr_matrix_inv @ target_matrix
            
            # 转为 6维向量
            rel_vec = matrix_to_6d_vector(rel_matrix)
            action_seq.append(rel_vec)
            
        action_seq = np.array(action_seq) # Shape: (8, 6)

        # --- C. 存入列表 ---
        data_dict['obs_image_paths'].append(img_seq) # List of strings
        data_dict['obs_current'].append(curr_seq)
        data_dict['obs_pose'].append(proprio)
        data_dict['action'].append(action_seq)

    # 3. 保存为 HDF5
    print(f"正在保存到 {OUTPUT_HDF5} ...")
    with h5py.File(OUTPUT_HDF5, 'w') as f:
        # 字符串需要特殊编码
        # dt = h5py.special_dtype(vlen=str)
        # f.create_dataset('obs_image_paths', data=np.array(data_dict['obs_image_paths']), dtype=dt)
        dt = h5py.string_dtype(encoding='utf-8')

        f.create_dataset(
            'obs_image_paths',
            data=np.array(data_dict['obs_image_paths'], dtype=object),
            dtype=dt
        )
        f.create_dataset('obs_current', data=np.array(data_dict['obs_current']))
        f.create_dataset('obs_pose', data=np.array(data_dict['obs_pose']))
        f.create_dataset('action', data=np.array(data_dict['action']))
        
    print("数据集制作完成！")
    
    # ================= 检验部分 =================
    validate_dataset(data_dict)

# def validate_dataset(data):
#     """
#     可视化检验函数
#     画出所有样本中，未来第1步 (k=1) 的动作分布。
#     """
#     print("正在生成校验图表...")
#     actions = np.array(data['action']) # Shape: (N, 8, 6)
    
#     # 取出未来第1步的动作 (Next Step Action)
#     # actions[:, 0, :] -> 所有样本，第1个预测步，所有6个维度
#     first_step_actions = actions[:, 0, :] 
    
#     dx = first_step_actions[:, 0] * 1000 # 转为 mm
#     dy = first_step_actions[:, 1] * 1000
#     dz = first_step_actions[:, 2] * 1000
    
#     plt.figure(figsize=(15, 5))
    
#     # 子图1: X轴 (进给方向)
#     plt.subplot(1, 3, 1)
#     plt.plot(dx, label='Delta X (Feed)', color='r', alpha=0.7)
#     plt.title('Tool Frame Delta X (Forward)')
#     plt.ylabel('Move Distance (mm)')
#     plt.xlabel('Sample Index')
#     plt.grid(True)
#     # 期望：大部分大于0
    
#     # 子图2: Y轴 (侧向漂移)
#     plt.subplot(1, 3, 2)
#     plt.plot(dy, label='Delta Y (Side)', color='g', alpha=0.5)
#     plt.title('Tool Frame Delta Y (Drift)')
#     plt.ylim([-2, 2]) # 限制一下显示范围，因为应该很小
#     plt.grid(True)
#     # 期望：在0附近震荡
    
#     # 子图3: Z轴 (切深/下压)
#     plt.subplot(1, 3, 3)
#     plt.plot(dz, label='Delta Z (Depth)', color='b', alpha=0.5)
#     plt.title('Tool Frame Delta Z (Depth)')
#     plt.ylim([-2, 2])
#     plt.grid(True)
#     # 期望：基本为0，或者是负值（如果正在往下扎）
    
#     plt.tight_layout()
#     plt.savefig('action_validation_10hz.png')
#     print("校验图表已保存为 action_validation.png")
#     print("请查看图表：红色曲线(Delta X)应该主要在0以上，表示沿刀具前方移动。")
def validate_dataset(data):
    """
    可视化检验函数 (修改版)
    纵向绘制：Delta X, Delta Y, Delta Z, 以及 Current
    """
    print("正在生成校验图表...")
    
    # 1. 提取动作数据
    actions = np.array(data['action']) # Shape: (N, PRED_HORIZON, 6)
    # 取出未来第1步的动作 (Next Step Action)
    first_step_actions = actions[:, 0, :] 
    
    dx = first_step_actions[:, 0] * 1000 # 转为 mm
    dy = first_step_actions[:, 1] * 1000
    dz = first_step_actions[:, 2] * 1000
    
    # 2. 提取电流数据
    # data['obs_current'] shape: (N, OBS_HORIZON, 1)
    # 我们取每个样本序列的“最后一个值”，代表当前时刻 t 的电流
    # 乘以 MAX_CURRENT 还原为真实安培值，方便观察
    currents_norm = np.array(data['obs_current'])
    print(currents_norm)
    currents_amp = currents_norm[:, -1] * MAX_CURRENT
    
    # 3. 绘图 (4行1列)
    fig, axes = plt.subplots(4, 1, figsize=(12, 16), sharex=True)
    
    # 子图1: X轴 (进给方向)
    axes[0].plot(dx, label='Delta X (Feed)', color='#d62728', alpha=0.8) # 红色
    axes[0].set_title(f'1. Forward Feed (Tool Frame +X) - Target: >0 mm')
    axes[0].set_ylabel('Step (mm)')
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend(loc='upper right')
    
    # 子图2: Y轴 (侧向漂移)
    axes[1].plot(dy, label='Delta Y (Side)', color='#2ca02c', alpha=0.6) # 绿色
    axes[1].set_title('2. Side Drift (Tool Frame Y) - Target: ~0 mm')
    axes[1].set_ylabel('Step (mm)')
    axes[1].set_ylim([-2, 2]) # 限制视野，关注微小抖动
    axes[1].grid(True, linestyle='--', alpha=0.5)
    axes[1].legend(loc='upper right')
    
    # 子图3: Z轴 (切深/下压)
    axes[2].plot(dz, label='Delta Z (Depth)', color='#1f77b4', alpha=0.6) # 蓝色
    axes[2].set_title('3. Depth Adj (Tool Frame Z) - Target: <0 (Dig) or 0 (Hold)')
    axes[2].set_ylabel('Step (mm)')
    axes[2].set_ylim([-2, 2])
    axes[2].grid(True, linestyle='--', alpha=0.5)
    axes[2].legend(loc='upper right')

    # 子图4: 电流 (Current)
    axes[3].plot(currents_amp, label='Current', color='#ff7f0e', alpha=0.9) # 橙色
    axes[3].set_title('4. Cutting Current (Load)')
    axes[3].set_ylabel('Current (A)')
    axes[3].set_xlabel('Sample Index (Time)')
    axes[3].grid(True, linestyle='--', alpha=0.5)
    axes[3].legend(loc='upper right')
    
    # 在图表上标记 0 线，方便看正负
    for ax in axes[:3]:
        ax.axhline(0, color='black', linewidth=1, linestyle='-')

    plt.tight_layout()
    plt.savefig('action_validation.png')
    print("校验图表已保存为 action_validation.png")
    print("分析指南：")
    print("1. 对比图4(电流)和图1(进给)：电流高时，进给速度(Delta X)是否变慢？")
    print("2. 对比图4(电流)和图3(Z轴)：电流突变时，Z轴是否有调整？")

if __name__ == "__main__":
    main()