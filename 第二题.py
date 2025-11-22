import numpy as np
import pygad
from scipy.stats import qmc
from cover2 import SmokeOcclusion
import warnings
warnings.filterwarnings('ignore', message='The percentage of genes to mutate')  # 精准过滤该警告

# -------------------------- 初始化与核心函数 --------------------------
smoke_occlusion = SmokeOcclusion()
TIME_STEP = 0.1

def calculate_teff(theta, vd, td, tb, TIME_STEP=0.1):
    """计算有效遮蔽时间Teff"""
    theta_rad = np.radians(theta)
    u_dir = np.array([np.cos(theta_rad), np.sin(theta_rad), 0])
    u_speed = vd

    release_time = tb
    detonation_time = td
    start_time = release_time + detonation_time
    end_time = start_time + smoke_occlusion.smoke_valid_time

    time_points = np.arange(start_time, end_time, TIME_STEP)
    if len(time_points) == 0:
        return 0.0

    occlusion_duration = 0.0
    for t in time_points:
        if smoke_occlusion.is_occluded(t, release_time, detonation_time, u_dir, u_speed):
            occlusion_duration += TIME_STEP
    return occlusion_duration


# -------------------------- 第一轮LHS：确定方向角θ的合理范围 --------------------------
print("===== 第一轮LHS：确定θ的合理范围，td和tb的范围 =====")
# 第一轮参数范围（θ范围宽，其他参数范围宽但不作为重点）
round1_bounds = [
    (0, 360),    # θ：重点探索，0-360°全范围
    (70, 140),   # vd：暂时宽范围
    (0, 2),      # td：暂时宽范围
    (0, 2)       # tb：暂时宽范围
]
round1_lb, round1_ub = zip(*round1_bounds)

# 第一轮LHS采样（侧重θ，采样点数增加）
n_round1 = 10000  # 更多样本确保更精确的结果
sampler_round1 = qmc.LatinHypercube(d=4, seed=42)
round1_samples = sampler_round1.random(n=n_round1)
round1_samples_scaled = qmc.scale(round1_samples, round1_lb, round1_ub)

# 筛选θ的有效解（遮蔽时间>0）
round1_feasible = []
for sample in round1_samples_scaled:
    theta, vd, td, tb = sample
    teff = calculate_teff(theta, vd, td, tb)
    if teff > 0:
        round1_feasible.append((theta, td, tb, teff))  # 重点记录θ和对应的遮蔽时间

if not round1_feasible:
    print("第一轮未找到有效θ，需扩大参数范围")
    exit()

round1_feasible_sorted = sorted(round1_feasible, key=lambda x: -x[3])

best_theta_1 = round1_feasible_sorted[0][0]
best_theta_2 = round1_feasible_sorted[1][0]

theta_min = (min(best_theta_1, best_theta_2) - 0.5) % 360  # 确保在0到360之间
theta_max = (max(best_theta_1, best_theta_2) + 0.5) % 360  # 确保在0到360之间

best_td_1 = round1_feasible_sorted[0][1]
best_td_2 = round1_feasible_sorted[1][1]
best_tb_1 = round1_feasible_sorted[0][2]
best_tb_2 = round1_feasible_sorted[1][2]

td_min = max(0, min(best_td_1, best_td_2) - 0.1)
td_max = min(2, max(best_td_1, best_td_2) + 0.1)
tb_min = max(0, min(best_tb_1, best_tb_2) - 0.1)
tb_max = min(2, max(best_tb_1, best_tb_2) + 0.1)

print(f"第一轮θ范围：[{theta_min:.2f}, {theta_max:.2f}]°")
print(f"第一轮td范围：[{td_min:.2f}, {td_max:.2f}]")
print(f"第一轮tb范围：[{tb_min:.2f}, {tb_max:.2f}]")


# -------------------------- 第二轮LHS：在θ小范围内探索所有参数 --------------------------
print("\n===== 第二轮LHS：确定vd的精确值（基于小范围的θ，td和tb） =====")
round2_bounds = [
    (theta_min, theta_max),
    (70, 140),  # vd：实际范围（70-140）
    (td_min, td_max),
    (tb_min, tb_max)
]
round2_lb, round2_ub = zip(*round2_bounds)

# 关键：对vd进行加权缩放，扩大其虚拟范围（让LHS分配更多样本）
vd_weight = 10.0 # vd的采样密度是其他参数的10倍（可调整）
vd_real_low, vd_real_high = round2_bounds[1]
vd_virtual_high = vd_real_low + (vd_real_high - vd_real_low) * vd_weight  # 虚拟上限=70+(140-70)*2=210

# 生成LHS样本
n_round2 = 100 # 总样本数
sampler_round2 = qmc.LatinHypercube(d=4, seed=43)
round2_samples = sampler_round2.random(n=n_round2)  # 生成[0,1)范围内的样本

# 手动映射样本到实际范围（vd单独用虚拟范围映射，再截断到实际范围）
round2_samples_scaled = []
for sample in round2_samples:
    # 解析4个参数的样本值（[0,1)范围）
    theta_norm, vd_norm, td_norm, tb_norm = sample

    # 映射θ（正常范围）
    theta = theta_min + theta_norm * (theta_max - theta_min)

    # 映射vd（先映射到虚拟范围，再截断到实际范围70-140）
    vd = vd_real_low + vd_norm * (vd_virtual_high - vd_real_low)  # 虚拟范围映射
    vd = np.clip(vd, vd_real_low, vd_real_high)  # 确保不超出实际范围

    # 映射td和tb（正常范围）
    td = td_min + td_norm * (td_max - td_min)
    tb = tb_min + tb_norm * (tb_max - tb_min)

    round2_samples_scaled.append([theta, vd, td, tb])

round2_samples_scaled = np.array(round2_samples_scaled)

# 筛选所有参数的可行解
round2_feasible = []
for sample in round2_samples_scaled:
    theta, vd, td, tb = sample
    teff = calculate_teff(theta, vd, td, tb, TIME_STEP=0.01)
    if teff > 0:
        round2_feasible.append((sample, teff))

if not round2_feasible:
    print("第二轮未找到可行解，需调整θ范围")
    exit()

# 排序并提取优质解
round2_sorted = sorted(round2_feasible, key=lambda x: -x[1])
round2_params = np.array([s[0] for s in round2_sorted])
round2_teff = np.array([s[1] for s in round2_sorted])
print(f"第二轮找到 {len(round2_params)} 个可行解，最优遮蔽时间：{round2_teff[0]:.4f}秒")
print(f"最优解：θ={round2_params[0][0]:.4f}°，vd={round2_params[0][1]:.4f}，td={round2_params[0][2]:.4f}s，tb={round2_params[0][3]:.4f}s")

#保存结果
np.savetxt("round2_params.txt", round2_params)
np.savetxt("round2_teff.txt", round2_teff)

#导入结果
round2_params = np.loadtxt("round2_params.txt")
round2_teff = np.loadtxt("round2_teff.txt")

# -------------------------- GA优化：基于第二轮结果（完整优化版） --------------------------
print("\n===== GA优化：最终精细化 =====")

round2_params_feasible = round2_params[:5]
ga_min = np.min(round2_params_feasible, axis=0)
ga_max = np.max(round2_params_feasible, axis=0)
expand_ratio_1 = 0.05  # 扩展5%增加搜索空间
expand_ratio_2 = 0.02

for i in range(4):
    param_range = ga_max[i] - ga_min[i]
    pre_param_range = [360,70,2,2]
    # 扩展
    ga_min[i] = ga_min[i] - max(expand_ratio_1 * param_range,pre_param_range[i]*expand_ratio_2),ga_min[i]
    ga_max[i] = ga_max[i] + max(expand_ratio_1 * param_range,pre_param_range[i]*expand_ratio_2)
    # 按参数类型约束
    if i == 0:  # theta：0-360°
        ga_min[i] = max(0.0, ga_min[i])
        ga_max[i] = min(360.0, ga_max[i])
    elif i == 1:  # vd：70-140
        ga_min[i] = max(70.0, ga_min[i])
        ga_max[i] = min(140.0, ga_max[i])
    elif i in [2, 3]:  # td、tb：≥0且≤2
        ga_min[i] = max(0.0, ga_min[i])
        ga_max[i] = min(2.0, ga_max[i])

# 2. 初始化种群（保证多样性）
pop_size = 50  # 种群大小
initial_pop = round2_params_feasible

# 补充随机解
if len(initial_pop) < pop_size:
    n_random = pop_size - len(initial_pop)
    random_sols = []
    for _ in range(n_random):
        theta = np.random.uniform(ga_min[0], ga_max[0])
        vd = np.random.uniform(ga_min[1], ga_max[1])
        td = np.random.uniform(ga_min[2], ga_max[2])
        tb = np.random.uniform(ga_min[3], ga_max[3])
        random_sols.append([theta, vd, td, tb])
    initial_pop = np.vstack([initial_pop, np.array(random_sols)])


# 3. 核心函数定义
# 适应度函数（惩罚无效解）
def fitness_func(ga, sol, idx):
    teff = calculate_teff(*sol, TIME_STEP=0.001)
    return teff if teff > 0 else -1e6  # 无效解赋予极低适应度


# 自适应高斯变异（后期降低扰动）
def adaptive_mutation(offspring, ga):
    # 变异概率：随代数衰减（初始5%，最后1代1%）
    mutation_prob = 0.05 - (ga.generations_completed / ga.num_generations) * 0.04
    mutation_prob = max(0.01, mutation_prob)
    for i in range(len(offspring)):
        for gene_idx in range(4):
            if np.random.random() < mutation_prob:
                low = ga.gene_space[gene_idx]["low"]
                high = ga.gene_space[gene_idx]["high"]
                gene_range = high - low
                # 扰动幅度：随代数衰减（初始5%范围，最后1代1%）
                perturb_scale = 0.05 - (ga.generations_completed / ga.num_generations) * 0.04
                perturb_scale = max(0.01, perturb_scale)
                # 高斯扰动（围绕当前值）
                perturb = np.random.normal(0, gene_range * perturb_scale)
                offspring[i][gene_idx] = np.clip(offspring[i][gene_idx] + perturb, low, high)
    return offspring


# 收敛判断
best_fitness_history = []

best_fitness_history = []
def on_generation(ga):
    current_best = ga.best_solution()[1]
    best_fitness_history.append(current_best)



print(f"GA搜索范围：")
print(f"theta：[{ga_min[0]:.2f}, {ga_max[0]:.2f}]°")
print(f"vd：[{ga_min[1]:.2f}, {ga_max[1]:.2f}]")
print(f"td：[{ga_min[2]:.2f}, {ga_max[2]:.2f}]s")
print(f"tb：[{ga_min[3]:.2f}, {ga_max[3]:.2f}]s")


# 4. 初始化并运行GA
ga_instance = pygad.GA(
    fitness_func=fitness_func,
    num_generations=50,  # 最大迭代次数
    num_parents_mating=40,  # 每代交配父代数量
    sol_per_pop=pop_size,  # 种群大小
    num_genes=4,  # 参数个数（theta, vd, td, tb）
    gene_space=[
        {"low": ga_min[0], "high": ga_max[0]},  # theta
        {"low": ga_min[1], "high": ga_max[1]},  # vd
        {"low": ga_min[2], "high": ga_max[2]},  # td
        {"low": ga_min[3], "high": ga_max[3]}  # tb
    ],
    crossover_type="two_points",  # 两点交叉（保留参数关联性）
    mutation_type=adaptive_mutation,  # 自适应变异
    keep_parents=2,  # 精英保留：每代保留2个最优父代
    initial_population=initial_pop,  # 初始种群（LHS优质解+随机解）
    on_generation=on_generation,  # 每代回调（收敛判断）
    stop_criteria=["saturate_5"],#收敛条件：5代不变
    random_seed=44  # 固定种子，结果可复现
)

ga_instance.run()
# 5. 结果解析与输出
best_solution, best_fitness, _ = ga_instance.best_solution()
best_theta, best_vd, best_td, best_tb = best_solution

# 验证最优解有效性
final_teff = calculate_teff(best_theta, best_vd, best_td, best_tb, TIME_STEP=0.01)
if final_teff <= 0:
    print("\n警告：最优解验证无效，重新筛选前5名优质解")
    # 筛选所有有效解并重新排序
    all_solutions = ga_instance.population
    all_fitness = [fitness_func(ga_instance, sol, i) for i, sol in enumerate(all_solutions)]
    valid_idx = [i for i, fit in enumerate(all_fitness) if fit > 0]
    if not valid_idx:
        print("无有效解，建议调整LHS范围或GA参数")
    else:
        valid_sols = all_solutions[valid_idx]
        valid_fits = np.array(all_fitness)[valid_idx]
        best_idx = np.argmax(valid_fits)
        best_solution = valid_sols[best_idx]
        best_fitness = valid_fits[best_idx]
        best_theta, best_vd, best_td, best_tb = best_solution
        final_teff = best_fitness

# -------------------------- 最终结果输出 --------------------------
print("\n===== 最终优化结果 =====")
print(f"最优参数组合：")
print(f"  方向角θ：{best_theta:.4f}°（搜索范围[{ga_min[0]:.2f}, {ga_max[0]:.2f}]°）")
print(f"  风速vd：{best_vd:.4f}（搜索范围[{ga_min[1]:.2f}, {ga_max[1]:.2f}]）")
print(f"  爆轰延迟td：{best_td:.4f}s（搜索范围[{ga_min[2]:.2f}, {ga_max[2]:.2f}]s）")
print(f"  释放延迟tb：{best_tb:.4f}s（搜索范围[{ga_min[3]:.2f}, {ga_max[3]:.2f}]s）")
print(f"最长有效遮蔽时间：{final_teff:.4f}秒")

# 输出前5名优质解（观察参数分布）
all_solutions = ga_instance.population
all_fitness = [fitness_func(ga_instance, sol, i) for i, sol in enumerate(all_solutions)]
valid_idx = [i for i, fit in enumerate(all_fitness) if fit > 0]
if valid_idx:
    valid_sols = all_solutions[valid_idx]
    valid_fits = np.array(all_fitness)[valid_idx]
    top5_idx = np.argsort(-valid_fits)[:5]
    print("\n前5名优质解：")
    for rank, idx in enumerate(top5_idx, 1):
        theta, vd, td, tb = valid_sols[idx]
        teff = valid_fits[idx]
        print(f"  第{rank}名：θ={theta:.4f}°，vd={vd:.4f}，td={td:.4f}s，tb={tb:.4f}s，遮蔽时间={teff:.4f}s")
else:
    print("\n未找到有效优质解")
#保存结果
with open("final_result_2.txt", "w") as f:
    f.write(f"最优参数组合：\n")
    f.write(f"  方向角θ：{best_theta:.4f}°（搜索范围[{ga_min[0]:.2f}, {ga_max[0]:.2f}]°）\n")
    f.write(f"  风速vd：{best_vd:.4f}（搜索范围[{ga_min[1]:.2f}, {ga_max[1]:.2f}]）\n")
    f.write(f"  爆轰延迟td：{best_td:.4f}s（搜索范围[{ga_min[2]:.2f}, {ga_max[2]:.2f}]s）\n")
    f.write(f"  释放延迟tb：{best_tb:.4f}s（搜索范围[{ga_min[3]:.2f}, {ga_max[3]:.2f}]s）\n")
    f.write(f"最长有效遮蔽时间：{final_teff:.4f}秒\n")
    f.write("\n前5名优质解：\n")
    for rank, idx in enumerate(top5_idx, 1):
        theta, vd, td, tb = valid_sols[idx]
        teff = valid_fits[idx]
        f.write(f"  第{rank}名：θ={theta:.4f}°，vd={vd:.4f}，td={td:.4f}s，tb={tb:.4f}s，遮蔽时间={teff:.4f}s\n")
