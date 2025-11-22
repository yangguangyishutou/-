
from cover import SmokeOcclusion
import numpy as np
import time
time1 = time.time()
# 实例化对象
occlusion = SmokeOcclusion()
time_step = 0.001
total_time = 20
times = np.arange(0, total_time, time_step)
release_time =0.4
detonation_time =0.8
#角度
θ = 178,16654 /180*np.pi

u_dir = np.array([np.cos(θ), np.sin(θ), 0]) / np.linalg.norm(np.array([np.cos(θ), np.sin(θ), 0]))

u_speed = 76.54968
# 计算遮蔽时刻
occlusion_times = []
for t in times:
    if occlusion.is_occluded(t, release_time, detonation_time, u_dir, u_speed):
        occlusion_times.append(t)
test_time=occlusion_times[0]
print(f"烟幕投放时刻: {release_time:.2f} s")
print(f"烟幕起爆时刻: {release_time+detonation_time:.2f} s")
print(f"有效遮蔽时长: {len(occlusion_times)*time_step:.4f} s")
print(f"遮蔽开始时刻: {occlusion_times[0]:.4f} s" if occlusion_times else "无遮蔽")
print(f"遮蔽结束时刻: {occlusion_times[-1]:.4f} s" if occlusion_times else "无遮蔽")
time2 = time.time()
print(f"运行时间: {time2-time1:.4f} s")