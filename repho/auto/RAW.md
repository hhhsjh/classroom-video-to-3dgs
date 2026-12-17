# 从一段原片生成米制轨迹并训练

适用于一个人双手举起、搬运并放下近似长方体的刚性物体。拍摄时保留起止静止段，画面中应有可见地面、人体和足够多的静态背景纹理。原片不需要附带提示点、人工角点、抓放时刻、相机内参或已有轨迹。

[查看 003 从原片到物理回放的实测结果](VALIDATION.md)，包括训练规模、轨迹误差、滑步和实际通过数量。

## 每段视频的命令

从仓库根目录运行，沿用一次配置好的本地环境和 SSH 连接。

```bash
python -m repho.auto.raw /path/to/video.mp4
```

默认在配置的输出目录下新建以视频文件名命名的任务。可用 `--out` 指定空目录。`--until tracking` 只生成轨迹，`--until reference` 生成到参考动作。使用同一原片、输出目录和 `--resume` 可继续后续阶段或接回运行中的服务器进程。输出目录的 `run.json` 记录输入 SHA-256、远程任务目录和已完成阶段。不同素材或重新实验请用新目录。任务保留原始视频和中间文件，便于核查。

## 一次性配置

1. 本机安装 `repho/requirements-offline.txt` 中的包、`mediapipe` 和 `imageio-ffmpeg`，准备 MediaPipe Pose Landmarker 的 `.task` 文件、RePHO 52 刚体 MJCF。使用 DSH 时还需要 PyYAML。
2. 训练服务器按[原环境与补丁步骤](../README.md#重新训练)准备 Isaac Gym、PyTorch、RePHO 教师权重和打过补丁的源码。视觉环境使用 RoboSkills 仓库的 `.venv/bin/python`，需要已在同一账号和 uv 缓存中运行过 MoGe-3、GeoCalib 和 SAM 3。推理脚本以离线模式加载模型。服务器需要 NVIDIA GPU、OpenSSH、Bash、uv、sha256sum。请确保有权在目标服务器处理原视频。
3. 将 [raw.example.json](raw.example.json) 复制为 `private/repho-raw.local.json`。根据实际位置填写服务器和环境路径。远程路径使用绝对路径，本机相对路径从配置文件所在目录解析。默认使用系统 OpenSSH 的非交互登录。Windows 可加 `"wsl": "Ubuntu-22.04"` 和 `"control_path": "/tmp/your-ssh.sock"` 复用 WSL 的 SSH ControlMaster 会话。本机需将视频所在盘挂载到 WSL 的 `/mnt`。
4. 可选地将 `agent` 改为 `deepseek`，从本机环境变量读取密钥。使用本机 DSH 时再设置 `use_dsh_key` 为 true。每个新任务的参考动作阶段最多发起一次收费请求，见[发送范围和回退机制](README.md#使用-deepseek-官方接口)。`--offline` 跳过调参 API，仍会用到用户的 GPU 服务器。`--replay` 仅允许同一观测的历史建议。
5. `mass_kg` 是同类物体共用的物理假设，初始为 5 kg，视频无法辨识真实质量。请按需要调整。`population` 是初始物理搜索的候选数。`preview` 为 false 时只输出数据和报告。

## 数据如何生成

- [本地入口](raw.py) 逐帧读取 PTS 和人体关键点，通过 SSH 将原片、人体观测和推理程序交给指定服务器，校验视频 SHA-256。DeepSeek 密钥仅在本地读取。
- [视觉推理](perceive.py) 用 MoGe-3 估计米制深度和内参，用 GeoCalib 估计重力。SAM 3 对可搬运物体候选词进行多时刻检测，按持续性、手腕距离、移动量和置信度排序。追踪使用掩膜连续性，排除人物和目标区域后求相机运动。默认每 3 帧测量一次目标轮廓。
- [几何求解](metric.py) 从首帧背景深度和重力估计地面。使用 SIFT、PnP 和跨帧位姿图优化恢复相机轨迹，通过深度点和投影轮廓拟合共享尺寸的刚体盒。算法按离地高度推断举放时刻，对静止段进行地面约束。若起止直立帧中有足够多的可靠脚踝观测，用独立人体姿态的脚底高度小幅校正尺度。每次校正都会记录倍率和样本数。
- 坐标系以起始物体中心的地面投影为原点，Z 向上。相机使用 OpenCV 约定，两个变换均从局部坐标映射到世界坐标。CSV 的旋转是 xyzw 四元数，位移以米计。
- 后续阶段沿用[参考动作与训练工作流](README.md)。在服务器运行两轮各 24 次 PPO 更新，并做完整连续回放。首轮没有通过时，程序按抓取、负重和松手等阶段独立搜索控制增益，再从完整回放中选择稳定的候选继续优化。`recovery_rounds` 默认最多追加 5 轮，设为 0 可关闭。`recovery_pop` 默认限制每轮最多 1024 个并行环境，可按显存下调。选择过程使用实际刚体轨迹和仿真接触力，无拼接、锁脚或人工替换轨迹。检查失败会保留诊断并返回退出码 3。

## 主要输出

| 文件 | 说明 |
| --- | --- |
| trajectories.csv | 原片各帧的时间、物体和相机位姿 |
| observations/agent_track.npz | 物体和相机变换矩阵、内参、尺寸与时间戳 |
| observations/tracking.json | 目标类别、尺度校正、背景重投影误差、轮廓重叠率 |
| trial/report.json、trial/plan.json、trial/agent.json | 时间映射、遮挡区间、执行参数和 Agent 回执 |
| trial/policy_53048.pth | 训练后权重，下载后验证 SHA-256 |
| trial/search_history.json | 各轮的候选数、验收状态和最终选择 |
| trial/search/metrics.npz | 物理候选逐帧诊断 |
| physics.json、physics.csv | 最佳候选是否通过、轨迹误差、离地高度、足部负载和滑移 |
| review.mp4 | 原片投影、参考和物理回放的同步对比，失败时明确标记 |

单目深度与人体尺度都带有误差。轮廓重叠率衡量投影与分割的一致性，不能证明绝对尺寸准确。物体严重遮挡、背景纹理过少、物体非刚性、剪辑跳帧和多人交互可能导致失败。需要精确绝对测量时应使用独立标尺或标定数据验证。
