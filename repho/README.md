# Room03 · RePHO 四状态足部接触工作流

**只有原始视频时，请使用[原片到训练的自动流程](auto/RAW.md)。** 完成一次环境设置后，运行 `python -m repho.auto.raw /path/to/video.mp4`，自动估计米制相机与物体轨迹，生成参考动作，训练并检查连续物理回放。

这份代码对应两段手机视频的最终实验。001 是 304 帧的椅子举放，002 是 295 帧的软凳抬放。两者都使用 RePHO 的 52 刚体人体，正向 PPO 在 Isaac Gym / PhysX 中运行。Isaac Sim 读取导出的物理轨迹。两个实验的 SONIC 奖励权重均为零，训练无需 SONIC 模型。

**已有实验数据包时，先运行[离线复核](#离线复核)。** 公开分支提供代码、运行配置、补丁和测试。原片、人体及场景资产、实测观测、训练检查点和日志保留在本地。两个片段的几何、脚步时序和握点都经过单独设定。迁移到新视频需要重新估计这些输入。

## 代码入口

| 步骤 | 椅子 001 | 软凳 002 |
| --- | --- | --- |
| 相机与人体 | [固定场景坐标变换](chair001/anchors.py) | [GVHMR 导出](ottoman002/extract_pose.py) · [人体重建](ottoman002/human.py) · [门框配准](ottoman002/room.py) |
| 参考动作 | [足底目标与全身 IK](chair001/contacts.py) · [候选配置](chair001/cases.json) | [A 至 D 四份参考](ottoman002/build.py) · [物理资产](ottoman002/prepare.py) |
| 奖励与控制 | [四状态奖励](runtime/contact_reward.py) · [训练](chair001/train.py) · [PD](chair001/controller.py) | [四状态奖励](runtime/contact_reward.py) · [训练与连续回放](ottoman002/train.py) · [控制参数搜索](ottoman002/search.py) |
| 结果检查 | [接触评估](chair001/contact_eval.py) · [日志与运动学校验](chair001/audit_contact.py) | [打分汇总](ottoman002/collect.py) · [逐帧指标](ottoman002/audit.py) · [掩膜 IoU](ottoman002/observe.py) |
| 执行入口 | [workflow.sh](chair001/workflow.sh) | [workflow.sh](ottoman002/workflow.sh) |

### 方法与指标

以米为单位，世界坐标 Z 向上，四元数用 xyzw，视频帧从 0 开始。训练按 30 Hz，在原片前增加 18 步预热。每只脚独立标注四种状态。支撑期记录实际落点，限制整个支撑期的累计漂移。离地过渡保留前掌转动，同时限制近地拖动。摆动期跟踪踝部位置、速度与离地高度。落地期约束近地水平运动、触地时序和新的支撑点。环境重置时清掉前一回合的落点。

[ContactReward.apply](runtime/contact_reward.py) 将原奖励乘以 `exp(-0.09 * slip - penalty)`，并同步更新 PPO 的奖励缓存。代价包括场景位置、交互前相对姿态和双足分状态代价。PD 混合只调整关节控制目标。渲染和导出均读取连续仿真状态，不对输出轨迹锁脚或拼接。

评估时对同一角点取相邻两帧较高的高度，再找最低的一组角点。共同最低高度低于 15 mm 时，从距离该高度 8 mm 内的角点取最小水平位移，得到近地移动。若两帧同脚竖直合力均大于 50 N，另计为承重滑移。001 每脚使用踝、趾碰撞盒的 16 个角点，002 使用 8 个底部角点。该指标允许围绕脚趾或脚跟滚动，可能低估整只脚的移动。

## 离线复核

在仓库根目录运行。只需 Python、NumPy、SciPy 和 OpenCV。推荐单独创建环境，避免更改 Isaac Gym 的 NumPy 版本。

```bash
python -m pip install -r repho/requirements-offline.txt
python -m unittest discover -s repho/tests -v
python repho/verify.py --chair "/path/Room03-四状态步态-代码和数据.zip" --ottoman "/path/002-训练代码权重与轨迹.zip"
```

两个 ZIP 参数可单独使用。无 PyTorch 时测试会跳过奖励张量用例。复核程序在临时目录运行，001 检查两轮训练日志、参考动作、45 次正式回放和峰值事件。002 重算人体、场景对齐、四份训练参考、三轮参数及选中的连续仿真指标。该命令不启动 PPO。

要保留输出表，可以创建独立的运行目录。下列示例使用 Bash。Windows 下也可在各目录直接运行对应 Python 命令。

```bash
python repho/stage.py 001 runs/verify001 --archive "/path/Room03-四状态步态-代码和数据.zip"
python repho/stage.py 002 runs/verify002 --archive "/path/002-训练代码权重与轨迹.zip"
bash runs/verify001/workflow.sh audit
bash runs/verify002/workflow.sh audit
```

[stage.py](stage.py) 将所选片段、共享奖励、运行配置和渲染脚本放进**新目录**，仅从归档提取所需的数据和训练记录。归档中的代码不会替换本分支脚本，也不会提取策略权重。修改源码后请重新生成运行目录。001 输出 `four_means.csv`、`step_means.csv`、`peak_events.csv` 等，002 输出 `simulation_frames.csv` 和 `simulation_stats.json`。

## 重新训练

### RePHO 环境

在 Linux NVIDIA GPU 上按 [RePHO 上游项目](https://github.com/dingbang777/RePHO) 配置 Isaac Gym Preview 4、PyTorch、rl-games、SMPL-X、InterMimic 预训练权重和项目依赖。提前激活训练环境。首次在干净的上游检出目录应用[手机相机及最后一帧采集补丁](runtime/repho.patch)。本分支的 [PhysX 配置](runtime/phone_001_physx.yaml) 由运行脚本直接加载。上游代码的许可见 [LICENSE-RePHO](runtime/LICENSE-RePHO)。

```bash
export REPHO_CODE=/absolute/path/to/RePHO
git clone https://github.com/dingbang777/RePHO.git "$REPHO_CODE"
git -C "$REPHO_CODE" checkout 4fceb14a3eee197ba7abede1c940f384f5d38736
git -C "$REPHO_CODE" apply --check "$PWD/repho/runtime/repho.patch"
git -C "$REPHO_CODE" apply "$PWD/repho/runtime/repho.patch"
python repho/stage.py 001 runs/train001
python repho/stage.py 002 runs/train002
```

以下命令都从当前仓库根目录发起。路径变量请用绝对路径。脚本默认使用第一块可见 GPU，可设置 `CUDA_VISIBLE_DEVICES`。运行训练或加载 PyTorch 文件前，请确认输入来自可信来源。

### 002 · 从已校正的物体与相机观测开始

将以下输入放进 `runs/train002/`。可使用既有 002 归档的对应数值文件。开头的物体和相机轨迹来自该片段先前的标定。门框配准沿用 Room03 的 COLMAP 约束。

| 文件 | 约定 |
| --- | --- |
| `agent_track.npz` | `ref` 为 295×4×4 的软凳局部到 Gym 坐标变换，`dims` 为三轴尺寸，`K` 为 3×3 内参 |
| `render_camera.npz` | `world_from_camera` 为 295×4×4 的 OpenCV 相机到 Gym 坐标变换 |
| `body.xml` | RePHO 52 刚体 MJCF。脚踝与脚趾的索引为 3、4、7、8 |
| `002.mp4` 或缓存 | 原片分辨率 720×1280。已有 `pose.npz`、`timestamps.npy`、`door.npy` 时可跳过视频推理 |
| `pelvis.npy` 或环境变量 `SMPLX_NEUTRAL` | 骨盆偏移缓存，或指向已授权的 `SMPLX_NEUTRAL.npz` |
| `masks_small.npz` | 可选。键 `mask` 用于四分之一分辨率的投影 IoU 复核 |

如需从原片重跑人体估计，在 [GVHMR 的 RePHO 版本](https://github.com/dingbang777/GVHMR) 对应环境中设置 `GVHMR_CODE`，原实验本地快照为 `f0e40ec055b9cc900436cc358685bc0c48e64a76`。安装该项目所需模型后运行 `bash runs/train002/workflow.sh video`。随附的 [K.json](ottoman002/K.json) 仅适用于原 002 视频。

```bash
# 在可用 SciPy、OpenCV 的环境中重建参考
(cd runs/train002 && python geometry.py)
bash runs/train002/workflow.sh reference

# 在 RePHO / Isaac Gym 环境中生成输入、训练并搜索
bash runs/train002/workflow.sh prepare
bash runs/train002/workflow.sh train
bash runs/train002/workflow.sh search
bash runs/train002/workflow.sh audit
```

默认从 `$REPHO_CODE/checkpoints/smplx_teachers_new/student_new.pth` 开始，可用 `TEACHER` 指定第 53000 次更新的初始权重。A、B 两轮各更新 24 次，学习率依次为 1e-5 和 2e-6，512 个并行环境，每次 32 步。只复现进入最终策略的 53000 → 53024 → 53048 更新。使用已有 53048 权重时可跳过 train，并用 `POLICY_002` 设置权重绝对路径。

C、C 精调和 D 提前撤手三轮采用 1280、1152、1280 组参数，种子为 558、340、773。每轮运行完成后自动生成下一轮需要的参数表。搜索中心使用原实验选定的候选编号。最终按整条轨迹的综合得分取最低者，写入 `simulation_roll.npz`。原归档中第一名为 453。GPU 重跑时名次可能变化。软凳尺寸约 48.3 × 70.4 × 35.9 cm，质量按 5 kg 估计，采用刚体盒碰撞。

### 001 · 从上一轮 walkP 参考与检查点微调

在 `runs/train001/` 提供下列输入。四状态训练从上一轮步态模型继续，原四状态数据包只够离线复核，重新训练还需要先前的服务器输入和权重。

- 完整的 `walkP_input/`，包含 `phone_001_chair_measured/`、`layout.json`、`fit.json`、`ref_hoi.npz`、`hoi_data.pt` 和 `target.npy`。参考从 18 步预热开始，共 322 帧。
- 第 56056 次更新的三份同种子检查点，命名为 `walkP_42.pth`、`walkP_43.pth`、`walkP_44.pth`。
- `body.xml`、`chair_f2000.ply`、`smpl_q.npz`、`land.npy`、`chair_pixel_labels.json` 和 `room_observations.npz`。最后一项可用 `python anchors.py` 从同目录的 `reconstruction.npz`、`alignment.json` 和 `keypoint25.npz` 重建。相机和物体均在统一坐标系下变换。

```bash
(cd runs/train001 && python geometry.py)
bash runs/train001/workflow.sh reference
bash runs/train001/workflow.sh train
bash runs/train001/workflow.sh audit
```

F 和 M 分别对应 `lockF`、`lockM`。两个分支都从同一个种子的旧权重独立微调 32 次，学习率 2e-6。每组 3 个训练种子，每个策略正向回放 3 次。共五组，分别为 walkP 基线、F 旧权重、F 新权重、M 旧权重和 M 新权重。默认渲染 M 新权重种子 43 的第一次回放。

## 渲染与回放

在有 OpenGL 3.3 的工作站安装 `repho/requirements-render.txt`。设置 `ROOM03_ASSETS` 指向包含 `Room03_SAGE_7000.ply`、`SMPLX_MALE.npz`、`human.npz`（键 `betas`）、`skin_colors.npy` 和 001 米制 `chair.ply` 的目录。场景使用 Room03 原始相机与已配准的高斯点云。更换背景时须重新配准并使用新运行目录。

001 另设 `CHAIR_PAIRS` 指向 304 张 1440×1280 的“原片＋重建”双栏图，文件名为 `frame_0000.png` 至 `frame_0303.png`。002 需要将原片放回运行目录。用 `CJK_FONT` 设置中文字体路径。

```bash
bash runs/train001/workflow.sh render
bash runs/train002/workflow.sh render
```

如只需 USD，先在两个运行目录分别执行 `python render.py stepnew` 和 `python render.py body simulation` 生成蒙皮和位姿，可设置 `STILLS=1` 仅渲染少量画面。随后切换到能导入 `pxr` 和 NumPy 的 Python（原实验使用 OpenUSD 25.05）。`ROOM03_USD` 指向包含 `Classroom.usdc` 的资产目录，001 还需要同目录的 `simulation.usda`、`BlueChairMesh.usdc`、`Room03_SAGE_7000.usdz`。

```bash
bash runs/train001/workflow.sh usd
bash runs/train002/workflow.sh usd
```

导出后会逐帧读回相机矩阵、物体位姿和人体顶点，并写入 `usd_check.json`。001 打开 `Room03_Contact4_stepnew/Room03_Contact4.usdc`，002 打开 `Room03_002/Room03_002.usdc`。两个场景都按原片时间戳写时间码。

## 原实验的复核基准

| 指标 | 椅子 001，M 新权重 9 次平均 | 软凳 002，D 组第 453 号 |
| --- | --- | --- |
| 完整性 | 9/9 次完整举放 | 295 帧连续，离地 64 帧 |
| 走近最大承重滑移 | 2.75 cm | 0.87 cm |
| 交互阶段最大承重滑移 | 抓椅 1.89 cm，上举 5.07 cm | 2.56 cm |
| 退步最大承重滑移 | 8.79 cm | 5.96 cm |

两列采用不同的样本与评估窗口，不能用于跨片段排名。001 的上举阶段还有突滑，002 在第 256→257 帧右脚承重滑移，且软凳约提前 8 帧落地。结果来自片段内调参，不能据此推断跨场景的成功率。
