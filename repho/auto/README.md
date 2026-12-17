# 新视频的 RePHO 工作流

适用范围为一个人双手抬起一个近似长方体的刚体，原地举放或短距离搬运后放下。视频应包含物体在地面静止的开头和结尾，且只有一次明显离地。每次运行从观测推算帧数、身体朝向、握点、步数、落点、交互时序和每只脚的支撑状态。训练器和回放评估器读取同一份时间表。

**只有原始视频时，请使用[原片到训练的自动流程](RAW.md)。** 完成一次环境设置后，运行 `python -m repho.auto.raw /path/to/video.mp4`，自动估计米制相机与物体轨迹，生成参考动作，训练并检查连续物理回放。

以下说明介绍已具备观测数据的独立入口。已经有同格式观测时，直接换视频编号。缺少人体缓存时可从视频提取 MediaPipe 人体关键点。缺少米制轨迹时可在项目配置中接入已有的跟踪程序。远程 Agent 只做参数调整，未参与相机标定或视频理解。

推拉、多人交接、连续多次搬运、单手操作、不规则椅架等场景需要相应的接触模型。要复现原来的椅子 001 或软凳 002 实验，请使用[原实验入口](../README.md)。本入口使用 MediaPipe 观测、全身逆运动学和盒形近似，生成的参考动作会与原实验不同。

## 配置一次

从仓库根目录运行，建议在 Python 3.10 或更高版本准备观测。先安装离线依赖。使用 DSH 读取 DeepSeek 凭据时需要 PyYAML，直接使用环境变量时无需此包。

```bash
python -m pip install -r repho/requirements-offline.txt
python -m pip install PyYAML
```

将 [project.example.json](project.example.json) 复制为 `private/repho.local.json`，把各路径改为自己的数据位置。相对路径从配置文件所在目录解析。每段视频需要同名观测目录。以下示例中的 003 可替换为其他编号。

```text
videos/003.mp4
observations/003/agent_track.npz
observations/003/image_hands.npz
observations/003/render_camera.npz
private/intermimic_humanoid.xml
private/repho.local.json
```

- `body` 指向与 RePHO 一致的 52 刚体 MJCF。必须使用相同的关节顺序、静止姿态和踝趾碰撞盒。
- `mass_kg` 是物体质量。默认值 5 kg 是软凳的估值。不同物体可以用 `--mass` 覆盖。
- `pose_model` 指向本地 MediaPipe Pose Landmarker 的 `.task` 模型。已有 `image_hands.npz` 时可省略，否则先安装 `mediapipe` 并配置模型。程序将新的人体观测缓存到对应目录。
- 可选的 `frontend` 是本机可信程序的参数数组，如 `["python", "/opt/tracker/export.py"]`。缺少 `agent_track.npz` 时，程序在参数末尾追加 `--video <视频绝对路径> --output <观测目录绝对路径>` 并执行一次。此适配器由本地跟踪项目提供，需按下表写入观测。请检查所接程序自己的数据传输行为。

## 生成参考动作

默认离线运行。可以直接传视频路径，用 `--body` 和 `--observations` 替代配置文件。每次运行使用空的输出目录，保留之前生成的训练数据。

```bash
python -m repho.auto 003 --config private/repho.local.json
python -m repho.auto videos/003.mp4 --observations observations/003 --body private/intermimic_humanoid.xml --out runs/manual-path
```

如果只保留了带时间戳或帧率的跟踪缓存，请传编号并省略配置里的 `video_root`。使用视频原始时钟时建议保留 MP4，尤其是可变帧率素材。

### 使用 DeepSeek 官方接口

每次显式指定 `--agent deepseek` 时，只有本地基准动作通过检查后才会发起至多一次收费请求。程序默认从进程环境变量 `DEEPSEEK_API_KEY` 读取密钥。加上 `--use-dsh-key` 后改读本机 DSH 配置。请勿把密钥放入 JSON、脚本或 Git。以下命令任选一种。

```bash
python -m repho.auto 003 --config private/repho.local.json --agent deepseek --out runs/tuned
python -m repho.auto 003 --config private/repho.local.json --agent deepseek --use-dsh-key --out runs/tuned
```

[客户端](agent.py) 通过 [DeepSeek 官方 Chat Completions 接口](https://api-docs.deepseek.com/) 调用 `deepseek-flash`，要求[返回 JSON](https://api-docs.deepseek.com/guides/json_mode)。请求正文只含固定任务说明、物体尺寸、步骤与时间、相对运动量、最多 28 个时刻的数值摘要、初始参数和运动学统计。无媒体内容、绝对水平位置、文件路径、视频编号或用户自定义文本。禁止重定向和自动重试。

模型可调整握点、手腕间距、俯身幅度、抓放帧、脚步参数和四项 PD 混合系数。[本地验证](plan.py) 限制数值、字段和步态，禁止双脚同时摆动。[求解器](reference.py) 再次生成完整动作，检查足底漂移、踝部定位、手腕可达性、关节位置穿入和相邻帧变化。若姿态建议未通过比较，只保留独立且符合范围的控制增益。增益对物理表现的影响需通过回放确认。

`agent.json` 记录调用状态、输入指纹、有效建议和成功请求的 token 计数。状态包括 `offline`、`accepted`、`unchanged`、`gains_only`、`invalid`、`unavailable` 和 `rejected`。API 超时、无密钥及非法响应都回退到本地方案。基准本身未通过时会停止并写出 `failed_checks.json`。同一份输入可用下列命令离线重放建议。输入指纹变化时会拒绝重放。

```bash
python -m repho.auto 003 --config private/repho.local.json --replay runs/tuned/agent.json --out runs/replay
```

## 输入约定

所有数组采用标准数值类型，禁用 pickle。N 是视频源帧数。坐标以米为单位，世界系 Z 向上，地面为 z=0。相机为 OpenCV 轴约定。刚体变换按列向量左乘。请保证各通道同帧、时间单调、相机内参与关键点图像的像素坐标相符。

| 文件 | 字段及形状 | 含义 |
| --- | --- | --- |
| agent_track.npz | ref [N,4,4]，dims [3] | 以中心为原点的物体到世界变换，局部 xyz 方向完整边长 |
| agent_track.npz | K [3,3]，world_from_camera [N,4,4] | 内参和相机到世界变换 |
| agent_track.npz | timestamps [N] 或 fps 标量 | 无视频时的时钟，时间戳以秒为单位 |
| render_camera.npz | world_from_camera [N,4,4] | 可选的优化相机轨迹，优先于上面的同名字段 |
| image_hands.npz | body_uv_px [N,33,2]，body_local_m [N,33,3]，body_visibility [N,33] | MediaPipe 33 关键点像素位置、相机轴向人体相对位置和置信度 |

输入中已有的人工阶段标签不会参与计算。平移按时间插值，旋转使用球面插值。输出以 30 Hz 采样，帧号从 0 开始，区间右端不包含在内。物体底面离地超过 3 cm 并持续至少 5 帧用于识别举放。遮挡处依赖轨迹和人体约束推断，步数与握点均为估计。

## 查看结果和训练

输出目录内的 `report.json` 提供源帧、动作帧、抓取、离地、落地、松手的时刻、遮挡时段和检查结果。`plan.json` 是最终参数，`states.npz` 保存四状态接触计划和轨迹，`target.npy` 包含前置 18 帧预热。支撑、卸载、摆动和落地分别记为 0、1、2、3。运动学指标只能判断参考动作是否满足指定几何约束。

安装 PyTorch 后，可在命令里加 `--pack`，也可以在输出目录执行 `python pack.py` 生成 `intermimic.pt`、MJCF、OBJ 和 URDF。训练前先按[上游环境与补丁说明](../README.md#重新训练)准备 Linux、Isaac Gym Preview 4、教师权重和 `REPHO_CODE`。将生成的整个任务目录放在训练机上，切换至该目录。

```bash
export REPHO_CODE=/absolute/path/to/patched/RePHO
bash workflow.sh run
```

`run` 打包数据，执行两轮各 24 次 PPO 更新，再搜索控制参数。可分开执行 `prepare`、`train`、`search`。设置 `TEACHER` 可指定第 53000 次更新的教师权重。单独搜索可用 `POLICY` 指定策略权重，`POP` 默认为 128。重复训练或搜索请使用新的任务目录。

[回放评分](rank.py) 从头到尾记录每个候选轨迹，不拼接或锁脚。首轮的第一个候选使用选定的增益，其他候选在其附近搜索。首轮失败时自动扩展到分阶段增益。验收通过后若单步承重滑移超过 4 厘米且仍有轮次预算，会再搜索一轮，并从全部合格轨迹中选取综合代价最低的一条。检查举起次数、峰值、时序、最终位置和根节点误差，再按轨迹偏差、承重滑移和单次支撑期漂移排序。请查看 `search/result.json` 及 `search/metrics.npz`。通过筛选只表示满足上述基本运动要求，仍要检查滑移。全员失败时仅保留 `failed_roll.npz` 供诊断，程序返回 3。

使用带 `pxr`、NumPy 和 SciPy 的解释器运行 `python export_usd.py --reference` 可先查看 `reference.usdc`。有合格的连续仿真轨迹后，运行 `python export_usd.py` 导出 `physics.usdc`。两者均为 MJCF 几何和盒形物体的简化展示，相机使用中心主点近似。

## 测试

```bash
python -m unittest discover -s repho/tests -v
```

测试使用合成数据和模拟 API，不产生费用。安装 PyTorch 后也会执行奖励与重置测试。
