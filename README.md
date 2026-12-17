# 教室视频 → Blender → 3D Gaussian Splatting

**只有原始视频时，请使用[原片到训练的自动流程](repho/auto/RAW.md)。** 完成一次环境设置后，运行 `python -m repho.auto.raw /path/to/video.mp4`，自动估计米制相机与物体轨迹，生成参考动作，训练并检查连续物理回放。

本分支还提供 [RePHO 人物与物体交互工作流](repho/README.md)。包含 Room03 椅子 001、软凳 002 的参考动作优化、四状态足部奖励、PPO 微调、物理回放评估和 Isaac Sim 导出。[直接查看奖励代码](repho/runtime/contact_reward.py)

给定一段移动手机拍摄的教室视频、一份实测尺寸和一个可读图的模型 API Key，从零恢复相机和稀疏点云，建立以米为单位、可编辑的 Blender 教室，再训练能在 SuperSplat 打开的 3DGS。相机恢复在本机执行。建模模型可以使用 DeepSeek 或兼容 Chat Completions 的多模态端点。训练可在本机 NVIDIA GPU 或通过 SSH 连接的 Linux GPU 上执行。

![同一次视频重建的三个 Blender 新视角](examples/pilot/mesh.jpg)

## 工作原理

| 阶段 | 做什么 | 可以检查的文件（均在输出目录内） |
| --- | --- | --- |
| `sfm` | 分时间窗挑较清晰的帧，用 SIFT、顺序匹配、回环候选和增量 SfM 求共享内参、位姿与点云。选择注册相机最多的连通模型。 | `photos/`、`frames.json`、`sparse/0/`、`sfm.json` |
| `metric` | 按相机位置与朝向选择代表帧。视觉模型圈出地板与桌面，标出可辨的地砖边和墙上设施。用多视图三角化轨迹拟合地面，通过桌高或地砖边长恢复比例，估计正交墙轴。 | `landmarks.json`、`metric.json`、`poses.json`、`cloud.npz` |
| `design` | 把照片、已标定的机位和稀疏点云的分层俯视图交给模型。它以 JSON 描述房间、墙上设施、家具零件、排数和实例位置。 | `scene.json`、`design_raw_*.json` |
| `mesh` | 从空场景生成建筑、开口、桌椅和可复用部件。按实测值缩放，检查落地、越界和实例间三角面相交，重开文件验证渲染深度。 | `classroom.blend`、`classroom_mesh.ply`、`renders/`、`depth/`、`geometry.json`、`saved_check.json` |
| `dataset` | 从全景、桌边、椅边、低位和高位采样，渲染 RGB 并导出准确相机与射线命中点。每八个视角留一个测试，其余用于着色和初始化高斯。 | `dataset/images/`、`dataset/sparse/0/`、`dataset/views.json`、`dataset/dataset_check.json` |
| `train` | 用 gsplat 训练，保留米制世界坐标，评估留出视角，导出带颜色、透明度、尺度和旋转的高斯。 | `training/classroom_3dgs.ply`、`training/training.json`、`training/validation_*.png` |

这条路径使用 mesh 多视角监督和表面采样初始化，是受 SAGE 启发的实现。3DGS 的外观目标是 Blender 场景。模型猜错的家具位置、被遮挡的椅子和简化材质也会出现在高斯中。以下结果分别评估相机、实拍几何、渲染深度和合成视角拟合。

## 首次安装

前处理测试环境为 Windows、Python 3.13 和 Blender 4.2.14 LTS。训练端使用 Linux、gsplat v1.5.3、CUDA 12.1 和 PyTorch 2.4.1。在新环境中先安装 Git、Python 与 Blender，再创建独立的前处理环境。

```sh
git clone https://github.com/hhhsjh/classroom-video-to-3dgs.git
cd classroom-video-to-3dgs
python -m venv .venv
# PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS 使用 source .venv/bin/activate
python -m pip install -r requirements.txt
```

让 `blender` 在 PATH 中可用，或设置环境变量 `BLENDER_EXE` 为 Blender 可执行文件的完整路径。Blender 自带的 Python 用于运行 `blender/` 中的脚本。

GPU 端单独建环境，按显卡驱动安装支持 CUDA 的 PyTorch、对应 CUDA 工具链和编译工具，再安装固定版本 gsplat 及其示例依赖。前处理使用新版 pycolmap；训练参数解析使用上游示例固定的 `SceneManager` 版本，两者分别安装到各自的环境。首次运行还可能需要联网获取视觉评估权重。[gsplat 安装说明](https://docs.gsplat.studio/main/INSTALL.html) · [v1.5.3 示例依赖](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/requirements.txt)

```sh
git clone --recursive --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git
cd gsplat
python -m pip install --no-build-isolation .
python -m pip install --no-build-isolation -r examples/requirements.txt
python -c "import torch; from pycolmap import SceneManager; assert torch.cuda.is_available()"
python examples/simple_trainer.py default --help
```

复制 `examples/train-local.json` 或 `examples/train-ssh.json` 到 `private/gpu.local.json`（先创建 `private`）。将 `gsplat` 改为 GPU 机器上的仓库路径，`python` 改为该机训练环境的 Python 路径。也可以在这份私有配置里加上 `blender`，填写前处理机器的 Blender 可执行文件路径。这项设置可以跨视频复用。

- GPU 与前处理在同一台机器上，用 `local`。
- 从 Windows 经 WSL 调服务器，用 `wsl-ssh`；从 Linux 或原生 OpenSSH 调服务器，用 `ssh`。先在相同 SSH 环境中配置主机别名及可用的非交互认证。可在私有配置中指定 `control_path` 复用自己已登录的 SSH 控制套接字。远端需有可写的 `work_root`、`flock` 和充足的磁盘空间。
- 私有配置还支持 `env` 和 `prepend_path`，例如指定 `CUDA_HOME` 或将训练环境的 bin 目录放入 PATH。远端收到合成 RGB、相机、初始化点、训练脚本和训练运行参数；视觉模型密钥用于本机的建模阶段。服务器会保留训练日志、检查点与评估结果。

## 每次重建

1. 拍摄时边走边拍，保持相邻画面重叠，从不同位置看到同一批特征。拍清地面与桌面的交界、至少两处有纹理的露出地面和可辨认的标尺。适用于单相机、固定焦段、近似矩形且有桌椅的教室。
2. 复制并修改 `examples/measurements.json`，以米为单位。至少给出同类学生桌的高度 `desk_height_m` 或正方形地砖的边长 `floor_tile_m`。可附上 `chair_width_m`、`chair_depth_m`、`chair_height_m`。示例采用桌高 0.76、砖边 0.60、椅子宽 0.47、前后深 0.50、高 0.83 米。多个同类实例共用这些尺寸。
3. 在当前终端设置密钥并运行。PowerShell 7 可用下面的隐藏输入。已经在 dsh 保存 DeepSeek 官方 API Key 时，可直接在命令末尾添加 `--use-dsh-key`。程序只将这个凭据发送到 DeepSeek 官方域名。

```powershell
$env:DEEPSEEK_API_KEY = Read-Host -MaskInput "DeepSeek API key"
python pipeline.py --video "D:/captures/room.mp4" --measurements examples/measurements.json
```

首次配置后，每段新视频只需视频、尺寸和密钥。输出默认写入 `runs/<视频文件名>`，训练端默认读取仓库里的 `private/gpu.local.json`。可用 `--out` 与 `--train-config` 覆盖。默认最多抽取 610 帧，渲染 256 视角，训练 7,000 步。可用 `--views 512 --steps 18000` 加大实验规模。更密的视角有助于监督细腿和椅背的不同侧面，错误的 mesh 布局需要先在设计阶段修正。

其他服务需要支持图像输入、`image_url` 数据、`response_format=json_object` 和 Chat Completions。将模型 ID 与端点设为提供商实际公布的值。先在小样例验证其图片数量、上下文和结构化输出限制。兼容接口已做本地请求结构测试，本仓库的实拍案例使用 DeepSeek。[DeepSeek 图像输入说明](https://api-docs.deepseek.com/guides/vision/)

```powershell
$env:CLASSROOM_API_KEY = Read-Host -MaskInput "Vision API key"
python pipeline.py --provider compatible --base-url "https://your-provider.example/v1" --model "your-vision-model" --video "D:/captures/room.mp4" --measurements examples/measurements.json --out runs/room02 --train-config private/gpu.local.json
```

可用 `--through sfm` 单独检查相机，或用 `--through mesh` 先看 Blender 成品。去掉 `--through`，使用同一输出目录和相同参数即可继续。已完成阶段会核对产物。修改视频、测量值、渲染规模或训练参数时，请为新实验使用新的输出目录。若自动装配报告几何冲突，可在该次运行的 `scene.json` 纠正实例，再运行同一命令重试失败的 mesh 阶段。

## 结果怎么读

- 用 Blender 打开 `classroom.blend`，在「可编辑实例」集合里展开桌椅父对象。需要在其他工具里处理三角网格时，用 `classroom_mesh.ply` 与 `mesh_parts.json`。
- 用 SuperSplat 导入 `training/classroom_3dgs.ply` 观察连续视角。MeshLab 的点云视图展示高斯中心。使用同名目录下的训练报告核对高斯数量和文件 SHA-256。[SuperSplat 编辑器](https://superspl.at/editor)
- `depth/*.exr` 是 32 位、米制的相机光轴 Z。室内尺度继承单目估计与实测标尺。渲染深度与 Blender 射线的一致性反映导出正确性；`saved_check.json` 另用三个建模模型未见机位的 SfM 轨迹比较实拍几何。这些帧仍参与 SfM，轨迹是稀疏、多视图估计。对齐检查使用去畸变的理想针孔投影。
- `metric.json` 记录地面内点、支持相机和实际采用的标尺。标尺证据不足或独立标尺严重冲突会停止。桌椅落地误差、实例相交和房间边界检查见 `geometry.json`。碰撞检查考虑不同家具实例的三角面相交，容差、同一实例内部、建筑构件和完全包容情形限制了检查范围。
- `training.json` 的 PSNR、SSIM 与 LPIPS 在**合成留出视角**上计算。实拍尺度和布局质量应结合原视频、稀疏深度差和现场测量判断。视觉 API 会收到选取的原视频缩略图和派生证据；运行前请确认素材可用于所选服务。

## 已运行的案例

见[样例结果与实测范围](examples/pilot/README.md)。公开样例含聚合指标和合成渲染。完整视频、真实帧、密钥、私有服务器配置和大模型输出保存在各自的运行目录。
