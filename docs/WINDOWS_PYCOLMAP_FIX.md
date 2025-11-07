# Windows pycolmap 崩溃问题修复指南

## 问题描述

在 Windows 系统上，pycolmap 存在已知的 C++ 异常崩溃问题，会导致以下错误：

```
*** Aborted at 1762478589 (unix time) try "date -d @1762478589" if you are using GNU date ***
@     0x7ffe0acee8a4 _seh_filter_exe
...
pybind11::error_already_set::restore
```

这个问题会在导入 `lightglue.SIFT` 或 `lightglue.viz2d` 时触发，因为它们依赖 pycolmap。

## 已应用的修复

本项目已经应用了以下修复措施：

### 1. `matching/__init__.py` - 优雅处理 viz2d 导入失败
```python
try:
    from lightglue import viz2d
except Exception as e:
    warnings.warn(f"Could not import lightglue.viz2d: {e}")
    viz2d = None
```

### 2. `matching/im_models/lightglue.py` - 设置 OpenCV 后端 + SIFT 导入保护
```python
# 强制 SIFT 使用 OpenCV 后端而不是 pycolmap
os.environ.setdefault('LIGHTGLUE_SIFT_BACKEND', 'opencv')

# SIFT 导入失败时给出清晰的错误提示
try:
    from lightglue import SIFT
except Exception as e:
    warnings.warn("SIFT not available, use alternatives")
    SIFT = None
```

## 推荐的匹配器（Windows 友好）

如果您在 Windows 上遇到 pycolmap 问题，请使用以下**不依赖 pycolmap** 的匹配器：

### 最新且推荐（2024）
- **`xfeat`** / **`xfeat-star`** - XFeat (CVPR 2024)，实时特征匹配
- **`loftr`** - LoFTR (CVPR 2021)，成熟稳定，广泛使用
- **`roma`** / **`tiny-roma`** - RoMa (CVPR 2023)，鲁棒性强
- **`mast3r`** - MASt3R (CVPR 2024)，SOTA 性能（较慢）
- **`dust3r`** - DUSt3R (CVPR 2024)，3D 场景重建

### 其他可用选项
- **`eloftr`** - 高效版 LoFTR
- **`aspanformer`** - ASpanFormer (ECCV 2022)
- **`omniglue`** - OmniGlue (CVPR 2024)
- **`gim-dkm`** - GIM (2024) 全局图像匹配
- **`sift-nn`**, **`orb-nn`** - 传统特征 + 最近邻

### 如果需要 LightGlue 系列（但不是 SIFT）
以下 LightGlue 变体不依赖 pycolmap：
- **`superpoint-lg`** - SuperPoint + LightGlue
- **`disk-lg`** - DISK + LightGlue
- **`aliked-lg`** - ALIKED + LightGlue
- **`doghardnet-lg`** - DoGHardNet + LightGlue

## 使用示例

```python
from matching import get_matcher

# ✅ 推荐：使用不依赖 pycolmap 的匹配器
matcher = get_matcher("loftr", device="cuda")  # 或 "cpu"
matcher = get_matcher("xfeat-star", device="cuda")
matcher = get_matcher("roma", device="cuda")

# ❌ 避免：在 Windows 上可能崩溃
# matcher = get_matcher("sift-lg", device="cuda")  # 需要 pycolmap
```

## 如果必须使用 SIFT

如果您确实需要 SIFT 特征，请使用：
```python
# 使用传统 SIFT + 最近邻匹配（不依赖 pycolmap）
matcher = get_matcher("sift-nn", device="cpu")
```

## 测试修复是否生效

运行以下命令测试：

```bash
# 测试 matching 模块是否可以导入
python -c "from matching import available_models; print('SUCCESS')"

# 测试非 SIFT 匹配器
python -c "from matching import get_matcher; m = get_matcher('loftr'); print('loftr OK')"

# 测试 SIFT（会给出友好的错误提示而不是崩溃）
python -c "from matching import get_matcher; m = get_matcher('sift-lg')"
```

## 完全解决 pycolmap 问题（高级）

如果您需要完全解决 pycolmap 在 Windows 上的问题，可以尝试：

1. **卸载并重新安装 pycolmap**：
   ```bash
   pip uninstall pycolmap -y
   pip install pycolmap==0.6.1  # 或尝试其他版本
   ```

2. **使用 conda 安装**（推荐）：
   ```bash
   conda install -c conda-forge pycolmap
   ```

3. **检查 Visual C++ 运行时**：
   - 确保安装了最新的 [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)

4. **切换到 Linux/Mac**（最可靠）：
   - pycolmap 在 Linux 和 macOS 上更稳定

## 技术细节

### 为什么会崩溃？
- pycolmap 是 COLMAP 的 Python 绑定（C++ 扩展）
- Windows 上 DLL 依赖复杂，容易出现版本冲突
- LightGlue 的 SIFT 默认会尝试导入 pycolmap 作为后端

### 修复原理
1. 使用 try-except 优雅处理导入失败
2. 设置环境变量让 SIFT 使用 OpenCV 后端
3. 提供清晰的错误信息指导用户使用替代方案

## 相关资源

- [pycolmap GitHub Issues](https://github.com/colmap/pycolmap/issues)
- [LightGlue GitHub](https://github.com/cvg/LightGlue)
- [COLMAP Documentation](https://colmap.github.io/)

## 问题报告

如果修复后仍有问题，请报告 issue 并附上：
- Windows 版本
- Python 版本
- pycolmap 版本 (`pip show pycolmap`)
- 完整错误堆栈
