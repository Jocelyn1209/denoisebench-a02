# 第三方资源与 AI 使用说明

## 1. 第三方软件与许可

| 组件 | 版本 | 用途 | 许可 |
| --- | --- | --- | --- |
| Flask | 3.1.3 | Web 服务与 API 路由 | BSD-3-Clause |
| NumPy | 2.5.1 | 滤波、变换与指标计算 | BSD-3-Clause |
| Pillow | 12.2.0 | 图像读写、缩放与格式转换 | HPND |
| Vue.js | 3.x（本地 prod 构建） | 前端交互 | MIT |
| Apache ECharts | 5.x（本地构建） | 实验曲线与对比柱状图 | Apache-2.0 |
| OpenCV（仅测试） | 5.0.0 | 滤波结果数值对照，不参与运行 | Apache-2.0 |

前端依赖以静态文件形式放在 `static/vendor`，系统运行时不访问 CDN。后端仅依赖 `requirements.txt` 中的三个包。

## 2. 数据来源

`dataset/` 中的 Lena、Baboon、fruits、home、butterfly、messi5 图像下载自 OpenCV 官方仓库：

<https://github.com/opencv/opencv/tree/4.x/samples/data>

这些图像仅用于课程设计中的算法验证与对比实验，不作商业用途。`tools/fetch_dataset.py` 在网络不可用时会生成程序化测试图（渐变、几何图形、文字），生成结果不包含任何第三方素材。

## 3. 核心代码原创性

以下模块由本项目自行实现，未直接复制第三方图像处理代码：

- `a02/filters.py`：均值（积分图）、高斯（可分离卷积）、中值（滑窗分块）、双边滤波；
- `a02/metrics.py`：Y 通道 PSNR/MSE、11×11 高斯窗 SSIM；
- `a02/adaptive.py`：Laplacian MAD 噪声估计、孤立极值检测、参数推荐；
- `a02/experiments.py`：批量实验调度、CSV 输出、排名与趋势结论生成；
- `a02/storage.py`：图像存储、原子化历史记录、来源侧车文件、导出消毒；
- `static/js/app.js`、`static/index.html`、`static/css/app.css`：交互界面与可视化。

公式与算法依据课程教材中的标准定义；OpenCV 仅作为测试阶段的数值参考。

## 4. AI 工具使用说明

本项目在开发与整改过程中使用了 AI 编程助手，具体用途如下：

- 代码审查：定位参数推荐退化、历史记录并发写入、16 位图像转换、启动器残留进程等问题；
- 实现辅助：生成/修改 Python 与 Vue 代码、测试用例、文档草稿；
- 实验分析：辅助设计参数扫描与结论表述模板。

使用边界与验证：

- 所有最终代码均由项目成员阅读、运行并通过 `python -m unittest discover -s tests -v`（49 项）验证；
- 全部实验数据由本机实际运行生成，CSV 保存在 `runtime/exports/job_*`，未伪造、未选择性删除不利结果；
- 未使用预训练模型、外部推理接口或第三方数据集训练；
- AI 生成内容不作为算法正确性的唯一依据，滤波结果已与 OpenCV 做数值对照，指标定义与公式在报告中说明；
- 报告与答辩中能够独立解释各模块原理、参数影响与失败案例。

## 5. 可复现实验条件

- 操作系统：Windows 10/11，Python 3.13.9；
- 批量实验统一将图像中心裁剪为 256×256；
- 噪声随机种子固定为 42；
- 双边滤波在高斯噪声条件下使用 `σr = clip(round(2.5σ), 20, 100)`，椒盐条件下固定 25；
- PSNR/SSIM 以原始裁剪图为参考，在亮度 Y 通道计算。
