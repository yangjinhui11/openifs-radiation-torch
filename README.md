# openifs-radiation-torch

ECMWF OpenIFS 48r1 在关闭 ecRad（`LECSRAD = .FALSE.`）时运行的两个辐射方案的 PyTorch 可微分重写：源于 Fouquart and Bonnel (1980) 与 Morcrette (1991) 的六波段短波方案，以及 16 波段的 RRTM-G 长波方案（Mlawer et al., 1997; Iacono et al., 2008）。

每个 Fortran 例程都被改写为双精度张量运算，逐步沿用原来的算术。因此这两个方案可以在 GPU 上对一批大气柱求值，并可用自动微分求导。这里没有训练任何东西，也没有拟合任何系数：它是同一个方案的另一种语言实现，不是机器学习代理模型。

## 与 Fortran 代码的一致性

与通过动态库调用的未改动 OpenIFS 48r1 例程相比：

- 在 2,700 个 ERA5 柱的每一层上，短波通量相差不超过 2e-8 W m-2，长波通量不超过 7e-13 W m-2，晴空和有云均如此；对两个方案来说这都是舍入误差水平。
- 单个例程在随机输入和 ERA5 柱上一致到几个 1e-13（短波，以入射通量为单位）和 2e-14（长波，相对值）。
- 短波导数与中心有限差分的相对误差为 1e-11 至 1e-7，长波对地表皮肤温度的导数同样如此。
- 长波方案从一张 5001 项的表中读取每个 g 点的层吸收率，这使通量成为所有进入光学厚度的变量的阶跃函数。重写在向前计算中保留查表（因此通量与 Fortran 代码一致），在反向传播中对表所代表的函数求导；因此长波对温度、湿度、气体和云的导数精确到表的分辨率，约几个百分点（论文 2.9 节和 6.2 节）。

比较程序在 `experiments/e01_bitexact_verification/`（论文表 2）；其中的 `test_lw_gradients.py` 检查长波链对每个输入的梯度在晴空和有云时均为有限值，并与有限差分比较；`test_radina_driver.py` 检查辐射接口 `radina.py` 与 Fortran 接口的公式（天顶角、CO2 单位、云内凝结物、半层温度）一致，并与分开运行的两个方案一致。

## 目录结构

```
radiation_solver/
  openifs_radiation/
    classic_sw/        短波：SWU、SWTT、SWTT1、SWUVO3、SWDE、SWCLR、SWR、SW1S、SWNI
    rrtm_lw/           长波：ECRT、SETCOEF、GASABS（16 波段）、RTRN1A；查表数据
    radina.py          模式的辐射接口（radina.F90 及 radlsw.F90 的输入准备）：为两个方案准备输入，并按模型的约定给出通量
  offline_ref/         Fortran 参考：BIND(C) 封装、构建脚本和说明
experiments/
  run_all_v2.sh        重新生成论文的全部结果
  plot_all_v2.py       绘制论文的 10 幅图（并把图 9 的中位数写入结果目录）
  era5_common.py、rad_runners.py、path_config.py、plot_style.py   共用模块
  e01_bitexact_verification/   与 Fortran 例程的比较；例程测试
  e02_era5_fluxes/             ERA5 输入、通量廓线、晴空短波分布图
  fig4_global_gradients/       长波分布图和云辐射效应
  e03_gradient_sensitivity/    导数与有限差分的比较、敏感性分布图
  calibration/                 三个参数校准实验
  perf_benchmark/              GPU 与单核 CPU 上的运行时间
  */results_v2/                图和论文数字所依据的结果文件
paper_figure/                  论文图（PDF 和 PNG）
presentation/                  讲义（HTML）
data/                          ERA5 输入的说明
```

## 使用

```python
from openifs_radiation.classic_sw.driver import sw_solver
from openifs_radiation.rrtm_lw.driver import rrtm_rrtm_140gp
from openifs_radiation.rrtm_lw.ecrt import RadLSWInputs

fd = sw_solver(p_half=..., temp=..., q_h2o=..., q_co2_vmr=..., mu0=..., albd=..., albp=..., ...)   # torch 张量
out = rrtm_rrtm_140gp(RadLSWInputs(...), novlp=1)
out["flux_up"].sum().backward()
```

`albd` 是漫射辐射的地表反照率，`albp` 是平行（直接）辐射的反照率；方案在不同位置使用二者。这一接口上的数组自上而下排列（下标 0 为大气顶）。

## 运行测试

```bash
pytest experiments/e01_bitexact_verification
```

与 Fortran 例程的比较需要参考库；未构建时自动跳过。构建需要 OpenIFS 48r1 源码树，见 `radiation_solver/offline_ref/README.md`。

## 复现论文

1. 从 Copernicus Climate Data Store 下载 2024 年 1 月 1 日 00 UTC、137 个模式层的 ERA5 分析场，用 `experiments/e02_era5_fluxes/prepare_era5.sh`（CDO；纬度 0.25° × 经度 1°，720 × 360 列）生成输入文件。
2. 把 `experiments/era5_common.py` 中的 `ERA5_NC_DEFAULT` 指向该文件。
3. `bash experiments/run_all_v2.sh` 在三块 GPU 上运行实验（按需修改脚本中的设备号），`python3 plot_all_v2.py` 绘图。`RAD_ROOT` 指向包含 `openifs_radiation` 和 `offline_ref` 的目录，`RAD_OUT` 为结果目录，`LD_LIBRARY_PATH` 包含参考库。

## 性能

在一块 NVIDIA A100（80 GB）上、不使用编译优化时，短波方案计算 T42 网格的 8,192 个柱需要 4.7 s，长波方案 1.1 s（137 层）；Fortran 短波代码在单核上计算同样的柱需要 4.0 s，131,072 个柱时 GPU 比单核快 12 倍。柱数少时，每次调用约 4.6 s 的固定开销占主导。

## 环境依赖

Python >= 3.10，PyTorch >= 2.0（建议 CUDA），NumPy、Matplotlib、netCDF4、cartopy（地图）；ERA5 输入需要 CDO；参考库需要 gfortran 和 OpenIFS 48r1 源码树。

## 许可

- OpenIFS 源码：ECMWF OpenIFS License（不在本仓库内）
- PyTorch 重写与实验脚本：MIT License
- ERA5 数据：Copernicus Climate Data Store（Hersbach et al., 2020）

## 联系

Yang Jinhui — 国防科技大学，长沙
通信作者：Zhao Juan — zhaojuan@nudt.edu.cn
