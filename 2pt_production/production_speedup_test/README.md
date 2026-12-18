# Delta 和 Frontier 的 2pt 生产优化对照

基线为仓库内 2026-12-08 定版的 `delta/final_decision_for_production_delta` 和 `frontier/final_production_frontier/8gpu`。本目录只生成独立实验副本。**尚无候选版在 A100 或 MI250X 的速度、峰值显存和残差实测。** 不要把短测输出混入生产。

## a06m310 的性能目标

这里的提速 50% 指吞吐率达到 1.50 倍，同一任务耗时降到原来的 2/3。固定节点数时，机时减少 1/3。只比较相同构型、方向、源位置、求解精度和输出。

| 项目 | Delta | Frontier |
|---|---:|---:|
| 定版配置 | 2 × gpuA100x4，hostpark，nt_chunk 1 | 1 节点 × 8 GCD，nt_chunk 4 |
| 证据 | z 正式作业 25117843，10 cfg，各 972 源 | x 定版测试 6099220，cfg 1002，24 源 |
| 表中每源时间 | 32.0 s | 62.5 s |
| 1.50 倍速度要求 | ≤21.33 s/源 | ≤41.67 s/源 |
| 去掉各作业首源后，原始日志每源均值 | 32.47 s | 62.60 s |
| 其中 INVERT 段，含 Python 和搬运 | 20.70 s | 48.98 s |
| 其中 sink smearing / contraction | 5.97 / 5.33 s | 2.23 / 11.21 s |

数据来自 [计时表 a06m310 第 28、57、59–60 行](https://docs.google.com/spreadsheets/d/1wBzbzco--X63qHvDoU_vlcpcoIYZxLZcD3g8rQsTGYM/edit?gid=1578934994#gid=1578934994) 和本机 `Desktop/timing_logs` 下对应作业的原始日志。表里 Delta 取各任务末尾 27 个源均值的中位数，Frontier 取去首源的中位数。拆分用均值，二者口径不同。

- Delta 按任务日志首尾时间，中位数 9.097 h/cfg/方向，72.78 GPU·h，均值 73.74 GPU·h。349,920 次求解的最大 true residual 为 9.999968e-9。若整项任务提速 50%，须降到约 6.06 h、48.52 GPU·h。表中 220.8 GPU·h 对应 3072 源，不能当成 972 源的实际支出。cfg 1056 用时 10.24 h，QUDA preamble 较慢，建议纳入复测。
- Frontier 按 972 × 62.5 秒加一次 694.6 秒规范固定估算为 17.07 node·h/方向，尚未计入 MG、读写、重启和 Flux 尾部等待。表中 53.5 node·h 是 3072 源。仅保持反演段不变，单方向理论上限约 62.60 / 48.98 = 1.28 倍。若反演外开销降到 6 s/源，反演还须降到 35.67 s/源，约少 27%。
- 同一 cfg 三方向都需要时，联合测量把每个位置的求解列从 108 降到 84。用实测反演占比粗算，单靠共享零动量解，Delta、Frontier 的源循环分别可少约 14%、17% 的时间，假设各列成本相同。此估算未计入其他改动。联合任务和三份独立任务比较时，以总机时为准。三份作业并行时，耗时还取决于可用节点数。若某方向已经完成，不要为了共享而重做它。

## 先做哪一项

1. **只接受逐位相同**时先测 `reuse`。只在源和 sink 的 k 同为零时复用同一只读结果，每源 8 次 sink smearing 降为 7 次。Delta a04、a09 还会单独应用定版 a06 的 CUDA 缓存切换。保留原收缩顺序。
2. **单方向**先测 `resident`。按 PyQUDA 的 spin/color 顺序直接构造 RHS，保留原 mrhs、MG、质量、1e-8 容差和 complex128。a06 每张卡可免建 4.586 GB 的稠密源。Delta 去掉原 hostpark 的 3 次回主机和 8 次回 GPU，每卡每源合计约 50.45 GB 的显式传播子搬运。真实峰值仍需监测。
3. **a06 同构型、同位置的 x/y/z** 可测 `xyz`。沿用 resident，每次启动共用 gauge fixing、HYP、MG 和各向同性 k=0 的解。六个带方向的 ±k 解仍各算一次。每个方向独立保存 14 个文件和断点。若三方向源网格不一致，脚本拒绝合并。

resident 和 xyz 对每个参与的时间块复用频域解，传播子的空间 FFT 从 8 正向 + 8 逆向降到 3 正向 + 7 逆向。动量相位只保留一份空间数组。第二个质子 Wick 项交换哑指标 a、c 后，颜色 ε 变号，所以两项之差是第一项加上交换 i、k 的第一项。先投影源 gamma，空间求和的质子通道从 256 降到 48。保留 y 方向源端额外负号、全部动量、q 相位、开 Dirac 指标及反周期号。a06 只输出 59/144 个不同时间片，跳过完全无用的 sink 块。所有 rank 仍做完整格点反演，部分 rank 会处理全部本地时间片，因此不能把跳过的比例直接算成墙钟加速。

## 运行短测

从本目录的 [Delta 短测包](delta_a06m310_cfg1002.tar.gz) 或 [Frontier 短测包](frontier_a06m310_cfg1002.tar.gz) 中选对应平台的一个，解压后进入同名目录。每个包固定 a06m310、cfg 1002、首个完整 t_src 的 27 个位置，两个单方向候选均为 z。将整个目录放在计算节点可写、可见的文件系统中。沿用原环境、账户、gauge 路径及绑定。启动时将生产 tunecache.tsv 复制到本分支的私有 quda 目录，原缓存只读。不要从同一分支并发提交多次。

下面的 sbatch 命令会消耗机时。每次只提交需要比较的分支。短测的默认时限为 2 小时，Delta 每项占 2 节点，Frontier 每项占 1 节点。若已有同包的 reference_z，后续可复用该对照。核对脚本需要 NumPy 和 h5py。

```bash
(cd reference_z && sbatch bench.sh)
(cd resident && sbatch bench.sh)
# 两项都结束后
python3 verify.py resident --rtol 1e-12
```

逐位检查可单独提交 `reuse`，结束后执行 `python3 verify.py reuse`。需要三方向时，另提交 `reference_x`、`reference_y` 和 `xyz`，三份参考及联合任务均完成后执行 `python3 verify.py xyz --rtol 1e-12`。短测中规范固定占比高，联合任务只做一次初始化，因此不要直接把短测总时间比套到 972 源。

### 从仓库重建其他实验

在 `2pt_production/production_speedup_test` 下执行。每次给出一个尚不存在的输出目录。`--cfg` 是 gauge 编号。生成命令不提交作业。单方向会生成 `reference` 与对应的候选目录，联合模式会生成三份参考及 `xyz`。提交时进入各子目录，结果可用本目录的 `python3 verify.py <候选目录> [--rtol 1e-12]` 检查。

```bash
python3 prepare.py delta a06m310 z ./delta_z --cfg 1002
python3 prepare.py frontier a06m310 xyz ./frontier_xyz --cfg 1002
python3 prepare.py delta a09m310 y ./delta_d --cfg 204 --stream d --variant reuse
python3 prepare.py frontier a04m310 x ./frontier_a04 --cfg 1002
```

- 默认 a04/a09 取首个 t_src 下旋转前 2×2×6 个位置。加 `--full` 保留全量源，仍只跑指定 cfg，时限仍为 2 小时。全量前按本地分区和资源调整时限。短时限若连一个 t_src 都写不完，断点无法推进。断点续跑要合计所有作业费用，单次基准核对会拒绝跳过源或混入多个日志。
- a09 选 d 或 e。沿用原目录的 6 或 7 种运动学情形。a04 的正式质量为 −0.0358，[计时表](https://docs.google.com/spreadsheets/d/1wBzbzco--X63qHvDoU_vlcpcoIYZxLZcD3g8rQsTGYM/edit?gid=580145206#gid=580145206) 的测试质量为 −0.022，须先同质量重测。Delta a04 仍每任务单 cfg、单次 MG setup。Frontier 保持 P2P 关闭，不启用不稳定的 GDR。
- 若单方向仍达不到目标，a06 可在新目录分别测试 `--fine 4` 或 `--fine 6`，只改最细层 nu_post，或单测 `--pool` 开启 QUDA 设备内存池。均默认关闭。调整 MG 可能改变求解轨迹，内存池可能引发 OOM。任何一项未通过残差、数值或显存检查都应淘汰。

## 验收

- `verify.py` 只接受每分支一个完整日志。检查 cfg、位置顺序、求解列数、真实残差、迭代上限、HDF5 数据集及属性、数值有限性和逐通道错误。默认比较数值字节。指定 `--rtol` 后，逐数据集要求 max|B−A| ≤ rtol × max|A|，且差值不得达到任一非零时间序列的峰值。1e-12 是本次建议的初筛阈值，不代表团队已接受的精度标准。收缩重排可能改变末位。
- 比较去掉首源后的每源中位时间，以及从读 gauge 前到 HDF5 合并后的 MPI 同步时间。最终用实际分配节点数乘作业总时长复核收费，包括重启、失败及排队分配后的空闲时间。Delta gpuA100x4 再乘 4。检查 `runs/*/gpu_mem*.csv`，它只采样首节点，可能漏掉短暂峰值。Flux 外层退出码不能单独证明子任务成功。
- 至少覆盖不同构型及三方向后再跑完整 cfg，按同一工作量判断 1.50 倍速度或机时节省。没有达到精度要求就继续用原定版。默认方案没有减少生产统计量。
- 需要分开检查时，可用 `python3 timing.py REF.log B.log --nodes 2 --gpus-per-node 4` 和 `python3 compare.py REF/cfg1002 B/cfg1002`。Frontier 取 runs 下 flux_logs 或 srun_logs 里的计算日志，Delta 取 logs 下的 .out。

## 本地验证

仓库内运行 `python3 -B -m unittest discover -v` 和 `python3 -B smoke.py`。测试读取本地 `pyquda_source/PyQUDA-master` 的源文件，需要 Python 3.9+、NumPy、opt_einsum、h5py。两套集群环境用 NumPy 和模拟求解器代替，不能推断 GPU 速度。

- 24 个定版目录的两种单方向生成路径通过 Python 编译和 bash 语法检查。181 组 RHS 测试与参考列逐位相同。
- a06 三方向、两种 smearing、非整块尾部、时间绕回、空闲 rank 和全部 7 个 case 的已保存数组在 CPU 数值对照中通过。
- 端到端模拟采用 4³×144、t_src=143、tsep=0..2。用每列输入的字节生成确定性的模拟传播子，执行原始存盘逻辑。两台机器各 42 对联合与独立输出的 HDF5 文件通过检查，最大峰值相对差约 3.93e−15。z 向 reuse 在此模拟中逐位相同。
