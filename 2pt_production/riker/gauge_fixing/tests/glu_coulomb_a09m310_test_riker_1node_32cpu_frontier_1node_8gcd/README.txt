a09m310 库伦规范固定对照    Riker 上的 GLU FACG 与 Frontier 上的 QUDA OVR
=========================================================================

本目录供整文件夹上传。两步各由用户在对应集群登录节点提交，使用 lgt132 和共享 Orion。
默认 milca09m310_32c96、stream e、cfg 204。每次只测一个构型，不做 HYP、反演或 2pt。
原始规范场和生产目录只读。不要把测试输出直接混入生产，也不要用两种方法接续同一份断点。

1  上传和运行
-------------

在 Mac 上执行一次。远程目标是已有的个人 Orion scratch，两个集群都可见。

    cd /Users/mcp3270/Desktop/GLUON_ANALYSIS_MANUAL/2pt_production/riker/gauge_fixing/tests
    T=glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd
    scp -r "$T" sicheng@riker.olcf.ornl.gov:/lustre/orion/lgt132/scratch/sicheng/

1.1  Riker 四档核数对照（本次使用）

目录名沿用首版的 32cpu，下面的 riker-scale 会在提交时覆盖脚本默认核数和时限。
一份作业独占 batch 的一个 128 核节点，编译一次。四档共需 240 核，所以在同一节点
依次运行，让正在计时的 GLU 使用自己的 CPU 和内存带宽。相同构型、同一输入卡、
相同随机种子、同一可执行文件。只想测 CPU 的速度时，在 Riker 这一步结束即可。

    T=glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd
    cd "/lustre/orion/lgt132/scratch/$USER/$T"
    bash submit_a09m310.sh riker-scale e 204 14 1

末尾的 1 表示每档跑一次，共四次，顺序 16、32、64、128 核，申请 04:00:00。
如需更稳的统计，改用下面这一条，每档三次，共十二次，申请 11:00:00。两种模式选一。

    bash submit_a09m310.sh riker-scale e 204 14 3

第二轮顺序 128、64、32、16，第三轮 32、128、16、64。每步最多 50 分钟，保留每次的
固定场。单轮建议预留 9 GiB，三轮建议预留 23 GiB。独占节点按实际占用整节点时间计费。
各步均单进程，使用 srun --exact 和对应 -c，OMP_PLACES=cores、OMP_PROC_BIND=close。
检查 Linux 可用的物理核数、GLU 实际线程数和 96 片收敛，记录 NUMA 分布。32 核对应
一个 NUMA 域的容量，实际绑定见 step.log 和 riker.json。失败会保留日志并继续后续步骤。

    R=替换成Riker作业号
    BASE=/lustre/orion/lgt132/scratch/$USER/gauge_fixing/$T
    RUN="$BASE/riker/$R"
    tail -35 "$BASE/logs/riker_$R.out"
    cat "$RUN/scaling.txt"
    cat "$RUN/scaling_trials.csv"

每次运行的结果在 $RUN/cpu核数/trial轮次/，如 $RUN/cpu64/trial1/。step.log 记录
核绑定与验收，glu.log 是原版日志，slices.csv 是逐片指标，fixed.nersc 是完整规范场。
scaling.txt 首行 SCALING PASS 才表示四档均已通过。完整性校验还会比对输入校验和、
主机、GLU 二进制和输入卡摘要。失败显示 INCOMPLETE，脚本返回非零，保留成功档的
原始计时，不对残缺数据评出最快档。必要时可只重新汇总已有输出。

    python3 -B "$RUN/compare_riker_scaling_a09m310.py" "$RUN"

FACG_s 为 GLU 自带固定计时（含初末观测与 FFT 计划），排除编译、文件读写和 NumPy 验证。
GLU_IO_s 为含读写的 GLU 进程时间。三轮以中位数比较，同时列最小值和最大值。
speedup = T16/Tn，eff% = 100 × speedup × 16/n，core_h = n × FACG_s / 3600。
core_h 用于估计不同核数的计算资源消耗；本次独占作业的实际账单还包含整节点其他开销。
iters 取每次记录的总迭代数的中位数，retries 为全部重启数之和，worst_mean、worst_slice
分别是各轮中最大的平均 θ 和最大的逐片 θ。先看收敛、迭代和重启数再解释耗时差异。
线程数会影响浮点归约顺序和重启轨迹。单轮只能作为初测。

可选的 Frontier 对照见 1.3。对于四档作业，默认选择 32 核第 1 轮，也可指定核数和轮次。

1.2  仅做原版 32 核单测（与 1.1 二选一）

登录 Riker 后，从上传目录提交。申请 batch 1 节点内的 32 核，1 进程，02:00:00。
提交助手检查集群、MD5、stream、构型号和输入长度，创建日志目录，打印参数与 UTC，
然后调用 sbatch --time=02:00:00，原样保留调度器回显。记下 Riker Job ID。

    T=glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd
    cd "/lustre/orion/lgt132/scratch/$USER/$T"
    bash submit_a09m310.sh riker e 204 14

四个参数依次是集群、stream、实际 cfg 编号和 GLU 精度指数。stream 可选 d/e，
cfg 为 204 到 4998、间隔 6 的生产构型编号，实际存在与否以 Orion 为准。
精度指数可选 12 或 14。每次提交进入不同作业目录，不要把 cfg 当作数组下标。
如需试另一个配置，另行提交，在第二步使用相应的 Riker Job ID。

在 Riker 上查看日志。把 R 改为上一步的作业号。先确认作业成功且有 RIKER PASS。

    R=替换成Riker作业号
    BASE=/lustre/orion/lgt132/scratch/$USER/gauge_fixing/$T
    tail -30 "$BASE/logs/riker_$R.out"
    tail -30 "$BASE/logs/riker_$R.err"
    tail -15 "$BASE/riker/$R/glu.log"
    head "$BASE/riker/$R/slices.csv"

1.3  Frontier 验证（可选）

登录 Frontier 后，在同一上传目录提交第二步，不需要重新上传或转换文件。
申请 batch 1 节点，8 MPI ranks，8 GCD，00:30:00。助手从 Riker 的 riker.json
读取真实的 stream 和 cfg，检查固定场路径及文件长度，再调用 sbatch --time=00:30:00。
两个调度器独立，切勿把 Riker Job ID 当作 Frontier 的 Slurm 依赖。

    T=glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd
    cd "/lustre/orion/lgt132/scratch/$USER/$T"
    R=替换成Riker作业号
    bash submit_a09m310.sh frontier "$R"

若 R 来自四档对照，上面命令默认读 32 核第 1 轮。也可改用下方示例选 64 核第 1 轮。
每条命令都会提交一次 Frontier 作业，选定一条即可。单测无需传核数和轮次。

    bash submit_a09m310.sh frontier "$R" 64 1

在 Frontier 上核对结果。F 是第二步的作业号，R 是第一步的作业号。

    F=替换成Frontier作业号
    BASE=/lustre/orion/lgt132/scratch/$USER/gauge_fixing/$T
    tail -30 "$BASE/logs/frontier_$F.out"
    tail -30 "$BASE/logs/frontier_$F.err"
    cat "$BASE/frontier/$F/summary.txt"
    head "$BASE/frontier/$F/theta_comparison.csv"

可独立重跑比较，无需 GPU。使用该作业保留的脚本和两份测量 JSON。

    INPUT=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["riker_run"])' "$BASE/frontier/$F/frontier.json")
    python3 -B "$BASE/frontier/$F/compare_glu_coulomb_a09m310.py" "$INPUT" "$BASE/frontier/$F"

2  运行内容和文件
-----------------

输入来自 Frontier a09m310 的生产 setup。默认文件为
/lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge/l3296f211b630m0074m037m440e.204
MILC 20103，自然顺序，单精度，905969760 字节。stream d 换用文件名前缀末尾的 d。
Orion 的 gauge/ 目录可使用相对软链接。例如 e.204 指向 ../gauge_e/ 下同名文件，
链接长度 42 字节。提交及作业启动时打开链接目标，检查普通文件、可读性、实际长度、
96 字节头中的 magic、格点尺寸和站点顺序。保留原始 gauge/ 路径用于两端核对。
缺文件、断链、权限不足、尺寸或文件头不符时分别报错。完整数据校验在计算节点执行。
每次 Riker 测试预留至少 3 GiB 空间，固定场数据占 1.6875 GiB，另有文件头、编译目录和日志。
Riker 需要 GCC、GNU make、tar、Python 3.9+ 和 NumPy。优先使用 RIKER_PYTHON
指向的解释器、现有 /ccs/home/$USER/riker_pack_venv/bin/python 或系统 python3。
Frontier 使用生产环境 /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh。
登录节点提交助手只用 python3 标准库和 Slurm、GNU coreutils。

submit_a09m310.sh                 分集群提交、参数校验、打印 UTC 和日志位置
setup_glu_coulomb_a09m310.py      统一文件名、格点、容差，从 GLU 自带模板生成输入
build_glu_a09m310.sh              Riker 计算节点离线编译双精度 FFTW 和 GLU，编译日志为 build.log
glu_coulomb_a09m310.sh/.py        Riker 作业与主程序，保存输入卡、二进制、glu.log、slices.csv
gauge_checks_a09m310.py           逐时间片 NumPy 检查，包含跨周期边界的时间 plaquette
frontier_ovr_a09m310.sh/.py       Frontier 作业与主程序。输出 frontier.json，使用私有 QUDA、CuPy 缓存
compare_glu_coulomb_a09m310.py    两台机器的测量对照，生成 summary.txt 与 theta_comparison.csv
compare_riker_scaling_a09m310.py  四档 CPU 耗时、加速比、核时和收敛检查
test_*.py                         小格点校验和错误输入测试
md5sums.txt                       上传内容完整性清单，不包含清单自身

Riker 直接执行原版 GLU。使用 COULOMB、FFTW 加速非线性 CG、GF_TUNE=0.08、
ACCURACY=14（默认内部阈值 1e-14）、MAX_ITERS=10000、RANDOM_TRANSFORM=NO，
SEED 取 cfg。MAX_ITERS 是每片每轮的上限，原版 GLU 可能续算或随机重启。
计时排除编译。只有日志确认 FACG、指定线程数、每片收敛、全内存写出且独立检查通过，
才把 fixed.partial.nersc 改名为 fixed.nersc，最后写入 riker.json。失败请查 build.log、
glu.log 和 .err。GLU 的进程退出码本身不足以确认成功。保留失败目录，重投会使用新目录。
NERSC_NCxNC 是双精度 3×3 全矩阵。GLU 的 NERSC 写入器固定写 ENSEMBLE_ID=ukqcd，
请按 riker.json、ENSEMBLE_LABEL、SEQUENCE_NUMBER 和原始 MILC 路径识别构型。

Frontier 用 [1,1,1,8] 网格分别读取同一个原始 MILC 和 GLU 的 NERSC。
仅在原始 MILC 上执行生产参数 fixingOVR，gauge_dir=3，Nsteps=80000，relax_boost=1.7，
tolerance=1e-12，reunit_interval=10，verbose_interval=500，stopWtheta=1。
三个场都由 QUDA 计算总、空间和时间 plaquette。读 NERSC 时保留 checksum 和 link_trace
检查，关闭重复的 CPU plaquette 通信。Riker 已按文件头独立核对 plaquette。
PyQUDA 对单精度 MILC 的读入包含重幺正化，GLU 读入完整矩阵后在写出前重幺正化。
这是生产读入流程与离线流程的对照。两者不会逐位一致。

3  如何判断结果
---------------

以 summary.txt 的 RESULT PASS/FAIL 和逐项检查为准。失败返回非零。
在 HYP 之前，对每个时间片 t 计算未预条件的三维散度
    D(x) = sum_i [U_i(x-i) - U_i(x)]，i 仅取 x,y,z
    Delta = traceless(D - D^dagger)
    theta(t) = sum_x Tr[Delta Delta^dagger] / (3 * 32^3)
theta_mean 为 96 片的均值，theta_max 与 worst_t 表示最差片。GLU 内部精度经过
Fourier 预条件，用于判断 GLU 自身收敛。跨程序比较一律使用上述独立复算值。

* 单精度原场与双精度固定场的 SU(3) 最大酉性及行列式误差限分别为 1e-5、1e-10。
* 固定前后各 plaquette 分量允许绝对差 1e-7。两端读同一个 GLU 文件时，
  plaquette 与空间链迹均允许差 1e-10，逐片 theta 最大差不超过 max(1e-20, 1e-7*theta_max)。
* 两种固定场的平均 theta 都要比原场小且不超过生产跳过阈值 2e-6，空间链迹不应下降。
  是否达到更严格的 1e-12 目标单列报告，须同时看最差片和超目标片数。
  两种算法可能找到不同的 Gribov 副本，不要求两套固定后的链、theta 或空间链迹相等。
* Riker 分别给出固定耗时、含 I/O 的 GLU 进程耗时和含 NumPy 检查的总耗时。
  Frontier 报告所有 rank 最大耗时，MILC 读入 + OVR - NERSC 读入表示已有固定场时
  每次启动可能节省的 Frontier 秒数。首次 QUDA 调优、文件缓存和硬件不同都会影响计时。

4  验证范围及源码
-----------------

已在本机用合成 SU(3) 链验证 MILC/双精度 NERSC 往返、校验码、坏输入、时间片顺序、
原版 GLU 收敛日志及比较门槛。macOS 试编译使用 Apple Clang、OpenMP、FFTW 以及
适配 macOS 的编译参数。与 a09 同尺寸的合成 32^3×96 场，96 片收敛，平均 theta
约 9.10e-16，三种 plaquette 分量最大变化约 1.29e-11。此结果只验证程序和数组尺寸。
另用 4^3×96 的合成场在本机 8 个 CPU MPI 进程上运行项目 pyquda_io 读回，
逐片 theta 与 NumPy 结果相符。使用 macOS MPICH 4.3.2 的 CPU Sendrecv_replace
在额外计算 plaquette 时曾中断，现用 QUDA 负责 Frontier 的 plaquette 核对。
本地以模拟的 Slurm 命令验证提交、错误集群/缺文件拦截和两步衔接，未向集群提交。
本地用 e.204 的相对软链接、带有效头的 905969760 字节稀疏文件验证提交前检查。
断链、权限不足、长度差 1 字节和错误文件头均被拦截。稀疏文件仅用于预检。
在本机的 4^3×8 合成场上，原版 GLU 以 16、32、64、128 个 OpenMP 线程均能运行，
每档记录 140 次迭代，8 片都收敛。这是超额线程的功能检查，不能预测 Riker 的速度。
四档核数另用模拟绑定、模拟耗时检查单轮、三轮、缺失或失败步骤、Frontier 选档与汇总。
没有在 Riker 测过四档实际耗时、跨 NUMA 扩展性或 Linux 线程绑定。
未验证 Riker 的 Linux GCC 构建、真实 MILC 文件、Frontier ROCm 多卡及各自耗时。
本测试只检查规范固定，不能证明物理观测量在统计误差内等价。

在有 Python 和 NumPy 的环境下可执行以下命令。若 GLU_BIN 未设置，将跳过原生小场测试。
请只在本地或已分配的计算节点运行线程测试。
    python3 -B -m unittest -v test_gauge_checks_a09m310 test_glu_coulomb_a09m310 test_riker_scaling_a09m310
    GLU_BIN="$BASE/riker/$R/GLU" python3 -B -m unittest -v test_glu_coulomb_a09m310

vendor/GLU 是 https://github.com/RJHudspith/GLU 的上游源码，
commit c159bbfd92f1d7f42e0c70b3c283b98ace43d12d，许可见 vendor/GLU/COPYING。
Mac 文件系统大小写不敏感，保留 ChangeLog，省略同名空文件 Changelog。计算源码未修改。
vendor/fftw-3.3.10.tar.gz 是 FFTW 原始发布源码（含 COPYING），构建脚本自动校验 SHA256。
来源 https://fftw.org/fftw-3.3.10.tar.gz 。计算节点不需要联网，也无需手工解包。
