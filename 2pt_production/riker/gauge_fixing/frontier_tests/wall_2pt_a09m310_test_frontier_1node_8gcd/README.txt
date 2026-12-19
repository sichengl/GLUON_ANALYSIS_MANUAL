Frontier | milca09m310_32c96 | stream e | cfg 204 | Riker 239951 cpu64/trial1
============================================================================

目的
----
在同一原始 MILC 构型上比较 PyQUDA 的零动量壁源两点函数。固定源时间 t_src=0，
不做 boosted Gaussian smearing，不对 96 个时间片作折叠。每组独立启动八个 MPI rank，
每 rank 对应一个 GCD，固定网格 [1,1,1,8]。每组各解 12 个 wall RHS 和 12 个点源 RHS。

  raw  读取原始场，不做库仑规范固定。保留 PyQUDA 对单精度 MILC 的读入重幺正化。
  glu  直接读入 Riker 239951 的 64 核第 1 次双精度 NERSC 输出，不再规范固定。
  ovr  重新读取原始场，在未 HYP 的链上按当前生产参数调用 QUDA fixingOVR。
       gauge_dir=3，最多 80000 步，omega=1.7，theta=1e-12，每 10 步重幺正。
       与旧日志 6005279 的 25000 步上限不同。

三组先测未 HYP 的 theta、空间链迹、幺正性和 plaquette，再统一做 1 步四向 HYP
(0.75,0.6,0.3)。这是 a09m310 的价夸克作用量设置。时间反周期，Wilson-Clover
m=-0.05138，cSW=1.04243，tol=1e-8，maxiter=1000，mrhs=12，MG blocks
[[4,4,4,4],[2,2,2,2]]。每组独立建立多重网格。QUDA 可能按粗格时间尺寸调整 block。

运行
----
1. Mac 上传独立文件夹，不需要重新传输 gauge。

    cd /Users/mcp3270/Desktop/GLUON_ANALYSIS_MANUAL/2pt_production/riker/gauge_fixing/tests
    T=wall_2pt_a09m310_test_frontier_1node_8gcd
    scp -r "$T" sicheng@frontier.olcf.ornl.gov:/lustre/orion/lgt132/scratch/sicheng/

2. 在 Frontier 登录节点检查输入并申请一次 30 分钟交互分配。只读取清单和文件头。
   检查失败不申请。使用普通 batch 分区，1 节点，不提交其他作业。

    T=wall_2pt_a09m310_test_frontier_1node_8gcd
    cd "/lustre/orion/lgt132/scratch/$USER/$T" &&
    bash wall_2pt_a09m310.sh check &&
    echo "Frontier | lgt132 | milca09m310_32c96 | e cfg204 | raw glu ovr | 1 node 8 GCDs | t0=0 | 00:30:00 | $PWD/wall_2pt_a09m310.sh | $(date -u +%FT%TZ)" &&
    salloc -A lgt132 -p batch -N 1 -J wall_a09_e204 --time=00:30:00

3. 看到 Granted job allocation 后执行。不要手工在登录节点启动 Python 主程序。

    T=wall_2pt_a09m310_test_frontier_1node_8gcd
    cd "/lustre/orion/lgt132/scratch/$USER/$T" &&
    bash wall_2pt_a09m310.sh all

   all 按 raw、glu、ovr 顺序跑。第 2 组后立即写 pair/，第 3 组后写 all/。
   若只需要原始场和 GLU 两组，用 pair 代替 all。二选一，已有作业目录不会覆盖。
   启动器加载站点环境时会保留 Lmod 诊断。旧 cray-python 的报错不一定意味着 myenv
   不可用。加载完成后恢复严格错误处理，先用相同绑核参数探测 8 个 rank 的 PyQUDA、
   CuPy 和 GPU 可见性，每个 rank 需恰好看到一个 GCD。输出在 probe.log。
   出现 GPU PROBE PASS 后才启动 raw。令 srun 使用 --input=none，避免读取终端后续输入。

   若环境探测失败，先确认当前分配没有活动的数值计算步骤，检查 probe.log、session.log
   及剩余时间。修复环境后，在最新上传目录中执行一次下列命令即可另起一次尝试。
   已有计算正在进行时请勿再启动。无需重新申请该交互分配。

    squeue -j "$SLURM_JOB_ID" -o "%.18i %.12T %.10L"
    squeue --steps -j "$SLURM_JOB_ID"
    bash wall_2pt_a09m310.sh all --retry

   --retry 要求同一分配的原目录已存在，并拒绝与活动的数值步骤重叠。
   它会从头计算所选组，保留旧日志和结果；不能只补做 OVR。新目录是本作业目录下的
   retry.XXXXXX。请记录脚本打印的 RUN=...，后续取结果时使用这个具体路径。
   终端显示当前阶段和汇总，step.log 包含完整求解日志。正常首次运行结束后可执行：

    RUN="/lustre/orion/lgt132/scratch/$USER/gauge_fixing/$T/$SLURM_JOB_ID"
    echo "$RUN"
    cat "$RUN/all/summary.txt"
    exit

   若选择 pair 则看 pair/summary.txt。exit 释放交互分配。记录 allocation ID 以便取回结果。
   若交互超时，先检查已写入的 pair/、各组 step.log、result.json 和 step.ok。
   只要两组各自的 step.ok 均存在，可以单独重做小数据汇总，无需再次反演。
   例如，在设备的 Python+NumPy 环境或下载完整运行目录后，在目录中运行
   python3 -B compare_wall_2pt_a09m310.py . pair
   需要 all 时，三个组均需有 step.ok。汇总会重新生成对应子目录下的报告。
   如果在重试目录内检查，应当在下方下载命令的 $J 和 all 之间也加上 retry.XXXXXX。

4. 在 Mac 终端取回三组对照结果。把 J 改为 Frontier 的交互作业号。
   下面的目标目录在 Downloads，包含报告、逐时间片数据和残差，不含缓存或传播子。

    J=替换为本次Frontier作业号
    T=wall_2pt_a09m310_test_frontier_1node_8gcd
    scp -r "sicheng@frontier.olcf.ornl.gov:/lustre/orion/lgt132/scratch/sicheng/gauge_fixing/$T/$J/all" "$HOME/Downloads/wall_a09_$J"

   打开 report.html 查看六幅图和关键时间片读数。两组版将远程路径末尾的 all 换成 pair。

输入、环境和目录
----------------
原始 MILC
/lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge/l3296f211b630m0074m037m440e.204
MILC 校验码 fb82ed17 和 e4dc8b96。允许软链接。
固定场来自
/lustre/orion/lgt132/scratch/$USER/gauge_fixing/glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd/riker/239951/cpu64/trial1/fixed.nersc
同时检查该目录的 riker.json、step.ok 和上层 scaling.json。预检不替代实际 MPI 全文件校验。
保留默认 checksum 和 NERSC link_trace 检查，用 QUDA 复算 plaquette 并与 Riker 核对。

环境沿用 /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh。
所有测量、日志、临时文件和调优缓存均写在 Orion scratch 作业目录。若正式 tunecache.tsv
存在则复制一份，仅使用私有副本。QUDA_ENABLE_P2P=0，禁用 GDR。新进程依次共用私有缓存，
首次调优和文件缓存会影响计时，不能用三个步骤总耗时直接判断算法速度。
每个分支保留 gauge.json、wall.npz、correlators.npz、result.json、step.log 和 step.ok。
只保存零动量收缩结果，不写大传播子，不覆盖原场或生产数据。

结果检查
--------
summary.txt 显示各组 theta_mean、最差时间片和 theta(t0)、归一化空间链迹、幺正性、
HYP 前后各 plaquette、反演残差、计时、代表性 pion 读数和相对 L2 差。
comparison.csv 保存全部 96 个时间片、差值、pion 比值和未折叠的 pion 有效质量。
residuals.csv 记录逐列 QUDA true residual，检查每组 24 列。report.html 为离线 SVG 报告。

pion_wl     壁源、局域汇。先对各格点传播子取模平方，再对空间和自旋颜色求和。
pion_ww     壁源、壁汇。先对空间相干求和，再取模平方并求和自旋颜色。
proton_wl   壁源、局域汇。C gamma5，固定正宇称投影 (1+gamma4)/2，保留复数。
            图展示前半程实部，L2 比较前半程复数。后半程不作宇称替换或反号。
pion_point  原点点源、局域汇、零动量空间求和，作为规范不变的对照。

各个通道均未作体积归一化。只在同一通道内比较不同规范场。pion 有效质量使用
acosh((C(t-1)+C(t+1))/(2 C(t)))，不在实数定义域内或端点时留空。
两组差值使用 A-B，pion 比值使用 A/B。图中的对称相对差定义另标在图内。
三组对比包含 GLU/raw、OVR/raw、GLU/OVR。相对 L2 为 norm(A-B)/norm(B)。

每片 theta 根据未预条件、去迹的空间散度直接计算。固定后 theta_mean 超过 2e-6
会按生产门槛停止；1e-12 是单独报告的目标。各 plaquette 分量相差 1e-7 或点源 pion
相对 L2 超过 1e-5 是需要复核的诊断信号。后一阈值是本测试的经验检查值。
未固定场上的普通壁源依赖规范。GLU 和 OVR 也可能到达不同的 Gribov 副本，因此不要求
壁源结果逐点相等。单个构型、单个源时刻不能确定系综偏差，也没有验证生产 Gaussian 源。

文件和验证
----------
setup_wall_2pt_a09m310.py       固定参数与输入检查，登录节点只需 Python 标准库
wall_2pt_a09m310.sh/.py         已分配节点内启动、三种场处理、求逆、时间拼接及输出
wall_contractions.py            NumPy/CuPy 收缩，按时片奇偶分块
compare_wall_2pt_a09m310.py     检查求解残差并生成汇总和 CSV
plot_wall_2pt.py                离线报告，无需 matplotlib
test_wall_*.py                  CPU 小数据、坏输入、独立收缩参考式和汇总测试
md5sums.txt                     上传校验清单
本地测试命令为 python3 -B -m unittest -v test_wall_contractions test_wall_2pt_a09m310
已对照项目 PyQUDA 源码和 a09 生产参数。本机用合成传播子核对两个 pion 汇和质子
两项 Wick 收缩，检查了输入头、残差判定、两组和三组报告。另有 24 个 Slurm、MPI、
PyQUDA 模拟场景通过，包括环境脚本中途返回非零、探测失败、活动步骤拒绝重试、
独立重试保留原始日志、目录保护、步骤顺序和错误退出。Mac 模拟中将终端 tee
重定向替换成直接写 session.log。未在真实 Frontier 环境中测试
ROCm、多卡通信、MG 收敛、GLU 固定场和真实 2pt，不能保证 30 分钟内完成。
