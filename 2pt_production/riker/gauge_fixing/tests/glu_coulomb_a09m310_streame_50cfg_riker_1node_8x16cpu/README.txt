Riker | milca09m310_32c96 | stream e | 204, 210, …, 498 | 50 构型
=================================================================

对未平滑的 MILC 链进行一次库仑规范固定，保存完整双精度 NERSC，供后续 Frontier
读取。不做 HYP、反演或 2pt。50 份全部使用同样的 16 线程设置，包括重新生成 cfg 204。
保留 239951 的原始基准及其他作业目录，不能把本批输出当成旧 OVR 断点对应的场。

资源与输入
----------
一个 Riker batch CPU 节点，独占 128 核。一个 srun 启动 8 个独立进程，每进程 16 核，
最多同时处理 8 个不同构型。worker r 处理列表中从零开始的 r、r+8、r+16 … 号位置。
每个进程处理 6 或 7 份。只提交一个作业，无 Slurm 数组。时限 02:00:00，满时 2 节点时。
每个构型有 600 秒上限（包括读写和质检）。单进程失败不阻止其余构型继续计算。

使用 Riker 已安装的 $HOME/software/GLU/riker/ready/bin/GLU、glu_config.h、GLU.sha256。
登录节点先校验，计算节点复制一次到作业目录并再次核对。无需重新编译或联网。
Python 3.9+ 与 NumPy 沿用 $HOME/riker_pack_venv/bin/python，可通过 RIKER_PYTHON 指定。
输入路径 /lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge/l3296f211b630m0074m037m440e.<cfg>
接受相对软链接。50 个原始场和 Home 二进制只读。提交目录、日志和输出都在 Orion scratch。
单份固定场 1.6875 GiB 加文件头，50 份约 84.38 GiB。建议先预留 100 GiB 以上的个人配额。
如需长期保留，请按项目数据保存策略归档；scratch 是工作空间。

一、Mac 上传
------------
    cd /Users/mcp3270/Desktop/GLUON_ANALYSIS_MANUAL/2pt_production/riker/gauge_fixing/tests
    T=glu_coulomb_a09m310_streame_50cfg_riker_1node_8x16cpu
    scp -r "$T" sicheng@riker.olcf.ornl.gov:/lustre/orion/lgt132/scratch/sicheng/

二、Riker 登录节点检查并提交
--------------------------
    T=glu_coulomb_a09m310_streame_50cfg_riker_1node_8x16cpu
    cd "/lustre/orion/lgt132/scratch/$USER/$T"
    bash glu_50cfg_a09m310.sh check

check 不占计算节点。检查 Home GLU、MD5、50 个文件头、尺寸、站点顺序和实际文件长度。
cfg 204 的 MILC 校验码必须与 Riker 239951 一致。任何输入缺失或同一路径重复均拒绝。
若想查看 GLU 输入卡，运行以下命令，不要把卡内的单个参数当成 shell 命令执行。

    OMP_NUM_THREADS=1 python3 -B setup_glu_50cfg_a09m310.py card --cfg 204

看到 HEADERS OK 后，只执行一次：

    bash glu_50cfg_a09m310.sh submit

脚本会复查输入、生成清单摘要、建日志目录并调用 sbatch --time=02:00:00。
原样打印调度器回显、UTC、配置、账户、资源和绝对路径。请保留 Job ID。
不要手工直接提交 _batch 分支。计算节点将重新核对摘要后写出 plan.json。

三、进度与验收
--------------
    T=glu_coulomb_a09m310_streame_50cfg_riker_1node_8x16cpu
    cd "/lustre/orion/lgt132/scratch/$USER/$T"
    J=替换为实际JobID
    BASE=/lustre/orion/lgt132/scratch/$USER/gauge_fixing/$T
    RUN=$BASE/runs/$J
    squeue -j "$J"
    tail -20 "$BASE/logs/glu50_$J.out"
    tail -12 "$BASE/logs/glu50_$J.err"
    python3 -B compare_glu_50cfg_a09m310.py "$RUN" --progress

完成后应看到 BATCH PASS | 50/50 validated、summary.json 中的 PASS 及 Slurm COMPLETED 0:0。

    cat "$RUN/summary.txt"
    wc -l "$RUN/manifest.csv" "$RUN/failed_cfgs.txt"
    TZ=UTC sacct -j "$J" -X -o JobID,State,Start,End,Elapsed,ExitCode

完整清单 CSV 含 1 行表头和 50 行数据，按真实 cfg 升序排列，失败清单为空。只有所有
构型均通过且各 rank 的 CPU 绑定不重叠才判整批通过。异常退出时可能没有最终汇总，
可用 --progress 查看现有完成标记。不要在登录节点对全部大文件做深度重验。
示例输出 $RUN/cfg204/fixed.nersc，附带 riker.json、coulomb.in、glu.log、step.log、
slices.csv 和 step.ok。主程序先写 fixed.partial.nersc，验收后改名，最后写 step.ok。
不要仅根据 .nersc 是否存在决定是否读取。Frontier 的 PyQUDA 可按以下方式读取：
    gauge = io.readNERSCGauge(str(filename), checksum=True, link_trace=True, plaquette=False)
生产使用前应同时读取 manifest.csv 和质检记录，在 QUDA 中复核 plaquette 和 theta。

四、失败与重试
--------------
在原作业结束后，确认失败构型及日志，必要时执行下面这一条命令。J 必须指向本包
前一轮作业，不能传入单构型基准 239951。

    bash glu_50cfg_a09m310.sh retry "$J"

使用新作业 ID，新建独立目录，不覆盖旧输出。原有 plan.json 与新输入、程序摘要
必须相同。仅复用有完整 step.ok、配置和输入卡匹配、成功日志、正确文件头且原始和固定
场的完整 SHA-256 都重新通过的记录。复用以硬链接保留同一份不可变 NERSC；请勿原地编辑。
缺失、超时、损坏或无法建立硬链接的项会在新目录重新运行。若之前连 plan.json
都未生成，或输入/程序已变更，修好后使用 submit 建全新批次。历史输出不自动删除。
重试记录的 FACG 时间为原始求解值，step_s 为这一次核验/运行开销。
未通过的记录在 failed_cfgs.txt 和 summary.json。每个失败目录保留 step.log、
failed.json 和可能生成的部分输出。

五、算法与检查
--------------
沿用 Riker 作业 239951 使用的双精度 FACG、GF_TUNE=0.08、ACCURACY=14、
MAX_ITERS=10000、SEED=cfg、RANDOM_TRANSFORM=NO。重幺正化和各参数见 GLU_PARAMETERS.txt。
1. 原始场：两个 MILC payload 校验码、有限性、SU(3) 误差 <=1e-5。
2. GLU 日志：核对 FACG、16 线程、参数、有效计时、完整的全部 96 个时间片和累计迭代数。
3. 固定场：核对 NERSC 头、维度、精度、真实 cfg 与标签、长度、校验码、链迹及 plaquette。
   ENSEMBLE_ID 是 GLU 硬编码的 ukqcd，构型身份看 ENSEMBLE_LABEL 和 SEQUENCE_NUMBER。
4. 使用未预条件的空间散度逐片独立复算 theta，按 QUDA 约定归一化到 3 × 空间体积，
   再对 96 个时间片求均值。要求 theta_mean <=1e-12 且比原场降低，报告 theta_max、
   worst_t 及超目标片数。固定场 SU(3) 误差 <=1e-10。三种 plaquette 绝对变化
   均不超过 1e-7，空间链迹不得降低超过 1e-7。保存原始与固定文件的完整 SHA-256。
5. BATCH PASS 是规范场数值检查，不等价于墙源两点函数与 OVR 的统计一致性。

六、文件与本地验证
------------------
glu_50cfg_a09m310.sh             预检、提交、调度、重试和自动汇总
setup_glu_50cfg_a09m310.py       输入清单、构型范围及 GLU 参数
glu_50cfg_a09m310.py             8 路任务分配、调用 Home GLU、校验和发布
gauge_checks_a09m310.py          NumPy 逐片校验
compare_glu_50cfg_a09m310.py     进度与整批验收、manifest.csv、summary.txt/.json
GLU_PARAMETERS.txt                运行参数、编译开关、重幺正化的源码说明
test_*.py 和 md5sums.txt         单元测试和上传清单

本地以真实 GLU 和 4³×8 合成输入测试。模拟 Slurm 的 8 个 worker 顺序处理 50 个小场，
人为损坏一份输入，首轮只通过 49 个，修复后重试复用 49 份并重算 1 份，通过 50/50。
另测了软链接、坏校验、缺片、超时和不重复覆盖。没有提交集群作业，没有在 Riker 实测
8 路并发速度、真实的 50 份输入及 Orion 当前配额。本机或计算节点可用以下命令运行测试：
    python3 -B -m unittest -v test_gauge_checks_a09m310 test_glu_50cfg_a09m310
设置 GLU_BIN 后会额外执行一次两线程小格点测试，不要在登录节点运行线程测试。
