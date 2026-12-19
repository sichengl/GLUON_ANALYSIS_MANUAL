Riker 简版库仑规范固定 | milca09m310_32c96 | stream d、e
====================================================

直接调用 $HOME/software/GLU/riker/ready/bin/GLU，使用 $HOME/riker_pack_venv/bin/python
和 NumPy。程序、输入卡生成、数值检查和提交各自独立，不依赖旧测试目录，不编译。
一个 batch 节点，8 个独立进程，每进程 16 个 OpenMP 线程，同时最多处理 8 个构型。
输入为未平滑的 MILC 链，输出为完整双精度 NERSC，不做 HYP 或反演。

1. Mac 整目录上传

    cd /Users/mcp3270/Desktop/GLUON_ANALYSIS_MANUAL/2pt_production/riker/gauge_fixing
    T=gauge_fixing_production
    scp -r "$T" sicheng@riker.olcf.ornl.gov:/lustre/orion/lgt132/scratch/sicheng/

2. Riker 登录节点检查与提交

    T=gauge_fixing_production
    cd "/lustre/orion/lgt132/scratch/$USER/$T"
    bash glu_simple.sh check 204 246

默认使用 stream e。确认 headers OK 且 First output 路径正确后，提交前 8 个构型。

    bash glu_simple.sh submit 204 246

若要处理 stream d，在检查和提交命令前都指定 GLU_STREAM=d。

    GLU_STREAM=d bash glu_simple.sh check 204 246
    GLU_STREAM=d bash glu_simple.sh submit 204 246

当前只配置了 milca09m310_32c96。GLU_STREAM 只接受 d 或 e，同时决定 MILC 文件名、
输入卡和 NERSC 的构型标签、结果目录及日志目录。未设 GLU_STREAM 时沿用 e。
起止编号都包含，步长为 6。check 仅检查程序和输入头，不提交。submit 会先做同样的
检查，再用 sbatch --time=02:00:00 提交一份作业，保留原始回显。不要在登录节点运行主程序。
不写编号时默认 204 到 498 共 50 份。也可改为 504 798 处理后续 50 份。
只复检当前 ensemble 和 stream 目录下的结果。旧目录和作业 240061 的数据保持原位。
新路径下还没有结果时，指定旧编号会重新计算。
每份约 1.6875 GiB，8 份约 13.5 GiB，50 份约 84.4 GiB。大批次请按时限和配额分段。

3. 保存路径与检查

每个构型的固定场保存在以下位置。

    /lustre/orion/lgt132/scratch/$USER/gauge_fixing_production/<ensemble>/stream_<stream>/cfg<编号>/fixed.nersc

以下示例检查 stream e 的 cfg204。检查 stream d 时将 STREAM 改为 d。

    J=替换成实际作业号
    STREAM=e
    BASE=/lustre/orion/lgt132/scratch/$USER/gauge_fixing_production/milca09m310_32c96/stream_$STREAM
    tail -20 "$BASE/logs/$J.out"
    tail -10 "$BASE/logs/$J.err"
    TZ=UTC sacct -X -j "$J" -o JobID,State,Start,End,Elapsed,ExitCode

每份显示 PASS（新计算并通过）或 SKIP（之前已完成且复检通过）。最终应有 BATCH PASS
及 Slurm COMPLETED 0:0。失败项报告 FAIL，其他构型继续，整份作业返回非零。
作业结束后，可用相同范围重投。已发布但复检失败的目录不会被覆盖，需先人工检查和移走。
同一 stream 内避免并发提交重叠范围。作业副本及未通过检查的中间结果保留在 $BASE/runs/$J/。

    ls -lh "$BASE/cfg204/fixed.nersc"
    cat "$BASE/cfg204/checks.json"

每个成功目录含 fixed.nersc、coulomb.in、glu.log、checks.json。仅在通过全部检查后，
才将整个构型目录移到 $BASE/cfg编号/。checks.json 记录 ensemble、stream、cfg 和作业号，
其中的 plaquette 顺序为空间、时间。
Frontier 可在初始化 PyQUDA 后用 io.readNERSCGauge 读 fixed.nersc。

4. 参数和校验

setup_glu_simple.py     路径、范围和参数。用 GLU 自带模板生成完整输入卡。
glu_simple.py           按 rank 分配编号、直接运行 Home GLU、检查收敛、发布结果。
compare_glu_simple.py   独立复算与文件校验。
glu_simple.sh           预检、提交和 8×16 核并行。
md5sums.txt             上传完整性校验。

沿用原 FACG，GF_TUNE=0.08，ACCURACY=14，MAX_ITERS=10000，每个构型的 SEED 为自身
编号，RANDOM_TRANSFORM=NO。每个 GLU 子进程限时 600 秒，原版 GLU 自行处理重幺正化。
核对 96 片收敛记录和实际线程数。检查格式、长度、构型标识、MILC 双校验码、NERSC 校验码、
有限性以及 SU(3) 最大幺正和行列式误差（原场 1e-5，固定场 1e-10）。
独立复算所有时间片未预条件的空间散度 theta，均值要求 <=1e-12，另存最大值和逐片值。
复算含周期边界的空间及时间 plaquette，固定前后分量最大绝对差要求 <=1e-7。

离线验证使用本机 GLU、4³×8 合成场和模拟 Slurm 任务（8 个进程，每个 2 线程）。
stream d 和 e 各 50 个同编号构型均分开保存，逐份独立核对了 theta(t) 与 plaquette。
重跑全部复检并跳过。修复损坏输入后仅补算缺失项，损坏或混用其他 stream 的结果会报错并保留原文件。
未在 Riker 实际运行简版，未测真实 8×16 核吞吐量。之前的生产批次使用的是旧版。
