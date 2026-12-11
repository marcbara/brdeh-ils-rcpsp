@echo off
set JULIA_DEPOT_PATH=D:\brdeh\depot
set JULIA_CONDAPKG_BACKEND=Null
set JULIA_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
cd /d D:\brdeh\repo
D:\brdeh\julia-1.11.9\bin\julia.exe --project=. --threads=1 --gcthreads=1 experiments/timing_campaign.jl analysis/v7/instances_all.txt %1 12 1:10 50000 D:/brdeh/out/full > D:\brdeh\out\log_s%1.txt 2>&1
