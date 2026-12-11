@echo off
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t0 /TR "cmd /c start \"\" /wait /affinity 4 D:\brdeh\shard.cmd 0"
schtasks /Run /TN brdeh_t0
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t1 /TR "cmd /c start \"\" /wait /affinity 10 D:\brdeh\shard.cmd 1"
schtasks /Run /TN brdeh_t1
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t2 /TR "cmd /c start \"\" /wait /affinity 40 D:\brdeh\shard.cmd 2"
schtasks /Run /TN brdeh_t2
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t3 /TR "cmd /c start \"\" /wait /affinity 100 D:\brdeh\shard.cmd 3"
schtasks /Run /TN brdeh_t3
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t4 /TR "cmd /c start \"\" /wait /affinity 400 D:\brdeh\shard.cmd 4"
schtasks /Run /TN brdeh_t4
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t5 /TR "cmd /c start \"\" /wait /affinity 1000 D:\brdeh\shard.cmd 5"
schtasks /Run /TN brdeh_t5
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t6 /TR "cmd /c start \"\" /wait /affinity 4000 D:\brdeh\shard.cmd 6"
schtasks /Run /TN brdeh_t6
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t7 /TR "cmd /c start \"\" /wait /affinity 10000 D:\brdeh\shard.cmd 7"
schtasks /Run /TN brdeh_t7
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t8 /TR "cmd /c start \"\" /wait /affinity 40000 D:\brdeh\shard.cmd 8"
schtasks /Run /TN brdeh_t8
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t9 /TR "cmd /c start \"\" /wait /affinity 100000 D:\brdeh\shard.cmd 9"
schtasks /Run /TN brdeh_t9
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t10 /TR "cmd /c start \"\" /wait /affinity 400000 D:\brdeh\shard.cmd 10"
schtasks /Run /TN brdeh_t10
schtasks /Create /SC ONCE /ST 00:00 /F /TN brdeh_t11 /TR "cmd /c start \"\" /wait /affinity 1000000 D:\brdeh\shard.cmd 11"
schtasks /Run /TN brdeh_t11
