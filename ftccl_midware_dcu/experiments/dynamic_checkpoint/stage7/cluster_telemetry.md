# 阶段七 Cluster Manager 遥测发布

将当轮采集文件按 Slurm 节点名放在 `CAPTURE_ROUND/<node>/`，待全部节点完成后运行一次发布。训练运行期间可用新的采集目录再次发布到同一个测试 `WORK_DIR`。每个 `WORK_DIR` 使用一个发布进程，多次采集使用不同的秒级时间戳。

| 文件 | 内容 |
| --- | --- |
| `hy-smi.txt` | `hy-smi -P -u --showmemuse --showmemavailable --json` 的 stdout |
| `free.txt` | `LC_ALL=C free -m` 的 stdout |
| `scontrol.txt` | 对该节点执行 `scontrol show node` 的 stdout，可省略 |
| `nhc.txt` 与 `nhc.exit` | 已审查、受监督运行的 NHC stdout 和数字退出码，可省略 |
| `captured_at.txt` | 采集完成的 Unix 时间，可省略 |

可用 `hy-smi.exit`、`free.exit`、`scontrol.exit` 保存对应命令的退出码。NHC 必须有退出码 0 和一条明确的 `[CHECK RESULT]:`。节点健康依据原生解析器判定。采集时间使用本轮最晚的文件修改时间和完成时间，向上取整到秒。`TZ` 应与 FTCCL 配置的 Cluster Manager 时区一致。

```bash
TZ=Asia/Shanghai python3 publish_cluster_telemetry.py \
  --cm-source "$CM_SOURCE" --captures "$CAPTURE_ROUND" --work-dir "$WORK_DIR"
```

`CM_SOURCE` 包含经过审查且 SHA-256 一致的 `fault_detection.py` 和 `nhc_monitor.py`。发布器直接执行这两份源码中选定的原生解析和序列化方法。它只读取本轮采集、写入测试 `WORK_DIR`，生成适配器读取的 `workspace/hw_detail/`、`workspace/hw_summary.json` 和有证据时的 `workspace/node_status.json`。`stage7-telemetry.jsonl` 记录输入路径、哈希和发布结果。归档时一并保留原始采集目录。

从本目录运行以下检查。该检查使用临时目录写入可控样例，验证原生写入、适配器回读及缺失数据处理。样例来源标为 `controlled_fixture`。

```bash
PYTHONDONTWRITEBYTECODE=1 python3 check_cluster_telemetry.py "$CM_SOURCE"
```
