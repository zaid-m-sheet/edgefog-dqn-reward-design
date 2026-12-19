# Alibaba trace excerpt

`trace_alibaba.py` expects `data/alibaba2018_batch_task_first20000.csv`, which holds two columns
(`start_time`, `duration`). These are the first 20,000 terminated tasks of `batch_task.csv` in
cluster-trace-v2018, sorted by start time. The file is not included here, because the trace is
distributed by its publisher.

To rebuild it:

1. Download `batch_task.tar.gz` of cluster-trace-v2018 (links in
   https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md) and unpack it.
2. From `code/`, run `python trace_alibaba.py --rebuild path/to/batch_task.csv`.
3. Check the result: SHA-256 of the file used in the paper is
   `5ae16edb8bf7cf2deeeee200c01abc0d6db55df441bbb44cbe8c33c9390eed18`
   (`sha256sum data/alibaba2018_batch_task_first20000.csv`, or `certutil -hashfile <file> SHA256` on Windows).
