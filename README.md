# Power-imbalance characterization of multi-GPU LLM inference

Code for measuring and modelling the per-GPU power imbalance a voltage-stacked
8×H200 node would have to balance while serving DeepSeek-V4-Pro with vLLM
(tensor parallelism, TP=8).

- `inference_code/` — Slurm jobs and scripts that capture CUDA kernel traces
  (Nsight Systems), 20 Hz NVML power and NVLink counters.
- `pdn_circuit_code/` — analysis: kernel power model, all-reduce arrival skew,
  balancer sizing and the delivery-loss sweep. `vstack/` is the shared library.
- `results/` — fitted coefficients and summaries that downstream scripts read.

## Capture

Needs an 8×H200 node under Slurm, vLLM 0.26.0 in a Python 3.12 venv, Nsight
Systems 2026.1.3, about 1 TB free in `/tmp`, and Hugging Face access to
`deepseek-ai/DeepSeek-V4-Pro`.

```bash
cd inference_code && mkdir -p logs datasets
export VSTACK_TOOLBASE=/path/to/toolchain  # holds venvs/vllm and tools/nsys-2026.1.3; or set VENV and NSYS
cp /path/to/your/hf_token hf_token         # git-ignored
# place ShareGPT_V3_unfiltered_cleaned_split.json in datasets/
sbatch jobs/dsv4pro.sbatch                 # add your site's --account/--partition
```

| Job | Run |
| --- | --- |
| `dsv4pro` | q30/q60/q90 serving, standard prefill and decode |
| `dsv4pro_heavy`, `_heavy2`, `_heavy3` | q150, heavy prefill, heavy decode |
| `dsv4pro_perm` | reversed rank-to-GPU mapping |
| `dsv4pro_gpm` | all-reduce calibration and serving with 10 kHz hardware counters |
| `kernel_cal`, `burst_cal`, `nccl_cal` | kernel power calibrations |
| `phase_cal` | all-reduce skew control (the paper's run used 4 GPUs: `NEED_GPUS=4`, `NCCL_CAL_ARGS="--post-ms 1.5 --elem-sleep-ms 1.5"`) |
| `probe_meter`, `probe_gpm_overhead` | NVML meter response, counter-sampling overhead |

Each job writes to `inference_code/traces/<label>/`.

## Analysis

Python 3.14 with numpy 2.5, pandas 3.0 and matplotlib 3.11. Copy or link each
run directory to `artifacts/<label>/`, then run from `pdn_circuit_code/`. Usage is
in each script's docstring or `-h`. Rough order:

1. Calibrate: `analyze_kernel_calibration`, `analyze_nccl_cal`,
   `split_burst_windows` → `analyze_burst_cal` → `fit_kernel_weights`.
2. Validate: `price_transfer_heavy`, `analyze_meter_probe`,
   `analyze_gpm_overhead`, `analyze_gpm_cal`, `gpm_model`, `phase_xcheck`.
3. Locate the imbalance: `imbalance_causes`, `nvlink_rates` → `analyze_perm`,
   `arrival_skew`, `ring_skew*`, `analyze_phase_cal`.
4. Size the stack: `transient_cupti`, `sensitivity_sweep`, `headline_sweeps`.
5. Figures: `fig_*.py`.

## Data

The raw traces behind the paper (7.1 GB) are available on request; please open
an issue.

## Citation

If you use this work, please cite our paper:

```bibtex
@inproceedings{ochs2027pisa,
  title     = {{PISA}: Power Imbalance Characterization for a Voltage-Stacked Architecture},
  author    = {Ochs, Alex and Yoo, Sangmin},
  booktitle = {Proceedings of the Design, Automation \& Test in Europe Conference (DATE)},
  year      = {2027},
  address   = {Dresden, Germany},
  pages     = {TODO},
  publisher = {IEEE},
  doi       = {TODO}
}
```
