# Windowed CuSum：基于 Sentinel-1 时间序列的巴沙木人工林轮伐监测

<p align="center">
  <a href="configs/requirements-reproduce.txt"><img src="https://img.shields.io/badge/Python-3.12_tested-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12 tested"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Software-1.0.0-blue" alt="Software version 1.0.0"></a>
  <a href="https://github.com/ottoKae/windowed_CUSUM_balsa/actions/workflows/ci.yml"><img src="https://github.com/ottoKae/windowed_CUSUM_balsa/actions/workflows/ci.yml/badge.svg?branch=main" alt="Public source checks"></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code_license-MIT-green" alt="Code license: MIT"></a>
  <a href="DATA_LICENSE"><img src="https://img.shields.io/badge/Data_license-CC_BY--NC--SA_4.0-green" alt="Data license: CC BY-NC-SA 4.0"></a>
  <a href="https://doi.org/10.5281/zenodo.24223182"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24223182.svg" alt="Data DOI: 10.5281/zenodo.24223182"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="manuscript_JAG/main.pdf">论文</a> · <a href="manuscript_JAG/supplementary.pdf">补充材料</a> · <a href="https://doi.org/10.5281/zenodo.24223182">数据集 V1.0.0</a>
</p>

## 项目简介

如何从多年雷达观测中识别同一片人工林的重复采伐，并重建林分的采伐历史？本项目以厄瓜多尔巴沙木人工林为例，利用固定 30 m 像元的 Sentinel-1 月度时间序列，连接像元变化检测、林分事件汇总与事件内部的空间时序差异。

本仓库提供论文 *Mapping rotational harvesting from decadal Sentinel-1 time series with windowed CuSum: A case study of Ecuadorian balsa plantations* 的方法代码、运行入口、汇总结果和论文材料。真实数据通过 Zenodo 单独发布。

## 方法概览

**Sentinel-1 月度序列 → Windowed CuSum 像元检测 → TDA 林分事件汇总 → 条件性 STP 空间时序分区**

[![Figure 2：Windowed CuSum、TDA 与 STP 方法流程](docs/assets/figure02_workflow.png)](manuscript_JAG/figures/fig02_workflow.pdf)

*Figure 2｜方法流程。局部窗口中的变化检测给出像元响应日期；TDA 将林分内错时发生的像元响应汇总为采伐事件；STP 描述同一事件内部的空间时序差异。点击图片查看原始 PDF。*

- **Windowed CuSum**：在移动的局部时间背景中检出负向后向散射变化，使同一像元能够记录多次响应。
- **Temporal Detection Aggregation（TDA）**：依据固定的像元与林分对应关系，将像元检测汇总成林分事件及其时间范围。
- **Spatial Timing Partitioning（STP）**：在满足条件的事件内部划分响应时间不同的空间分组；这些分组不增加林分的采伐次数。

具体定义、默认参数和代码入口见[算法说明](docs/ALGORITHM.md)。

## 主要结果

### 全国采伐格局

[![Figure 6：厄瓜多尔全国巴沙木采伐格局](docs/assets/figure06_national_harvest_patterns.png)](manuscript_JAG/figures/fig07_national_harvest_patterns.pdf)

*Figure 6｜2017—2025 年厄瓜多尔巴沙木采伐格局。展示行政区采伐事件数量、10 km 六边形内的采伐间隔中位数、不同气候区的间隔分布，以及全国季度变化。点击图片查看原始 PDF。*

全国应用覆盖 3,364 个可评价林分，形成 6,303 条 TDA 事件报告，可用于分析重复采伐的空间分布与时间节律。

### 林分采伐历史与事件内时序差异

[![Figure 7：林分采伐历史与事件内部的空间时序差异](docs/assets/figure07_stand_harvest_histories.png)](manuscript_JAG/figures/fig06_stand_harvest_histories.pdf)

*Figure 7｜林分采伐历史。各组面板依次展示像元最近检测月份、逐月响应像元数量与 TDA 事件范围，以及事件内部的 STP 时序分组。点击图片查看原始 PDF。*

林分报告保留像元检测与事件之间的对应关系，既呈现同一林分的重复采伐，也呈现同次事件内部响应时间的空间差异。

### Detector 逐步组件消融

在相同 TDA 汇总与评价规则下，依次加入像元检测器的组成环节。下表对应论文 Table 3，指标在**林分事件层面**计算。

| 累积配置 | Precision | Recall | F1 | 相邻采伐对恢复率 |
|---|---:|---:|---:|---:|
| 全时段 CuSum | 0.810 | 0.531 | 0.641 | 18.0% |
| ＋局部窗口 | 0.429 | 0.952 | 0.592 | 93.4% |
| ＋决策区间准入 | 0.538 | 0.946 | 0.686 | 91.7% |
| ＋负向变化筛选 | 0.538 | 0.946 | 0.686 | 91.7% |
| ＋置换检验筛选 | 0.782 | 0.901 | **0.837** | 83.9% |

评价包含 459 个参考林分、1,049 条采伐记录和 590 对相邻采伐。每一行在上一行基础上加入一个组件；相邻采伐对恢复率表示一对参考采伐均被匹配的比例。林分内采用一对一匹配，判定 TDA 首末响应日期范围是否与参考月份 ±1 个月重叠。

局部窗口提高了重复采伐的检出能力，后续筛选改善了精确率与召回率的平衡。完整数值和增量效应区间见[消融结果 CSV](results/summary/table03_components.csv)与[相邻配置比较](results/summary/table03_adjacent_effects.csv)。

## 快速开始

建议在独立的 Python 3.12 环境中运行。获取仓库后，在仓库根目录安装依赖并执行合成示例：

```sh
git clone https://github.com/ottoKae/windowed_CUSUM_balsa.git
cd windowed_CUSUM_balsa
python -m pip install ".[io,validation]" -c configs/requirements-reproduce.txt
python scripts/run_current_pipeline.py --output .test-tmp/first-demo
```

该示例无需下载真实数据，运行实际的 detector、TDA 和 STP，预期产生 **72 条像元检测、2 条 TDA 事件报告和 4 个 STP 分组**。查看输出目录中的 `summary.json`、`pixel_detections.csv`、`tda_events.csv` 和 `stp_groups.csv`。再次运行时使用新的输出目录。

## 数据获取与论文结果复现

GitHub 提供代码、论文图件和汇总结果；[Zenodo V1.0.0](https://doi.org/10.5281/zenodo.24223182) 提供林分边界、采伐参考记录、月度 VV/VH 数组及冻结结果。

参考样本复现需要下载 `balsa_stands_references_V1.0.0.zip`、`balsa_reference_STS_V1.0.0.zip` 和 `balsa_results_replay_V1.0.0.zip`，统一解压到 `data/local/zenodo/`。各压缩包会合并为同一个 `dataset/` 目录。全国重放另外需要 `balsa_national_STS_V1.0.0.zip`。

在仓库根目录运行参考样本检测与评价：

```sh
python scripts/run_current_pipeline.py --input-dir data/local/zenodo/dataset/timeseries/reference_stands --output runs/reference-replay --workers 4 --stp-replay data/local/zenodo/dataset/reproduction/stp_replay
python scripts/experiments/evaluate_reports.py --references data/local/zenodo/dataset/references/harvest_events.csv --reports current runs/reference-replay/tda_events.csv --draws data/local/zenodo/dataset/reproduction/bootstrap_draws.npy --output runs/reference-score
```

默认 detector 使用 VV、36 个月背景窗口、居中的 12 个月决策区间、12 个月步长及 0.025 的置换检验阈值。上述命令使用发布的 STP 重放输入和 bootstrap 抽样记录；评价结果应对应消融表最后一行。

仅核查公开汇总表时，可运行：

```sh
python scripts/experiments/check_published_results.py
```

全国重放方法见[数据使用说明](dataset/README.md)。完整输入约定、测试与重放设置见[复现指南](docs/REPRODUCIBILITY.md)；部分历史实验及原样重建论文图件还需要各自记录的源数据或排版素材。

## 输入与输出：应用到自己的数据

当前入口接收已经完成预处理的月度像元序列。输入目录需要以下三个文件：

| 文件 | 内容 |
|---|---|
| `units.csv` | 固定像元标识、轨道/网格标识及原生行列号；行顺序与数值数组一致 |
| `membership.csv` | 每个像元所属的林分及原始记录索引 |
| `monthly_vv.npy` | 以 dB 为单位的 VV 数组，形状为“像元数 × 126 个月”，缺测为 `NaN` |

当前接口固定使用 **2016 年 1 月至 2026 年 6 月**的月历，报告期为 **2017—2025 年**。输入须符合既有流程的轨道选择与观测有效性规则；字段及行序要求见[输入格式说明](docs/REPRODUCIBILITY.md#supplied-pixel-inputs)。

```sh
python scripts/run_current_pipeline.py --input-dir data/local/my_inputs --output runs/my_application
```

主要输出如下：

| 文件 | 含义 |
|---|---|
| `pixel_detections.csv` | 通过检测与筛选的像元响应日期 |
| `tda_events.csv` | 林分事件、首末响应日期及支持信息 |
| `stp_groups.csv` | 林分事件内部的空间时序分组 |
| `stand_summary.csv` | 林分事件数量和观测完整性状态 |
| `stand_monthly_observation.csv` | 林分逐月响应、可观测但未检出、未知等状态 |
| `summary.json` | 本次运行的计数与设置摘要 |

观测不足的林分保留相应状态；结果中的事件数量应结合观测覆盖解释。

## 代码与文档导航

| 入口 | 内容 |
|---|---|
| [算法说明](docs/ALGORITHM.md) · [源码导航](src/README.md) | Detector、TDA、STP 的定义与实现入口 |
| [仓库目录与脚本关系](docs/REPOSITORY_GUIDE.md) | 文件夹职责、调用关系及公开测试／研究测试边界 |
| [运行与复现](docs/REPRODUCIBILITY.md) | 输入格式、评价规则、重放与测试 |
| [实验索引](scripts/experiments/README.md) | 组件消融、参数敏感性与对照方法 |
| [结果表](results/README.md) | 论文汇总结果及来源 |
| [图件索引](docs/FIGURES.md) | 七张论文图的代码、输入与原始 PDF |
| [数据说明](dataset/README.md) | 数据包内容、读取与全国重放 |
| [仓库结构](docs/REPOSITORY_GUIDE.md) · [测试说明](tests/README.md) | 目录用途和验证入口 |

## 引用与许可

使用本项目时，请引用对应的[论文](manuscript_JAG/main.pdf)，并记录使用的软件与数据版本。

- **软件**：引用信息见 [CITATION.cff](CITATION.cff)，代码采用 [MIT 许可](LICENSE)。
- **数据集 V1.0.0**：引用信息见 [dataset/CITATION.cff](dataset/CITATION.cff)，版本 DOI 为 [10.5281/zenodo.24223182](https://doi.org/10.5281/zenodo.24223182)，采用 **CC BY-NC-SA 4.0**；详细条款见 [DATA_LICENSE](DATA_LICENSE)。
