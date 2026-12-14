ModelFit 面向企业业务场景的大模型选型与适用性评估平台
一、项目背景
随着大模型在企业业务中的应用不断深入，模型选型逐渐成为企业智能化建设中的重要决策。通用模型排行榜难以充分反映模型在具体业务场景下的实际表现，企业需要结合业务需求、回答质量、响应效率及调用成本进行综合评估。
ModelFit 以企业智能文本客服为切入场景，提供从评测数据准备、候选模型选择、自动化评测到结果分析的完整工作流程，辅助企业开展大模型选型与适用性判断。
二、核心功能
模型选型：支持多种大模型接入与横向对比。
业务场景评测：支持内置行业评测集及自定义业务数据。
自动化评估：结合确定性规则与 LLM-as-a-Judge 进行模型表现评估。
成本与效率分析：对比模型调用成本、响应延迟及回答质量。
评测结果分析：提供模型排名、分场景表现及失败案例分析。
可视化交互：通过 Web 界面完成评测配置、任务执行及结果查看。
三、技术架构
| 模块 | 技术方案 |
| Web 交互界面 | Streamlit |
| 后端服务 | Python |
| 模型接入 | LiteLLM |
| 评测方式 | Deterministic Rules / LLM-as-a-Judge |
| 数据存储 | SQLite / JSONL |
| 云端部署 | Streamlit Community Cloud |
四、项目结构
```text
ModelFit/
├── dashboard/       # 产品界面与交互
├── src/llmdrift/    # 模型接入与评测引擎
├── config/         # 模型及评测配置
├── datasets/       # 业务评测数据集
├── data/           # 产品演示数据
├── experiments/    # 评测结果
├── scripts/        # 运行脚本
└── requirements.txt
```
五、本地运行
安装项目依赖：
```bash
pip install -r requirements.txt
```
启动应用：
```bash
python -m streamlit run dashboard/modelfit.py
```
实际模型调用需要配置对应的 API Key。
六、开源说明
本项目基于 llm-drift-monitor 开源评测框架进行业务场景适配与产品化开发，保留原有评测引擎，并围绕企业智能客服场景构建业务评测指标、模型选型流程及可视化交互界面。
第三方代码与数据集的许可及署名信息见 LICENSE、NOTICE 和 docs 目录。
