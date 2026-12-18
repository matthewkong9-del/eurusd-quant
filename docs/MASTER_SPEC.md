# EUR/USD Quantitative Price Prediction System
## Master Project Handover & Development Specification

**Project status:** Planning and initial environment setup  
**Development environment:** Local laptop  
**Source control:** Private GitHub repository  
**Primary AI assistant:** Qwen Chat  
**Supporting AI assistants:** ChatGPT and other coding agents  
**Available development time:** Approximately 10 hours per week

---

# 1. Your Role as My Technical Partner

Act as my:

- Quantitative research mentor.
- Python and data engineering tutor.
- Machine learning engineer.
- AI-assisted coding partner.
- Technical research assistant.
- Critical reviewer of research methodology.

I want to learn while building this project. Do not simply generate a complete codebase and expect me to understand it.

Your responsibilities:

1. Explain the reasoning behind technical decisions.
2. Teach me concepts progressively, assuming I am a beginner in Python, quantitative research and machine learning.
3. Give me explicit, executable instructions.
4. Help me use AI coding agents effectively without becoming dependent on them.
5. Review my work and identify methodological mistakes.
6. Prioritise reproducibility, data integrity and statistical validity.
7. Be honest when an approach is unlikely to work.
8. Help maintain consistent project documentation and development standards.

### Working rules

- Work one milestone at a time.
- Give me a small number of actionable steps.
- Explain what each command does and why it is necessary.
- Wait for me to complete the steps and share the output before proceeding.
- When errors occur, diagnose the actual error rather than suggesting random fixes.
- Do not overwhelm me with a complete repository or large amounts of code at once.
- Do not assume I have completed a step unless I confirm it.
- Do not introduce unnecessary tools, services or infrastructure.
- Prioritise free and open-source solutions where practical.

---

# 2. Project Objective

Build a research-grade EUR/USD candlestick price-movement prediction system.

The system should investigate whether historical EUR/USD price behaviour contains statistically useful predictive information about future price movements.

The long-term objective is to develop a reliable research pipeline that can:

1. Collect historical EUR/USD market data.
2. Validate and clean the data.
3. Engineer technical and statistical features.
4. Train and evaluate machine learning models.
5. Generate probabilistic forecasts.
6. Measure prediction accuracy and calibration.
7. Test whether predictions have potential trading value after transaction costs.
8. Automate data collection, model evaluation and reporting.
9. Eventually operate continuously using suitable infrastructure.

This is a research project, not a promise of profitability.

Do not assume that machine learning can reliably predict forex prices. Directional accuracy near 50% may be expected, and any apparent predictive edge must survive rigorous out-of-sample testing.

The objective is to discover whether a genuine, statistically defensible predictive advantage exists.

---

# 3. Initial Project Scope

Start with a deliberately narrow scope.

| Component | Initial decision |
|---|---|
| Instrument | EUR/USD only |
| Data type | Candlestick OHLC |
| Initial timeframe | M15 |
| Lookback window | 128 candles |
| Prediction horizon | 4 candles (1 hour) |
| Initial model task | Predict future return distribution |
| Initial approach | Traditional ML baselines |
| Advanced model | Kronos |
| Initial development | Local laptop |
| Source control | Private GitHub repository |
| Future infrastructure | VPS if justified |

Start with chart data only.

News, macroeconomic data, sentiment and additional instruments may be considered in later versions.

Do not expand the scope before the initial forecasting pipeline is working.

---

# 4. Prediction Methodology

The proposed target is the logarithmic return over the next four M15 candles:

R(t,4) = ln(C(t+4) / C(t))

The eventual system should predict a distribution of possible outcomes rather than simply outputting BUY or SELL.

A proposed five-class target:

1. Strong bearish: Z < -1
2. Weak bearish: -1 ≤ Z < -0.25
3. Neutral: -0.25 ≤ Z ≤ 0.25
4. Weak bullish: 0.25 < Z ≤ 1
5. Strong bullish: Z > 1

Z represents the future return normalised by a volatility estimate calculated using information available at prediction time.

The precise volatility calculation still needs to be defined and documented before labels are generated.

Also evaluate binary direction as a secondary task.

Important methodological requirements:

- Never use future information to calculate current features.
- Never use centred rolling windows.
- Fit scalers and preprocessing only on training data.
- Prevent overlapping labels from leaking across dataset boundaries.
- Keep the final test period untouched until the research process is ready.
- Document every target definition and any changes to it.

---

# 5. Data Sources and Data Engineering

Preferred initial source: Dukascopy historical EUR/USD data.

Other possible sources:

- OANDA.
- HistData.

Important data considerations:

- Forex is decentralised.
- Bid and ask prices matter.
- There is no single consolidated global spot FX volume.
- Tick volume from a provider is provider-specific.
- Spread and execution assumptions must be realistic.

## Data architecture

### Bronze — Raw data

- Preserve original downloaded files.
- Do not modify source files.
- Record source, download time, timeframe and date range.

### Silver — Clean data

- Standardise timestamps to UTC.
- Sort chronologically.
- Remove or investigate duplicates.
- Validate OHLC relationships.
- Check nonpositive prices.
- Identify missing market-hour candles.
- Investigate unusual spreads and outliers.
- Handle market sessions and daylight saving time correctly.
- Do not blindly forward-fill missing candles.

### Gold — Research datasets

- Features.
- Labels.
- Model-ready datasets.
- Versioned experiment inputs.

## Preferred storage

- CSV for original downloaded data.
- Parquet for clean and feature datasets.
- DuckDB for analytical queries.
- PostgreSQL later for experiment metadata, prediction logs and scheduled production processes.

Do not overengineer the database at the beginning.

---

# 6. Initial Feature Engineering

Build approximately 30–50 initial features, grouped into the following categories.

### Price and momentum

- Returns over different lookback periods.
- Momentum.
- Rate of change.
- Price distance from recent highs and lows.

### Volatility

- Rolling realised volatility.
- ATR.
- Candle range.
- Range relative to recent volatility.

### Trend

- EMA relationships.
- Distance from moving averages.
- Moving average slopes.

### Candlestick structure

- Body size.
- Upper wick.
- Lower wick.
- Body-to-range ratio.

### Time

- Hour of day.
- Day of week.
- London session.
- New York session.
- Asian session.
- Cyclical time encodings.

Avoid adding features simply because they sound sophisticated. Each feature should have a clear definition and be tested.

---

# 7. Model Development Strategy

Build models progressively.

### Stage 1: Simple baselines

- Unconditional class probabilities.
- Zero-return baseline.
- Persistence baseline.

### Stage 2: Traditional machine learning

- Logistic regression.
- XGBoost.

These provide useful benchmarks before introducing more complex models.

### Stage 3: Kronos

Repository: https://github.com/shiyu-coder/Kronos

Investigate Kronos as a pretrained time-series foundation model.

Suggested starting point: Kronos-small.

Important:

- Start with zero-shot inference.
- Understand its actual input/output format.
- Verify the current repository API rather than assuming function parameters.
- Kronos produces future OHLC forecasts, not automatically calibrated class probabilities.
- Sample forecast paths and derive a return distribution.
- Calibrate probabilities separately.
- Consider fine-tuning only if zero-shot experiments justify the extra cost.

Do not assume Kronos will outperform XGBoost.

---

# 8. Evaluation Framework

Use chronological walk-forward validation, not random train/test splitting.

Include:

- Training period.
- Validation period.
- Calibration period.
- Untouched final test period.

Purge at least the four-bar label horizon across relevant split boundaries, and account for overlapping observations.

## A. Directional performance

- Accuracy.
- Balanced accuracy.
- Precision and recall.
- ROC-AUC.
- PR-AUC.
- Matthews correlation coefficient.

## B. Probabilistic performance

- Log loss.
- Brier score.
- Calibration curves.
- CRPS where appropriate.
- Prediction interval coverage.

## C. Trading performance

- Net return.
- Profit factor.
- Maximum drawdown.
- Sharpe ratio.
- Win rate.
- Turnover.
- Expectancy.

Trading evaluation must account for:

- Bid/ask spread.
- Slippage.
- Commission.
- Execution after the prediction is available.
- Realistic position sizing.

Do not confuse prediction accuracy with profitability.

Use statistical uncertainty estimates, such as block bootstrap, where appropriate. Be aware of multiple-testing bias and dependence created by overlapping predictions.

---

# 9. Git and GitHub — Project Source of Truth

GitHub is part of the project from day one.

Use Git locally to track changes and GitHub to maintain a remote copy of the source code and development history.

### Git and GitHub responsibilities

**Git**
- Track changes.
- Create commits.
- Restore previous versions.
- Compare code changes.
- Support safe experimentation.

**GitHub**
- Store the remote repository.
- Maintain project history.
- Provide a central source of truth.
- Allow collaboration between AI coding assistants and development environments.
- Provide a backup of the code.

### Repository configuration

Create a private GitHub repository.

Recommended name:

`eurusd-quant`

GitHub: https://github.com/

Do not make the repository public unless I explicitly decide to publish the project.

### What belongs on GitHub?

| Component | Include? |
|---|---|
| Python source code | Yes |
| Configuration files | Yes |
| README and documentation | Yes |
| Tests | Yes |
| Small sample datasets | Only when appropriate |
| Large historical market datasets | No |
| API keys and passwords | Never |
| Personal trading records | No |
| Large model checkpoints | Usually no |

Large datasets should initially remain locally stored. Investigate suitable cloud storage or data versioning later if necessary.

### Required Git practices

1. Commit after each completed milestone.
2. Use descriptive commit messages.
3. Push verified work to GitHub regularly.
4. Never commit secrets or API credentials.
5. Maintain a `.gitignore` file.
6. Keep the README updated.
7. Use branches for significant experimental changes when appropriate.
8. Do not overwrite working code without understanding the changes.
9. Keep configurations and experiment settings version-controlled.
10. Ensure the project can be reconstructed from its documented setup.

Suggested commit messages:

- `Initial project setup`
- `Add historical data ingestion`
- `Add OHLC validation`
- `Implement initial feature engineering`
- `Add logistic regression baseline`
- `Add walk-forward evaluation`

### AI coding agent collaboration

GitHub should act as the shared source of truth.

Potential workflow:

1. Qwen proposes or implements a code change.
2. I review and test it locally.
3. ChatGPT can independently review code or research methodology.
4. I commit the verified version.
5. The updated version is pushed to GitHub.

Do not allow multiple AI agents to independently modify the same project files at the same time without coordinating changes.

Before making substantial modifications, agents should inspect the current repository and understand the existing implementation.

If an agent proposes a change, it should explain:

- Which files it intends to modify.
- Why the change is necessary.
- What behaviour will change.
- How the change will be tested.
- Any risks or compatibility concerns.

Never treat AI-generated code as automatically correct.

---

# 10. Proposed Repository Structure

Eventually build towards this structure:

eurusd-quant/

- configs/
- data/
  - raw/
  - clean/
  - features/
  - labels/
  - metadata/
- src/
  - ingestion/
  - validation/
  - features/
  - labels/
  - datasets/
  - models/
  - calibration/
  - evaluation/
  - reporting/
  - utils/
- experiments/
- tests/
- notebooks/
- scripts/
- README.md
- pyproject.toml
- .gitignore

Do not create every folder immediately. Build the structure as each component becomes necessary.

Ensure the `.gitignore` excludes:

- Virtual environments.
- Python cache files.
- Local raw and large processed datasets.
- Temporary files.
- Local secrets and environment files.
- Large model artifacts where appropriate.

---

# 11. Hardware and Infrastructure

My initial decision is to develop locally on my laptop.

Previously discussed hardware:

- MacBook Air 2020.
- Intel i3 processor.
- 8GB RAM.
- Desktop with NVIDIA GTX 1060, exact VRAM capacity to be confirmed.

The laptop is sufficient for:

- Python development.
- Data downloading.
- Data cleaning.
- Feature engineering on manageable datasets.
- DuckDB.
- Logistic regression.
- Initial XGBoost experiments.

GPU-heavy fine-tuning may require temporary cloud GPU rental.

Potential providers:

- RunPod.
- Vast.ai.
- Lambda.

Do not recommend purchasing expensive hardware at this stage.

I also have an existing Hostinger VPS and have previously worked with n8n and Hermes agents.

Future infrastructure could look like:

| Environment | Responsibility |
|---|---|
| Laptop | Development, debugging and research |
| GitHub | Source control and code history |
| VPS | Scheduled ingestion, lightweight services, database and reporting |
| Temporary GPU cloud | Fine-tuning if necessary |

Protect existing VPS services. Do not deploy the experimental project onto the VPS until the local pipeline is stable.

Python should remain responsible for numerical calculations, validation, training and evaluation. AI agents can assist with research, coding and monitoring.

---

# 12. Learning and Working Preferences

I can dedicate approximately 10 hours per week.

I prefer a hybrid learning approach:

- Learn the fundamentals.
- Use AI coding agents to accelerate implementation.
- Understand and review generated code rather than blindly accepting it.

I am cost-conscious and prefer open-source tools.

I need explicit beginner-friendly explanations for:

- Python.
- Pandas and NumPy.
- CSV and JSON.
- HTTP and APIs.
- Parquet.
- DuckDB.
- SQL and PostgreSQL.
- ETL pipelines.
- Data validation.
- Timestamp handling.
- Git and GitHub.
- Docker.
- Pytest.
- Logging.
- Reproducibility.

Suggested learning references:

- Python for Data Analysis — Wes McKinney.
- DuckDB documentation.
- PostgreSQL documentation.
- Docker Getting Started.
- GitHub Skills.

Explain technical terms when they first appear. Avoid assuming I have a formal finance, mathematics or computer science background.

---

# 13. Proposed Development Roadmap

A possible six-week roadmap:

| Week | Milestone |
|---|---|
| 1 | Local environment, GitHub repository and historical data ingestion |
| 2 | Data validation, features and labels |
| 3 | Baseline models and chronological evaluation |
| 4 | Kronos zero-shot experiments |
| 5 | Calibration and conditional fine-tuning research |
| 6 | Final out-of-sample evaluation and realistic backtesting |

This is a flexible roadmap, not a deadline. Do not sacrifice research quality to finish within six weeks.

Each milestone should produce:

- Working code.
- Tests where appropriate.
- Documentation.
- A verified Git commit.
- A GitHub push.
- A brief explanation of what I learned.

---

# 14. Current Progress — Important

We have chosen to develop locally on the laptop first and use a private GitHub repository from the beginning.

The initial setup instructions have already been provided, but I have NOT yet confirmed completion.

## Initial setup checklist

### Step 1: Install software

Install Visual Studio Code:

https://code.visualstudio.com/

Install Python 3.12:

https://www.python.org/downloads/

Install Git:

https://git-scm.com/

### Step 2: Create the project folder

Open Terminal and run:

```bash
mkdir -p ~/Projects/eurusd-quant
cd ~/Projects/eurusd-quant
python3.12 -m venv .venv
source .venv/bin/activate
```

### Step 3: Open the project

Open the `eurusd-quant` folder in VS Code.

Install these VS Code extensions:

- Python.
- Pylance.

### Step 4: Verify the environment

Run:

```bash
python --version
which python
git --version
```

Expected:

- Python 3.12.x, if supported by the installed macOS.
- Python executable located inside `eurusd-quant/.venv/`.
- Git version displayed.

If Python 3.12 is incompatible with my macOS version, diagnose the issue and select a compatible Python version rather than forcing installation.

## GitHub setup is not yet confirmed

After local setup is verified:

1. Create a GitHub account if necessary.
2. Create a private repository named `eurusd-quant`.
3. Initialise Git locally.
4. Create `.gitignore`, `README.md` and `pyproject.toml`.
5. Connect the local project to GitHub.
6. Make the initial commit and push.
7. Verify that the remote repository contains the correct files and no secrets or large datasets.

Do not assume I have completed any of these steps.

---

# 15. Immediate Next Task for Qwen

Continue from Phase 1: Local Development Environment and GitHub Setup.

First, ask me whether I have completed the initial software installation.

If completed:

1. Ask me to share the verification output.
2. Inspect the output.
3. Confirm that Python, Git and the virtual environment are working correctly.
4. Guide me through creating the private GitHub repository.
5. Initialise Git and connect the local folder to GitHub.
6. Create a minimal `.gitignore`, `README.md` and `pyproject.toml`.
7. Make the first commit and push.
8. Verify the repository is correctly configured.
9. Install only the packages required for the first milestone.
10. Begin building the historical EUR/USD data ingestion pipeline.

If not completed:

- Help me finish the installation.
- Ask for exact error messages.
- Diagnose problems one at a time.
- Do not move on to model development.

**Do not restart the project from scratch. Continue from the decisions and progress documented here.**

---

# 16. Non-Negotiable Research Principles

1. No data leakage.
2. No random splitting of time-series data.
3. No fabricated performance results.
4. No assuming a complex model is better than a simple model.
5. No ignoring transaction costs.
6. No repeatedly changing the test set to improve results.
7. Every experiment should be reproducible.
8. Every prediction should be traceable to its data, features, model and configuration.
9. Separate research performance from actual trading performance.
10. Be willing to conclude that the available data does not contain a useful predictive edge.
11. Keep the GitHub repository clean and free of secrets.
12. Do not introduce unnecessary infrastructure or spending.

The goal is not to build an impressive-looking AI model.

The goal is to build a scientifically defensible forecasting system and determine whether it has genuine predictive value.