# Ontario Housing Market Analysis & Price Modeling

Our FinTech Bootcamp team built a Streamlit prototype to compare Ontario home-price trends, simulate scenarios, and estimate benchmarks by region and property type. I prepared monthly housing data, analyzed benchmark trends, and contributed to the Amazon Lex chatbot.

**Main finding.** The prior-month benchmark produced lower one-month-ahead error than the neural network across all 161 series in the chronological backtest.

[Streamlit demo](https://ontariohousingmarketanalysis.streamlit.app/) · [Market analysis slides](Presentation1.pptx) · [Modeling slides](Presentation2.pptx) · [Prototype slides](Presentation3.pptx)

## Business question

How did Ontario home prices change across property types and regions, and how can buyers and analysts use historical benchmarks to compare markets and explore possible price scenarios?

## My contribution

I prepared monthly housing data for analysis and helped analyze how Ontario's home-price benchmarks changed over time. I also contributed to the Amazon Lex chatbot prototype for looking up benchmark price estimates by region, property type, and month.

## What the analysis found

- **Ontario’s seasonally adjusted composite benchmark rose from $265,700 in January 2005 to a series high of $1,047,400 in February 2022.** It fell to $914,900 by June 2023, about **12.7% below that peak**. These figures come from the [Ontario benchmark series](streamlit/Resources/ONTARIO.csv).
- **The Monte Carlo example produced a wide range of outcomes.** The middle 95% of the documented 10-year simulation for a $1 million starting value fell between approximately **$1.66 million and $2.69 million**. The range reflects the simulation assumptions and historical movements in the Ontario composite benchmark.
- **The team reported a test R² of 0.989 for the multi-output neural network.** The app randomly splits months and fits the scaler before splitting, so this score cannot establish performance on future months. See the [model implementation](streamlit/machinelearning.py).

### Benchmark prices by property type

![Ontario benchmark prices by property type](Images/OntarioBenchmarks.png)

### Ontario price trends over time

![Ontario Home Price Index](Images/OntarioHPI.png)

### Market scenario simulation

![Monte Carlo housing scenario](Images/MonteCarlo.png)

## Data and approach

| Component | What the team built |
| --- | --- |
| Market analysis | Compared monthly CREA MLS® Home Price Index and benchmark series from 2005 to 2023. The Streamlit trend view lets users select property types, and the regional view maps Ontario markets. |
| Data preparation | Aligned the inputs by month. The team averaged daily lumber and ETF data, used the last available Bank of Canada rate each month and carried it forward when it stayed the same, and reshaped Statistics Canada CPI data. |
| Scenario simulation | Used monthly changes in the Ontario composite benchmark to simulate values under a selected time horizon, number of trials, and starting value. |
| Price modeling | Standardized the modeling data, removed three overlapping CPI series, and trained a TensorFlow/Keras regression model with 161 benchmark outputs. Streamlit displays actual-versus-estimated plots and lets users look up saved estimates by region, property type, and month. |
| Application prototypes | Built an Amazon Lex chatbot demo and a separate Streamlit listing and purchase demo using Solidity, Web3.py, ERC-721 tokens, and Piñata. The token workflow demonstrates listing metadata and transfers in a blockchain environment. Real property ownership and deed transfers are outside its scope. |

## One-month-ahead backtest

A chronological backtest evaluated 161 regional and property-type benchmark series from July 2020 through June 2023. The [backtest script](analysis/backtest.py) trains a scikit-learn neural network with the same hidden-layer widths as the original Keras model on August 2008 through June 2020. It fits both scalers on training months only and uses economic indicators from two months before the target month. The baseline uses the previous month's observed benchmark.

| Model | Mean absolute error (CAD) | Root mean squared error (CAD) |
| --- | ---: | ---: |
| Neural network | $122,100.67 | $146,427.64 |
| Last known benchmark | **$16,075.53** | **$20,898.77** |

The last known benchmark had lower mean absolute error on all 161 series. Use it as the benchmark for future model development. Errors are pooled across all series and test months. This historical comparison assumes the previous month's benchmark was available at forecast time. The dataset lacks publication dates and historical data vintages.

Reproduce the comparison from the repository root with Python 3.11 or newer:

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analysis/backtest.py
```

## How to use the results

Use the benchmark charts to compare markets and property types before looking at individual comparable sales. If extending the model for forecasting, use a chronological holdout, fit preprocessing on training months only, and compare against a last-observed-price baseline. Report dollar errors by region and property type, and use only inputs that would have been available at the forecast date.

## Explore the repository

| Start here | What you’ll see |
| --- | --- |
| [Streamlit entry point](streamlit/home.py) | Market trends, simulation, model training, and property-value lookup |
| [Data loading](streamlit/dataload.py) and [source CSVs](streamlit/Resources/) | Regional benchmark data and economic inputs |
| [Monte Carlo page](streamlit/montecarlo.py) and [model code](streamlit/machinelearning.py) | Scenario assumptions, neural network, and evaluation |
| [Listing demo](streamlit/home_buynsell.py) and [property registry contract](solidity/contracts/PropertyRegistry.sol) | Prototype purchase and listing workflow |

For a local demo, see the [original setup notes](InstallationNotes.txt) and [analytics dependencies](streamlit/requirements.txt). After setting up the analytics environment, start from the repository root:

```bash
cd streamlit
streamlit run home.py
```

The original Lex and blockchain demos require separate service configuration.

## Contributors

Jamie Mellway, Josh Esteban, Majeed Raheem, Joey Falvo, and Rafi Nazamodeen.
