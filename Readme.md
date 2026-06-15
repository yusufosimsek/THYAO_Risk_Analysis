# THYAO Dynamic Risk Analytics & Forecasting

This project is an econometric analysis study that calculates dynamic risk metrics (VaR & ES) for **Turkish Airlines (THYAO)** stock returns using **EGARCH(1,1)** volatility modeling techniques. The project goes beyond static analysis by providing an interactive dashboard for investors and risk managers.

## 📈 Project Overview
Financial risk is not a static parameter; it is subject to dynamics such as "volatility clustering" and "leverage effect." Unlike standard models (GARCH), this study utilizes an **EGARCH model with Student’s t-distribution** to account for asymmetric shocks and "fat-tail" risks, generating 20-day forward-looking risk forecasts.

## 🧠 Key Findings
* **Volatility Clustering:** The THYAO return series exhibits strong evidence of volatility clustering, necessitating the use of conditional heteroskedasticity models rather than simple moving averages.
* **Asymmetric Leverage Effect:** EGARCH modeling reveals a statistically significant leverage effect ($\gamma < 0$), confirming that negative shocks (market downturns) trigger disproportionately higher volatility than positive shocks of equal magnitude.
* **Fat-Tail Dynamics:** The superiority of the Student’s t-distribution over a Gaussian assumption confirms the presence of "fat tails" (leptokurtosis), which is crucial for preventing the underestimation of extreme tail risks.
* **Risk Model Performance:** Kupiec POF backtesting confirms that the model is well-calibrated, successfully capturing risk breaches at both 95% and 99% confidence levels.

## ⚠️ Limitations & Model Constraints
* **Assumption Stability:** The model assumes that parameters estimated during the sample period remain stable in the forecast window; it may capture sudden regime shifts to a limited extent.
* **Exogenous Variables:** While the analysis incorporates log-transformed trade volumes as an exogenous regressor, it does not explicitly model external shocks such as geopolitical events or sudden macroeconomic crises.
* **Forecast Horizon:** The 20-day horizon is chosen for model stability; forecast error accumulation should be considered for longer time horizons.

## 💡 Why EGARCH & Model Justification
Standard GARCH models assume symmetric responses to shocks. However, in equity markets, **"bad news"** has a more destructive impact on prices. EGARCH allows us to incorporate this **leverage effect** into the equation, ensuring much more stable and accurate risk boundaries during market stress periods (e.g., price corrections).

## 📂 Documentation and Reporting
For detailed econometric analysis and comprehensive insights, please refer to the **"THYAO_Risk_Analysis_Report.pdf"** file located in the root directory.

## 🚀 Live Dashboard
You can access the interactive version of the project here:
👉 **[Insert Streamlit Cloud Link Here]**

## 📂 Folder Structure
```text
THYAO_Risk_Analysis/
├── app.py                # Interactive Streamlit Dashboard
├── THYAO_Risk_Analysis_Report.pdf # Comprehensive Econometric Report (PDF)
├── notebooks/            # Analytical processes
├── data/                 # THYAO historical dataset
├── requirements.txt      # Required dependencies
└── README.md
└── LICENCE.txt

## ⚙️ How to Run

1. Clone the repository:
```bash
   git clone [https://github.com/yusufosimsek/THYAO_Risk_Analysis.git](https://github.com/yusufosimsek/THYAO_Risk_Analysis.git)

2. Install the required libraries:

```Bash
   pip install -r requirements.txt

3. Launch the dashboard:

```Bash
   streamlit run app.py