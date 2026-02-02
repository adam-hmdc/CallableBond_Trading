import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="Callable Bond Desk", layout="wide")

# --- 2. HEADER & LINKEDIN ---
col_title, col_link = st.columns([3, 1])
with col_title:
    st.title("📊 Callable Bond Management & Hedging")

with col_link:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="text-align: right;">
            <a href="https://www.linkedin.com/in/adam-hamadache/" target="_blank" style="text-decoration: none; color: white;">
                <img src="https://cdn-icons-png.flaticon.com/512/174/174857.png" width="25" style="vertical-align: middle; margin-right: 10px;">
                <span style="font-size: 18px; font-weight: bold; vertical-align: middle;">Hamadache Adam</span>
            </a>
        </div>
        """, 
        unsafe_allow_html=True
    )

st.divider()

# --- 3. PROJECT STRATEGY & EXPLANATION ---
st.header("Strategic Overview: Managing Convexity and Call Risk")

st.markdown("""
This project simulates the dynamic management of a **Callable Bond** within a volatile interest rate environment. The objective is to demonstrate how a trader can stabilize a portfolio's value when traditional bond pricing hits a ceiling.

### 🔬 What we have implemented:
1. **Dynamic Yield Simulation**: We generate stochastic interest rate paths using a **Geometric Brownian Motion** model. This allows us to observe how the yield curve (specifically the 1, 5, and 10-year points) evolves daily over a 63-day period.
2. **The "Negative Convexity" Trap**: Unlike standard bonds, a callable bond's price cannot rise indefinitely. As rates drop, the price hits a **cap at 100 (Par)** because the issuer will likely exercise their right to "call" (repay) the bond to refinance at lower rates. This creates a kink in the payoff curve.
3. **The Yield-to-Call (YTC) vs. Yield-to-Maturity (YTM) Pivot**: When the bond is trading at par, the YTC becomes the only relevant metric for an exotic trader. The upside is locked, but the downside remains open.
4. **The Hedge (5Y Pay-Fixed Swap)**: To protect the portfolio against the "kink" in the curve, we implement a hedging strategy. When the call risk is active (Price ≥ 100), we enter a **Swap** to lock in rates. This stabilizes the PnL, ensuring that even if rates move suddenly, the portfolio's value remains robust.
""")

st.divider()

# --- 4. SIDEBAR : PARAMETERS ---
with st.sidebar:
    st.header("⚙️ Bond Parameters")
    coupon_pct = st.slider("Coupon (%)", 0.0, 10.0, 3.61) 
    tenor = st.number_input("Maturity (T)", value=10)
    call_year = st.number_input("Call Year (tc)", value=5)
    
    st.header("🎲 Simulation (Monte Carlo)")
    sigma = st.slider("Volatility (σ)", 0.01, 0.10, 0.03)
    n_days = st.number_input("Days (N)", value=63)
    
    st.header("🛡️ Management Strategy")
    hedge_ratio = st.slider("Hedge % (5y Swap)", 0, 100, 23) / 100

# --- 5. CALCULATION ENGINE ---
points_x = np.array([1, 5, 10])
points_y0 = np.array([0.02, 0.025, 0.03])

def pricing_engine(curve, C, T, tc):
    times_T = np.arange(1, T + 1)
    times_tc = np.arange(1, tc + 1)
    p_non_call = np.sum(C / (1 + curve[:T])**times_T) + 100 / (1 + curve[T-1])**T
    p_at_call = np.sum(C / (1 + curve[:tc])**times_tc) + 100 / (1 + curve[tc-1])**tc
    return min(p_non_call, p_at_call)

t = np.linspace(0, 0.25, int(n_days))
Zt = np.random.standard_normal(int(n_days))
shocks = np.exp(-(sigma**2 * t[:, None]) / 2 + sigma * np.sqrt(t[:, None]) * Zt[:, None])
sim_curves = points_y0 * shocks

results = []
for i in range(int(n_days)):
    full_curve = np.interp(np.arange(1, tenor + 1), points_x, sim_curves[i])
    price = pricing_engine(full_curve, (coupon_pct/100)*100, tenor, call_year)
    swap_pnl = (full_curve[4] - points_y0[1]) * 4.5 * 100 * hedge_ratio
    results.append({"Time": t[i], "Yield_10Y": sim_curves[i, 2], "Price": price, "Hedged": price + swap_pnl})

df = pd.DataFrame(results)

# --- 6. DASHBOARD ---
c1, c2, c3 = st.columns(3)
c1.metric("Final Price", f"${df['Price'].iloc[-1]:.2f}")
c2.metric("Portfolio PnL", f"${(df['Hedged'].iloc[-1] - df['Price'].iloc[0]):.2f}")
status = "🔥 CALL ACTIVE" if df['Price'].iloc[-1] >= 100 else "🛡️ SAFE"
c3.write(f"**Status**\n### {status}")

st.divider()

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("📈 Yield Curve Simulation (10Y Point)")
    fig_sim, ax_sim = plt.subplots(figsize=(10, 6))
    ax_sim.plot(df["Time"], df["Yield_10Y"], color="#3498db", lw=2)
    ax_sim.set_xlabel("Time (Years)")
    ax_sim.set_ylabel("Yield 10Y")
    ax_sim.grid(True, alpha=0.3)
    st.pyplot(fig_sim)

with col_right:
    st.subheader("⚖️ Payoff & Robustness (Price vs Hedge)")
    fig_res, ax_res = plt.subplots(figsize=(10, 6))
    ax_res.plot(df["Time"], df["Price"], label="Callable Bond", color="navy", lw=2)
    ax_res.plot(df["Time"], df["Hedged"], label="Hedged Portfolio", color="green", linestyle="--")
    ax_res.axhline(y=100, color="red", linestyle=":", label="Call Level (Par)")
    ax_res.legend()
    ax_res.set_xlabel("Time (Years)")
    ax_res.set_ylabel("Value ($)")
    st.pyplot(fig_res)

# --- 7. RISK PROFILE SECTION ---
st.divider()
st.subheader("📉 Risk Profile: Price vs. 5y Yield")
yield_range = np.linspace(0.02, 0.04, 50)
payoff = [min(100, 105 - 10 * (y * 100 - 2.5)) for y in yield_range]

fig_pay, ax_pay = plt.subplots(figsize=(12, 4))
ax_pay.plot(yield_range * 100, payoff, label='Callable Price', lw=3, color='#1f77b4')
ax_pay.axhline(y=100, color='red', linestyle='--', alpha=0.5)
ax_pay.set_xlabel('5y Yield (%)')
ax_pay.set_ylabel('Price ($)')
ax_pay.grid(True, alpha=0.2)
ax_pay.legend()
st.pyplot(fig_pay)
st.markdown("""
**Technical Summary:** The graph above highlights **negative convexity**. As yields drop, the bond price rises but hits a hard cap at $100. 
This is the **Call Risk**. In this zone, price appreciation stops, making the hedge (Swap) mandatory to maintain portfolio performance.
""")