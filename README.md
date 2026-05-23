# Vectorized Brownian Motion Simulator

A simple Python tool to simulate Standard Brownian Motion (Wiener Process) and verify its core statistical properties. 


## What it does
1. Simulates multiple random paths at once.
2. Scales steps by sqrt(dt) so that the final variance depends only on total time T, keeping the physics consistent regardless of step density.
3. Uses Kernel Density Estimation (KDE) to check if the distribution at a given time t fits the theoretical Normal distribution N(0, t).
4. Verifies the covariance property Cov(W_s, W_t) = min(s, t).

## How to run it

First, make sure you have the required libraries installed:
```bash
pip install numpy scipy matplotlib
