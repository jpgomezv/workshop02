# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# **Note:** If you want to convert this into a `.ipynb` file, run the following command:
#
# ```bash
# jupytext --to ipynb eda_profiling.py
# ```


# %%
import pandas as pd

# %%
df = pd.read_csv("../data/raw/spotify_dataset.csv")
df.head()
