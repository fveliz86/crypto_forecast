import numpy as np
import pandas as pd
import pyarrow as pa
import streamlit as st

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("PyArrow:", pa.__version__)
print("Streamlit:", st.__version__)

df = pd.DataFrame({"test": [1, 2, 3]})
pa.Table.from_pandas(df)

print("OK: conversión a PyArrow exitosa")