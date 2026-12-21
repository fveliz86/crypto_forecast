from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

def cargar_criptos_json(data_dir="data"):

    registros = []

    archivos = sorted(
        Path(data_dir).glob("*.json")
    )

    for archivo in archivos:

        try:
            with archivo.open(
                "r",
                encoding="utf-8"
            ) as f:
                data = json.load(f)

            registros.append({
                "date": data.get("date"),
                "coin_id": data.get("id"),
                "symbol": data.get("symbol"),
                "name": data.get("name"),

                "price_usd": (
                    data
                    .get("market_data", {})
                    .get("current_price", {})
                    .get("usd")
                ),

                "market_cap_usd": (
                    data
                    .get("market_data", {})
                    .get("market_cap", {})
                    .get("usd")
                ),

                "total_volume_usd": (
                    data
                    .get("market_data", {})
                    .get("total_volume", {})
                    .get("usd")
                )
            })

        except Exception as e:
            print(
                f"Error leyendo {archivo.name}: {e}"
            )

    df = pd.DataFrame(
        registros
    )

    if not df.empty:

        df["date"] = pd.to_datetime(
            df["date"]
        )

        df = (
            df
            .sort_values(
                ["coin_id", "date"]
            )
            .reset_index(drop=True)
        )

    return df


def feature_engineering(df, COIN_IDS):
    dfs_processed  = []
    for coin_id in COIN_IDS:
        df_f=df.loc[df.coin_id==coin_id,:].copy()
        #It's possible to calculate everything in a vectorized way, but we would have to make sure we have consecutive days
        for i,d in enumerate(df_f['date']):
            if i>=1:
                price_ref = df_f.loc[df_f['date']==d-relativedelta(days=1),'price_usd'].values[0]
                df_f.loc[df_f['date']==d,'2d_change_perc'] = df_f.loc[df_f['date']==d,'price_usd'].values[0]/price_ref-1
            
                if i>=7:
                    window_7d = df_f.loc[df_f['date'].between(d-relativedelta(days=7),d-relativedelta(days=1)),'price_usd']
                    price_avg_7d = window_7d.mean()
                    df_f.loc[df_f['date']==d,'7d_change_trend'] = df_f.loc[df_f['date']==d,'price_usd']/price_avg_7d-1
                    df_f.loc[df_f['date']==d,'7d_change_var'] = window_7d.var()
                    # print(price_ref_7d)
                    # print(d)
        
        df_f['risk'] = 'Low risk'
        df_f.loc[df_f['2d_change_perc']<=-0.5,'risk'] = 'High risk'
        df_f.loc[(df_f['2d_change_perc']>-0.5)&(df_f['2d_change_perc']<=-0.2),'risk'] = 'Medium risk'
        dfs_processed.append(df_f)
    
    df_30d_2 = pd.concat(dfs_processed, ignore_index=True)
    # df_30d_2 = df_f.copy()
    # df_30d_3 = df_30d_2.copy()
    
    # Agregar lags de 1 a 7 días
    lag_cols = {}
    for i in range(1, 8):
        col_name = f'price_lag_{i}d'
        df_30d_2[col_name] = df_30d_2.groupby('coin_id')['price_usd'].shift(i)
    
    # Precio del día siguiente (target)
    df_30d_2['price_next_day'] = df_30d_2.groupby('coin_id')['price_usd'].shift(-1)
    
    # Opcional: eliminar filas incompletas
    df_30d_2 = df_30d_2.dropna(subset=['price_lag_7d', 'price_next_day'])
    del df_f, dfs_processed
    
    return df_30d_2