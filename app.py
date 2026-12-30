import streamlit as st
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import holidays
from src.utils import (
    cargar_criptos_json,
    feature_engineering
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
EVALUATION_DIR = BASE_DIR / "evaluation"

# =========================================================
# Configuración
# =========================================================

st.set_page_config(
    page_title="Crypto Dashboard",
    layout="wide"
)


MODEL_LABELS = {
    "baseline": "Baseline",
    "random_walk": "Random Walk",
    "feature_engineering": "Feature Engineering",
    "feature_selection": "Feature Selection",
    "auto_arima": "Auto ARIMA",
    # "manual_arima": "Manual ARIMA",
    "Prophet_v2": "Prophet - Regresores",
    "Prophet_v3": "Prophet - HP optimizados",
    "Prophet_v4": "Prophet - Regresores optimizados"
}


COIN_IDS = ['bitcoin', 'ethereum', 'cardano']


# =========================================================
# Carga de datos
# =========================================================

@st.cache_data
def cargar_criptos_json(data_dir=DATA_DIR):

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

            registro = {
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
            }

            registros.append(
                registro
            )

        except Exception as e:

            st.warning(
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


# =========================================================
# Carga de modelos
# =========================================================

@st.cache_resource
def _cargar_modelo_cached(
    path_str,
    modified_time
):
    return joblib.load(
        path_str
    )


def cargar_modelo(
    coin_id,
    model_type
):

    path = (
        Path(MODELS_DIR)
        / coin_id
        / f"{model_type}.joblib"
    )

    if not path.exists():
        return None

    return _cargar_modelo_cached(
        str(path),
        path.stat().st_mtime
    )


# =========================================================
# Gráfico de precios
# =========================================================

def plot_coin_price(
    df,
    coin_id
):

    df_coin = (
        df[
            df["coin_id"] == coin_id
        ]
        .sort_values("date")
        .copy()
    )

    fig = px.line(
        df_coin,
        x="date",
        y="price_usd",
        title=(
            f"Evolución del precio - "
            f"{coin_id.capitalize()}"
        ),
        labels={
            "date": "Fecha",
            "price_usd": "Precio USD"
        }
    )

    fig.update_traces(
        mode="lines",
        hovertemplate=(
            "<b>%{x|%d-%m-%Y}</b><br>"
            "Precio: US$ %{y:,.2f}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        hovermode="x unified",
        template="plotly_white",
        height=450
    )

    fig.update_xaxes(
        rangeslider_visible=True
    )

    return fig


# =========================================================
# Preparar features para Baseline
# =========================================================

def preparar_baseline(
    df,
    coin_id,
    artifact
):

    df_coin = (
        df[
            df["coin_id"] == coin_id
        ]
        .sort_values("date")
        .copy()
    )

    precios = (
        df_coin["price_usd"]
        .dropna()
        .to_numpy()
    )

    if len(precios) < 7:

        raise ValueError(
            "No hay suficientes datos para construir los 7 lags."
        )

    X_latest = pd.DataFrame({
        "price_lag_1d": [precios[-1]],
        "price_lag_2d": [precios[-2]],
        "price_lag_3d": [precios[-3]],
        "price_lag_4d": [precios[-4]],
        "price_lag_5d": [precios[-5]],
        "price_lag_6d": [precios[-6]],
        "price_lag_7d": [precios[-7]]
    })

    # Respetar exactamente el orden usado en entrenamiento
    feature_names = artifact.get(
        "feature_names",
        list(X_latest.columns)
    )

    X_latest = X_latest[
        feature_names
    ]

    return X_latest


# =========================================================
# Predicción Baseline
# =========================================================

def predecir_baseline(
    df,
    coin_id,
    artifact
):

    model = artifact[
        "model"
    ]

    scaler = artifact[
        "scaler"
    ]

    X_latest = preparar_baseline(
        df,
        coin_id,
        artifact
    )

    X_scaled = scaler.transform(
        X_latest
    )

    pred = model.predict(
        X_scaled
    )[0]

    return float(pred)


def preparar_feature_engineering(
    df,
    coin_id,
    coin_ids,
    artifact
):
    """
    Prepara la última observación disponible replicando
    exactamente el procesamiento usado durante entrenamiento.
    """

    # --------------------------------------------------
    # Feature engineering base
    # --------------------------------------------------
    df_fe = feature_engineering(
        df,
        coin_ids
    )

    df_coin = (
        df_fe[
            df_fe["coin_id"] == coin_id
        ]
        .sort_values("date")
        .copy()
    )

    # --------------------------------------------------
    # Features usadas durante entrenamiento
    # --------------------------------------------------
    feature_cols = [
        'date',
        'price_lag_1d',
        'price_lag_2d',
        'price_lag_3d',
        'price_lag_4d',
        'price_lag_5d',
        'price_lag_6d',
        'price_lag_7d',
        '2d_change_perc',
        '7d_change_trend',
        '7d_change_var',
        'risk'
    ]

    X = (
        df_coin[feature_cols]
        .dropna()
        .copy()
    )

    if X.empty:
        raise ValueError(
            "No hay observaciones suficientes para generar las features."
        )

    # Solo necesitamos la última observación
    X = X.iloc[[-1]].copy()

    # --------------------------------------------------
    # Features calendario
    # --------------------------------------------------
    X["weekday"] = (
        X["date"]
        .dt.weekday
    )

    X["is_weekend"] = (
        X["weekday"]
        .isin([5, 6])
        .astype(int)
    )

    X["day"] = (
        X["date"]
        .dt.day
    )

    X["month"] = (
        X["date"]
        .dt.month
    )

    X["week_of_year"] = (
        X["date"]
        .dt.isocalendar()
        .week
        .astype(int)
    )

    X["year"] = (
        X["date"]
        .dt.year
    )

    X["week_of_month"] = (
        X["date"]
        .dt.day
        .sub(1)
        .floordiv(7)
        .add(1)
    )

    X["day_of_year"] = (
        X["date"]
        .dt.dayofyear
    )

    # --------------------------------------------------
    # Holidays
    # --------------------------------------------------
    countries = [
        "China",
        "UnitedStates"
    ]

    years = (
        X["date"]
        .dt.year
        .unique()
        .tolist()
    )

    all_holidays = set()

    for country in countries:

        all_holidays |= set(
            holidays.country_holidays(
                country,
                years=years
            )
        )

    X["is_holiday"] = (
        X["date"]
        .dt.date
        .isin(all_holidays)
        .astype(int)
    )

    X = X.drop(
        columns=["date"]
    )

    # --------------------------------------------------
    # One Hot Encoding de risk
    # usando EL MISMO encoder del entrenamiento
    # --------------------------------------------------
    encoder = artifact[
        "encoder"
    ]

    encoded = encoder.transform(
        X[["risk"]]
    )

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(
            ["risk"]
        ),
        index=X.index
    )

    X = X.drop(
        columns=["risk"]
    )

    X = pd.concat(
        [
            X,
            encoded_df
        ],
        axis=1
    )

    # --------------------------------------------------
    # Eliminar columnas que eran constantes en train
    # --------------------------------------------------
    constant_cols = artifact.get(
        "constant_cols",
        []
    )

    X = X.drop(
        columns=constant_cols,
        errors="ignore"
    )

    # --------------------------------------------------
    # Mismo orden de columnas del entrenamiento
    # --------------------------------------------------
    feature_names = artifact[
        "feature_names"
    ]

    X = X[
        feature_names
    ]

    return X


def predecir_feature_engineering(
    df,
    coin_id,
    coin_ids,
    artifact
):

    X_latest = preparar_feature_engineering(
        df,
        coin_id,
        coin_ids,
        artifact
    )

    scaler = artifact[
        "scaler"
    ]

    model = artifact[
        "model"
    ]

    X_scaled = scaler.transform(
        X_latest
    )

    prediction = model.predict(
        X_scaled
    )[0]

    return float(
        prediction
    )


def predecir_feature_selection(
    df,
    coin_id,
    coin_ids,
    artifact
):

    X_latest = preparar_feature_engineering(
        df,
        coin_id,
        coin_ids,
        artifact
    )

    scaler = artifact[
        "scaler"
    ]

    model = artifact[
        "model"
    ]

    feature_names = artifact[
        "feature_names"
    ]

    selected_features = artifact[
        "selected_features"
    ]

    # Scaling de TODAS las features,
    # igual que durante entrenamiento
    X_scaled = scaler.transform(
        X_latest
    )

    # Índices de las variables seleccionadas por RFE
    selected_indices = [
        feature_names.index(feature)
        for feature in selected_features
    ]

    X_selected = X_scaled[
        :,
        selected_indices
    ]

    prediction = model.predict(
        X_selected
    )[0]

    return float(
        prediction
    )

# =========================================================
# Predicción ARIMA
# =========================================================

def predecir_arima(
    artifact
):

    model = artifact[
        "model"
    ]

    pred = np.asarray(
        model.predict(
            n_periods=1
        )
    )[0]

    return float(pred)


# =========================================================
# Predicción Random Walk
# =========================================================

def predecir_random_walk(df_coin, artifact):

    model = artifact["model"]
    feature_names = list(artifact["feature_names"])

    df_latest = (
        df_coin
        .sort_values("date")
        .dropna(subset=["price_usd"])
        .tail(1)
        .copy()
    )

    X_latest = df_latest[feature_names]

    pred = model.transform(X_latest).ravel()[0]

    return float(pred)


# =========================================================
# Predicción Prophet
# =========================================================

def predecir_prophet(df, coin_id, coin_ids, artifact):

    model = artifact["model"]
    feature_names = list(artifact["feature_names"])

    df_fe = feature_engineering(df, coin_ids)

    df_coin = df_fe.loc[df_fe["coin_id"] == coin_id].copy()

    # Verificar que el feature engineering conserve la fecha actual.
    ultima_fecha = df.loc[
        (df["coin_id"] == coin_id) & df["price_usd"].notna(),
        "date"
    ].max()

    df_coin = df_coin.loc[df_coin["date"] == ultima_fecha]

    if df_coin.empty:
        raise ValueError(
            "Feature engineering no conserva la última fecha disponible. "
            "Revisar que no se elimine por price_next_day nulo."
        )

    # --------------------------------------------------
    # Última observación disponible
    # --------------------------------------------------

    df_latest = (
        df_coin
        .sort_values("date")
        .tail(1)
        .copy()
    )

    # --------------------------------------------------
    # Validar regresores
    # --------------------------------------------------

    missing_features = [
        col for col in feature_names
        if col not in df_latest.columns
    ]

    if missing_features:

        raise ValueError(
            f"Regresores faltantes: {missing_features}"
        )

    # --------------------------------------------------
    # Preparar dataframe para Prophet
    # --------------------------------------------------

    X_latest = df_latest[feature_names].copy()

    X_latest["ds"] = (
        pd.to_datetime(df_latest["date"])
        + pd.Timedelta(days=1)
    )

    X_latest = X_latest[
        ["ds"] + feature_names
    ]

    if X_latest.isna().any().any():

        raise ValueError(
            "Existen valores nulos en los regresores de Prophet"
        )

    # --------------------------------------------------
    # Predicción
    # --------------------------------------------------

    forecast = model.predict(X_latest)

    pred = forecast["yhat"].iloc[0]

    return float(pred)


# =========================================================
# App
# =========================================================

df = cargar_criptos_json(
    DATA_DIR
)

st.title(
    "Crypto Dashboard"
)


# ---------------------------------------------------------
# Validación inicial
# ---------------------------------------------------------

if df.empty:

    st.error(
        "No se encontraron datos en la carpeta data."
    )

    st.stop()


# ---------------------------------------------------------
# Selectores
# ---------------------------------------------------------


tab1, tab2 = st.tabs(["Entrenamiento de modelos", "Predicción"])

@st.cache_resource
def _cargar_evaluacion_cached(
    path_str,
    modified_time
):
    return joblib.load(
        path_str
    )


def cargar_evaluacion(
    coin_id,
    model_type
):

    path = (
        Path(EVALUATION_DIR)
        / coin_id
        / f"{model_type}.joblib"
    )

    if not path.exists():
        return None

    return _cargar_evaluacion_cached(
        str(path),
        path.stat().st_mtime
    )


def plot_test_predictions(
    coin_id,
    evaluations
):

    labels = MODEL_LABELS

    # ---------------------------------------------------------
    # Buscar una evaluación válida para obtener Ground Truth
    # ---------------------------------------------------------
    base_eval = next(
        (
            evaluation
            for evaluation in evaluations.values()
            if evaluation is not None
        ),
        None
    )

    if base_eval is None:
        return None

    # ---------------------------------------------------------
    # DataFrame base con valores reales
    # ---------------------------------------------------------
    df_plot = pd.DataFrame({
        "date": pd.to_datetime(
            base_eval["dates"]
        ),
        "real": np.asarray(
            base_eval["y_test"]
        )
    })

    # ---------------------------------------------------------
    # Incorporar predicciones de todos los modelos por fecha
    # ---------------------------------------------------------
    for model_type, evaluation in evaluations.items():

        if evaluation is None:
            continue

        df_model = pd.DataFrame({
            "date": pd.to_datetime(
                evaluation["dates"]
            ),
            model_type: np.asarray(
                evaluation["y_pred"]
            )
        })

        df_plot = df_plot.merge(
            df_model,
            on="date",
            how="inner"
        )

    df_plot = (
        df_plot
        .sort_values("date")
        .reset_index(drop=True)
    )

    # ---------------------------------------------------------
    # Formato de valores
    # ---------------------------------------------------------
    if coin_id in [
        "bitcoin",
        "ethereum"
    ]:

        value_format = ",.0f"
        yaxis_tickformat = ",.0f"

    else:

        value_format = ".3f"
        yaxis_tickformat = ".3f"

    # ---------------------------------------------------------
    # Gráfico
    # ---------------------------------------------------------
    fig = go.Figure()

    # Ground Truth
    fig.add_trace(
        go.Scatter(
            x=df_plot["date"],
            y=df_plot["real"],
            mode="lines",
            name="Real",
            line=dict(
                width=4
            ),
            hovertemplate=(
                f"%{{fullData.name}}: "
                f"%{{y:{value_format}}}"
                "<extra></extra>"
            )
        )
    )

    # Modelos
    for model_type in MODEL_TYPES:

        if model_type not in df_plot.columns:
            continue

        fig.add_trace(
            go.Scatter(
                x=df_plot["date"],
                y=df_plot[model_type],
                mode="lines",
                name=labels[model_type],
                hovertemplate=(
                    f"%{{fullData.name}}: "
                    f"%{{y:{value_format}}}"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(
        title={
            "text": (
                f"{coin_id.capitalize()} - "
                "Real vs predicciones"
            ),
            "x": 0.5
        },
        xaxis_title="Fecha",
        yaxis_title="Precio USD",
        template="plotly_white",
        hovermode="x unified",
        height=600,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.15,
            xanchor="center",
            x=0.5
        ),
        margin=dict(
            l=80,
            r=40,
            t=80,
            b=120
        )
    )

    fig.update_yaxes(
        tickformat=yaxis_tickformat,
        automargin=True
    )

    fig.update_xaxes(
        hoverformat="%d-%m-%Y",
        rangeslider_visible=True
    )

    return fig


with tab1:

    st.subheader(
        "Desempeño de modelos en test"
    )

    # ---------------------------------------------------------
    # Selector de criptomoneda
    # ---------------------------------------------------------
    coin_id_test = st.selectbox(
        "Seleccionar criptomoneda",
        sorted(
            df["coin_id"]
            .dropna()
            .unique()
        ),
        key="coin_test"
    )

    # ---------------------------------------------------------
    # Cargar evaluaciones de TODOS los modelos
    # ---------------------------------------------------------
    MODEL_TYPES = list(MODEL_LABELS)

    evaluations = {
        model_type: cargar_evaluacion(
            coin_id_test,
            model_type
        )
        for model_type in MODEL_TYPES
    }

    # ---------------------------------------------------------
    # Verificar modelos faltantes
    # ---------------------------------------------------------
    missing_models = [
        MODEL_LABELS[model_type]
        for model_type, evaluation
        in evaluations.items()
        if evaluation is None
    ]

    if missing_models:

        st.warning(
            "No se encontraron evaluaciones para: "
            + ", ".join(missing_models)
        )

    available_evaluations = {
        model_type: evaluation
        for model_type, evaluation
        in evaluations.items()
        if evaluation is not None
    }

    if not available_evaluations:

        st.warning(
            "No hay evaluaciones disponibles "
            "para esta criptomoneda."
        )

    else:

        # -----------------------------------------------------
        # Tabla comparativa de métricas
        # -----------------------------------------------------
        metrics_data = []

        for model_type, evaluation in (
            available_evaluations.items()
        ):

            metrics_data.append({
                "Modelo": MODEL_LABELS[model_type],
                "R²": evaluation["r2"],
                "RMSE": round(evaluation["rmse"],2),
                "Skill Score RMSE": evaluation.get(
                    "skill_score_rmse",
                    np.nan
                )
            })

        df_metrics = pd.DataFrame(
            metrics_data
        )

        st.subheader(
            "Comparación de métricas"
        )

        st.dataframe(
            df_metrics.style.format({
                "R²": "{:.4f}",
                "RMSE": "{:,.2f}",
                "Skill Score RMSE": "{:.2%}"
            }, na_rep="-"),
            use_container_width=True,
            hide_index=True
        )

        # -----------------------------------------------------
        # Gráfico conjunto
        # -----------------------------------------------------
        st.subheader(
            "Real vs predicciones"
        )

        fig_test = plot_test_predictions(
            coin_id_test,
            available_evaluations
        )

        if fig_test is not None:

            st.plotly_chart(
                fig_test,
                use_container_width=True
            )

        # -----------------------------------------------------
        # Información del período de test
        # -----------------------------------------------------
        base_eval = next(
            iter(
                available_evaluations.values()
            )
        )

        test_start = pd.to_datetime(
            base_eval["test_start"]
        )

        test_end = pd.to_datetime(
            base_eval["test_end"]
        )

        st.caption(
            f"Período de test: "
            f"{test_start.strftime('%d-%m-%Y')}"
            f" a "
            f"{test_end.strftime('%d-%m-%Y')}"
            f" | {base_eval['n_test']} observaciones"
        )

with tab2:

    col1, col2 = st.columns(2)

    with col1:

        coin_id_pred = st.selectbox(
            "Seleccionar criptomoneda",
            sorted(
                df["coin_id"]
                .dropna()
                .unique()
            ),
            key="coin_prediction"
        )

    with col2:

        model_type_pred = st.selectbox(
            "Seleccionar modelo",
            options=list(
                MODEL_LABELS.keys()
            ),
            format_func=lambda x: MODEL_LABELS[x],
            key="model_prediction"
        )


# ---------------------------------------------------------
# Datos actuales
# ---------------------------------------------------------

df_coin = (
    df[
        df["coin_id"] == coin_id_pred
    ]
    .sort_values("date")
    .copy()
)

ultima_fila = (
    df_coin
    .dropna(subset=["price_usd"])
    .iloc[-1]
)

ultimo_precio = float(
    ultima_fila["price_usd"]
)

ultima_fecha = (
    ultima_fila["date"]
)


# ---------------------------------------------------------
# Métricas superiores
# ---------------------------------------------------------

with tab2:
        
    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Último precio",
            f"US$ {ultimo_precio:,.2f}"
        )

    with col2:

        st.metric(
            "Última fecha",
            ultima_fecha.strftime(
                "%d-%m-%Y"
            )
        )

    with col3:

        st.metric(
            "Modelo seleccionado",
            MODEL_LABELS[
                model_type_pred
            ]
        )


# ---------------------------------------------------------
# Gráfico
# ---------------------------------------------------------

fig = plot_coin_price(
    df,
    coin_id_pred
)

with tab2:
    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ---------------------------------------------------------
# Cargar artefacto
# ---------------------------------------------------------

artifact = cargar_modelo(
    coin_id_pred,
    model_type_pred
)

if artifact is None:

    st.warning(
        f"No se encontró el archivo "
        f"models/{coin_id_pred}/{model_type_pred}.joblib"
    )

    st.stop()


# ---------------------------------------------------------
# Predicción
# ---------------------------------------------------------

# try:

if model_type_pred == "baseline":

    prediction = predecir_baseline(
        df,
        coin_id_pred,
        artifact
    )


elif model_type_pred == "feature_engineering":

    prediction = predecir_feature_engineering(
        df,
        coin_id_pred,
        COIN_IDS,
        artifact
    )


elif model_type_pred == "feature_selection":

    prediction = predecir_feature_selection(
        df,
        coin_id_pred,
        COIN_IDS,
        artifact
    )


elif model_type_pred in [
    "auto_arima",
    # "manual_arima"
]:

    prediction = predecir_arima(
        artifact
    )


elif model_type_pred == "random_walk":

    prediction = predecir_random_walk(
        df_coin,
        artifact
    )


elif model_type_pred.lower().startswith("prophet"):

    prediction = predecir_prophet(
        df,
        coin_id_pred,
        COIN_IDS,
        artifact
    )


else:

    raise ValueError(
        f"Modelo no soportado: {model_type_pred}"
    )

# ---------------------------------------------------------
# Resultado
# ---------------------------------------------------------

with tab2:
    st.subheader(
        "Predicción próximo día"
    )

variacion = (
    prediction
    / ultimo_precio
    - 1
) * 100


with tab2:
    st.metric(
        label=(
            f"{coin_id_pred.capitalize()} - "
            f"{MODEL_LABELS[model_type_pred]}"
        ),
        value=f"US$ {prediction:,.2f}",
        delta=f"{variacion:+.2f}%"
    )


# ---------------------------------------------------------
# Información del modelo
# ---------------------------------------------------------


with tab2:

    with st.expander(
        "Información del modelo"
    ):

        st.write(
            "Criptomoneda:",
            artifact.get(
                "coin_id",
                coin_id_pred
            )
        )

        st.write(
            "Tipo de modelo:",
            artifact.get(
                "model_type",
                model_type_pred
            )
        )

        if "order" in artifact:

            st.write(
                "Orden ARIMA:",
                artifact["order"]
            )

        if "feature_names" in artifact:

            st.write(
                "Features:",
                artifact[
                    "feature_names"
                ]
            )

        if "fecha_entrenamiento" in artifact:

            st.write(
                "Fecha de entrenamiento:",
                artifact[
                    "fecha_entrenamiento"
                ]
            )

        if "fecha_max_datos" in artifact:

            st.write(
                "Datos hasta:",
                artifact[
                    "fecha_max_datos"
                ]
            )