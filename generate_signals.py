"""
Paso 2 — Generar señales del día.

Descarga datos frescos de yfinance, detecta caídas anómalas en el
último día disponible, puntúa cada señal con el modelo entrenado
y exporta docs/data/signals_live.json para el dashboard.

Diseñado para ejecutarse localmente o en GitHub Actions (cron diario).
"""

import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import date, datetime, timezone
from pathlib import Path

warnings.filterwarnings('ignore')

# ── Rutas ──────────────────────────────────────────────────────────────────────
OUTPUT_DIR      = Path('output')
DOCS_DIR        = Path('docs/data')
PENDIENTES_PATH = DOCS_DIR / 'dias_pendientes.json'

PENDIENTE_MAX_DIAS = 5  # días naturales antes de dar por perdido un día pendiente (igual que ALERTA_MAX_EDAD_DIAS en send_alert.py)

# ── Parámetros (deben coincidir con phase4_v2.py) ─────────────────────────────
TICKERS = [
    'SPY', 'QQQ', 'DIA', 'IWM',
    'XLF', 'XLE', 'XLK', 'XLV', 'XLC',
    'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'META', 'AMZN', 'TSLA',
    'JPM', 'GS', 'BAC', 'XOM', 'JNJ', 'WMT',
    'GLD', 'SLV', 'USO', 'UNG',
]

ETFS = {'SPY','QQQ','DIA','IWM','XLF','XLE','XLK','XLV','XLC','GLD','SLV','USO','UNG'}

DROP_THRESHOLD = -4.5
ZSCORE_THRESH  = -2.0
ROLLING_WIN    = 60
PROB_UMBRAL    = 0.55


# ── Helpers de indicadores ─────────────────────────────────────────────────────

def calcular_rsi(close, period=14):
    delta    = close.diff()
    gain     = delta.where(delta > 0, 0.0)
    loss     = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calcular_atr(df, period=14):
    high  = df['High']  if 'High'  in df.columns else df['Close']
    low   = df['Low']   if 'Low'   in df.columns else df['Close']
    close = df['Close']
    tr    = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ── Descarga de datos ──────────────────────────────────────────────────────────

class DatoIncompletoError(RuntimeError):
    """SPY (u otro ticker) sigue con el Close de la última vela en NaN tras
    agotar los reintentos. Lleva la fecha de esa vela (aunque esté en NaN,
    el índice de fecha sí viene) para poder registrarla como pendiente y
    revisarla en un run futuro — ver registrar_pendiente()/revisar_pendientes().
    """
    def __init__(self, ticker, fecha):
        self.ticker = ticker
        self.fecha  = fecha
        super().__init__(f'{ticker}: Close de la última vela ({fecha}) sigue NaN tras reintentos')


def descargar(ticker, periodo='3y', intentos=15, espera=60):
    """Descarga con reintentos si la última vela viene incompleta.

    yfinance a veces no tiene el dato EOD asentado justo cuando corre el
    cron (poco después del cierre) y devuelve un Close NaN en la última
    fila. Sin este reintento, esa fila se descartaba en silencio más
    adelante y una caída real (ej. NVDA -9.26% el 5 nov 2026) podía
    perderse sin dejar rastro en el log.

    15×60s (15 min) en vez de 4×20s (80s): los fallos de dic 2026 (16, 17,
    18 dic) mostraron que el asentamiento EOD de Yahoo a veces tarda más
    de 80s. No cubre el caso distinto del 22 dic, donde Yahoo nunca llegó
    a publicar la vela para SPY/QQQ/AAPL/^GSPC (gap persistente, no un
    simple retraso) — ningún tiempo de espera soluciona eso; para ese caso
    está el mecanismo de días pendientes (ver más abajo).
    """
    ultima_fecha_vista = None
    for intento in range(1, intentos + 1):
        df = yf.download(ticker, period=periodo, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > 0:
            ultima_fecha_vista = str(df.index[-1].date())
            if not pd.isna(df['Close'].iloc[-1]):
                return df
        print(f'        [{ticker}] último dato incompleto (intento {intento}/{intentos}), reintentando en {espera}s...')
        if intento < intentos:
            time.sleep(espera)
    raise DatoIncompletoError(ticker, ultima_fecha_vista)


# ── Días pendientes de revisión (cuando Yahoo no publicó el dato a tiempo) ────

def cargar_pendientes():
    if PENDIENTES_PATH.exists():
        return json.loads(PENDIENTES_PATH.read_text(encoding='utf-8'))
    return []


def guardar_pendientes(pendientes):
    PENDIENTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    PENDIENTES_PATH.write_text(json.dumps(pendientes, ensure_ascii=False, indent=2), encoding='utf-8')


def registrar_pendiente(fecha):
    """Se llama cuando descargar('SPY') falla del todo: deja la fecha anotada
    para que un run futuro (de hoy mismo en adelante) compruebe si Yahoo ya
    la publicó y, si es así, revise si hubo una señal real que se perdió."""
    if fecha is None:
        return
    pendientes = cargar_pendientes()
    if not any(p['fecha'] == fecha for p in pendientes):
        pendientes.append({
            'fecha':          fecha,
            'primer_intento': datetime.now(timezone.utc).strftime('%Y-%m-%d'),
            'intentos':       0,
        })
        guardar_pendientes(pendientes)
        print(f'        [pendientes] {fecha} registrado para revisión en próximos runs.')


def revisar_pendientes(spy_df, datos_cache, model, medianas, features):
    """Revisa fechas registradas por registrar_pendiente(): si Yahoo ya
    publicó el dato (reaparece en spy_df/datos_cache, que ya son la
    descarga de HOY con 3y de histórico, por lo que ya incluyen la fecha
    pendiente si llegó a asentarse), evalúa retroactivamente si hubo una
    caída anómala con señal real. No hace descargas nuevas.

    Devuelve (fechas_revisadas, señales_retroactivas). Una fecha pendiente
    se descarta tras PENDIENTE_MAX_DIAS días sin aparecer (gap persistente,
    ya no es cuestión de esperar más).
    """
    pendientes = cargar_pendientes()
    if not pendientes:
        return [], []

    fechas_revisadas  = []
    señales_retro     = []
    siguen_pendientes = []

    for p in pendientes:
        fecha_ts = pd.Timestamp(p['fecha'])

        if fecha_ts not in spy_df.index or pd.isna(spy_df['Close'].loc[fecha_ts]):
            dias_pasados = (datetime.now(timezone.utc).date() - date.fromisoformat(p['primer_intento'])).days
            if dias_pasados >= PENDIENTE_MAX_DIAS:
                print(f"        [pendientes] {p['fecha']}: Yahoo nunca publicó este día tras {dias_pasados} días — se descarta.")
            else:
                p['intentos'] += 1
                siguen_pendientes.append(p)
                print(f"        [pendientes] {p['fecha']}: Yahoo sigue sin tener el dato (revisión {p['intentos']}, se reintenta mañana).")
            continue

        print(f"        [pendientes] {p['fecha']}: Yahoo ya publicó el dato — revisando si hubo señal real...")
        fechas_revisadas.append(p['fecha'])
        pos_spy     = spy_df.index.get_loc(fecha_ts)
        spy_ret_dia = float(spy_df['Close'].pct_change().iloc[pos_spy] * 100)

        for ticker in TICKERS:
            df = datos_cache.get(ticker)
            if df is None or fecha_ts not in df.index:
                continue
            pos = df.index.get_loc(fecha_ts)
            try:
                feats = calcular_features_hoy(df, spy_ret_dia, pos=pos)
            except Exception as e:
                print(f'        [pendientes] [{ticker}] Error al revisar {p["fecha"]}: {e}')
                continue
            if feats is None:
                continue

            feats['es_etf'] = int(ticker in ETFS)
            X_fila = preparar_fila(feats, features, medianas)
            prob   = float(model.predict_proba(X_fila)[0][1])

            señal = {
                'ticker':         ticker,
                'fecha':          feats['fecha'],
                'ret_1d':         feats['ret_1d'],
                'zscore':         feats['zscore'],
                'prob':           round(prob, 3),
                'es_sistematico': feats['es_sistematico'],
                'tipo_caida':     'Sistémica' if feats['es_sistematico'] == 1 else 'Idiosincrásica',
                'idio_ret':       feats['idio_ret'],
                'dist_low_52w':   feats['dist_low_52w'],
                'rsi_14':         round(feats['rsi_14'], 1) if feats['rsi_14'] else None,
                'spy_ret':        feats['spy_ret'],
                'precio_cierre':  feats['precio_cierre'],
                'mag_ord':        feats['mag_ord'],
                'recomendacion':  'SEÑAL' if prob >= PROB_UMBRAL else 'Débil',
                'retroactivo':    True,
            }
            señales_retro.append(señal)
            print(f"        [pendientes] [{ticker}] revisión tardía: ret={feats['ret_1d']:+.2f}%  prob={prob:.2f}  -> {señal['recomendacion']}")
        # Se revisó esta fecha (con o sin señal) -> queda resuelta, no vuelve a la cola.

    guardar_pendientes(siguen_pendientes)
    return fechas_revisadas, señales_retro


# ── Feature engineering sobre el día más reciente ─────────────────────────────

def calcular_features_hoy(df, spy_ret_hoy, pos=None):
    """
    Recibe el histórico de un ticker y el retorno de SPY ese día.
    `pos` es la posición de la fila a evaluar (acepta negativos, como el
    -1 de costumbre); por defecto None = último día disponible. Se pasa
    una posición explícita al revisar retroactivamente un día pendiente
    que no se pudo evaluar a tiempo (ver revisar_pendientes()).
    Devuelve un dict con las 13 features de ese día,
    o None si no hay histórico suficiente hasta esa fila o no hubo caída anómala.
    """
    i       = pos if pos is not None else -1
    pos_abs = i if i >= 0 else len(df) + i
    if pos_abs < 251:
        return None

    close = df['Close']
    ret   = close.pct_change() * 100

    # Indicadores sobre toda la serie
    ret_mean = ret.rolling(ROLLING_WIN).mean()
    ret_std  = ret.rolling(ROLLING_WIN).std()
    zscore   = (ret - ret_mean) / ret_std
    rsi      = calcular_rsi(close)
    atr      = calcular_atr(df)
    sma50    = close.rolling(50).mean()
    sma200   = close.rolling(200).mean()
    ret_20d  = close.pct_change(20) * 100
    low_252  = close.rolling(252).min()
    dist_low = (close - low_252) / low_252 * 100

    vol_ratio = pd.Series(np.nan, index=df.index)
    if 'Volume' in df.columns and df['Volume'].sum() > 0:
        vol_ratio = df['Volume'] / df['Volume'].rolling(20).mean()

    # Día evaluado (último por defecto, o `pos` si se pasó uno explícito)
    ret_1d  = ret.iloc[i]
    z       = zscore.iloc[i]

    # Filtro de anomalía
    if pd.isna(ret_1d) or pd.isna(z):
        return None
    if not (ret_1d < DROP_THRESHOLD and z < ZSCORE_THRESH):
        return None

    # Días consecutivos bajando antes del día evaluado
    streak = 0
    for k in range(2, min(pos_abs + 1, 30)):
        if ret.iloc[pos_abs - k + 1] < 0:
            streak += 1
        else:
            break

    atr_val   = atr.iloc[i]
    drop_norm = ret_1d / atr_val if (not pd.isna(atr_val) and atr_val > 0) else np.nan

    n_alcistas = int(
        (close.iloc[i] > sma200.iloc[i]) +
        (sma50.iloc[i]  > sma200.iloc[i]) +
        (ret_20d.iloc[i] > 0)
    )

    idio_ret       = ret_1d - spy_ret_hoy if not pd.isna(spy_ret_hoy) else np.nan
    es_sistematico = int(spy_ret_hoy < -1.0) if not pd.isna(spy_ret_hoy) else 0

    mag_ord = (
        1 if ret_1d >= -3  else
        2 if ret_1d >= -5  else
        3 if ret_1d >= -10 else 4
    )

    return {
        'ret_1d':         round(float(ret_1d), 3),
        'zscore':         round(float(z), 3),
        'vol_ratio':      float(vol_ratio.iloc[i]) if not pd.isna(vol_ratio.iloc[i]) else None,
        'rsi_14':         float(rsi.iloc[i])       if not pd.isna(rsi.iloc[i])       else None,
        'dias_consec':    streak,
        'n_alcistas':     n_alcistas,
        'idio_ret':       round(float(idio_ret), 3) if not pd.isna(idio_ret)         else None,
        'es_sistematico': es_sistematico,
        'dist_low_52w':   round(float(dist_low.iloc[i]), 2) if not pd.isna(dist_low.iloc[i]) else None,
        'drop_norm_atr':  round(float(drop_norm), 3)        if not pd.isna(drop_norm)        else None,
        'es_etf':         0,
        'mag_ord':        mag_ord,
        'spy_ret':        round(float(spy_ret_hoy), 3) if not pd.isna(spy_ret_hoy) else None,
        'precio_cierre':  round(float(close.iloc[i]), 2),
        'fecha':          str(df.index[i].date()),
    }


# ── Preparar X para el modelo ─────────────────────────────────────────────────

def preparar_fila(feat_dict, features_orden, medianas):
    row = {}
    for f in features_orden:
        val = feat_dict.get(f)
        row[f] = val if val is not None else float(medianas.get(f, 0))
    return pd.DataFrame([row])[features_orden]


# ── Señales históricas recientes ───────────────────────────────────────────────

def precios_en_dias(close, fecha_signal, dias=(10, 20, 30)):
    """Dado un índice de precios, devuelve el precio de cierre N días hábiles
    después de la fecha de señal. Devuelve None si no hay datos suficientes."""
    fecha_ts = pd.Timestamp(fecha_signal)
    loc = close.index.searchsorted(fecha_ts)
    if loc >= len(close):
        return {d: None for d in dias}
    p0 = float(close.iloc[loc])
    resultado = {}
    for d in dias:
        i = loc + d
        resultado[d] = round(float(close.iloc[i]), 2) if i < len(close) else None
    return p0, resultado


def cargar_historico_reciente(datos_cache, n=30):
    """Carga las últimas n señales del CSV de test y enriquece con precios reales."""
    csv_path = OUTPUT_DIR / 'phase4v2_señales_test.csv'
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path, parse_dates=['fecha'])
    df = df.sort_values('fecha', ascending=False).head(n)

    registros = []
    for _, row in df.iterrows():
        ticker = row['ticker']
        fecha  = row['fecha']

        precio_caida = precio_10d = precio_20d = precio_30d = None
        if ticker in datos_cache:
            close  = datos_cache[ticker]['Close']
            result = precios_en_dias(close, fecha, dias=[10, 20, 30])
            if result:
                p0, dias_precios = result
                precio_caida = round(p0, 2)
                precio_10d   = dias_precios[10]
                precio_20d   = dias_precios[20]
                precio_30d   = dias_precios[30]

        registros.append({
            'ticker':         ticker,
            'fecha':          str(fecha.date()),
            'ret_1d':         round(float(row['ret_1d']), 3),
            'ret_10d':        round(float(row['ret_10d']), 3),
            'prob':           round(float(row['prob']), 3),
            'es_sistematico': int(row.get('es_sistematico', 0)),
            'tipo_caida':     'Sistémica' if row.get('es_sistematico', 0) == 1 else 'Idiosincrásica',
            'resultado':      'Ganó' if float(row['ret_10d']) > 1.0 else 'No ganó',
            'precio_caida':   precio_caida,
            'precio_10d':     precio_10d,
            'precio_20d':     precio_20d,
            'precio_30d':     precio_30d,
        })
    return registros


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print('=' * 55)
    print('  GENERATE SIGNALS — Finance Volatility Check')
    print('=' * 55)

    # Cargar modelo
    print('\n  [1/4] Cargando modelo...')
    model      = joblib.load(OUTPUT_DIR / 'model.pkl')
    medianas   = joblib.load(OUTPUT_DIR / 'medianas.pkl')
    features   = json.load(open(OUTPUT_DIR / 'features.json'))
    print(f'        Modelo OK | {len(features)} features')

    # Descargar SPY
    print('  [2/4] Descargando SPY...')
    try:
        spy_df = descargar('SPY')
    except DatoIncompletoError as e:
        registrar_pendiente(e.fecha)
        raise
    spy_ret_hoy = float(spy_df['Close'].pct_change().iloc[-1] * 100)
    if pd.isna(spy_ret_hoy):
        raise RuntimeError('SPY ret hoy sigue NaN tras reintentos — abortando para no exportar un día con datos no confiables')
    fecha_mercado = str(spy_df.index[-1].date())
    print(f'        SPY ret hoy: {spy_ret_hoy:+.2f}%  |  Fecha: {fecha_mercado}')

    # Escanear tickers y guardar datos en caché para reutilizar en histórico
    print(f'  [3/4] Escaneando {len(TICKERS)} tickers...')
    señales    = []
    datos_cache = {}

    for ticker in TICKERS:
        try:
            df = descargar(ticker)
            datos_cache[ticker] = df

            feats = calcular_features_hoy(df, spy_ret_hoy)
            if feats is None:
                continue

            feats['es_etf'] = int(ticker in ETFS)
            X_fila  = preparar_fila(feats, features, medianas)
            prob    = float(model.predict_proba(X_fila)[0][1])

            señal = {
                'ticker':         ticker,
                'fecha':          feats['fecha'],
                'ret_1d':         feats['ret_1d'],
                'zscore':         feats['zscore'],
                'prob':           round(prob, 3),
                'es_sistematico': feats['es_sistematico'],
                'tipo_caida':     'Sistémica' if feats['es_sistematico'] == 1 else 'Idiosincrásica',
                'idio_ret':       feats['idio_ret'],
                'dist_low_52w':   feats['dist_low_52w'],
                'rsi_14':         round(feats['rsi_14'], 1) if feats['rsi_14'] else None,
                'spy_ret':        feats['spy_ret'],
                'precio_cierre':  feats['precio_cierre'],
                'mag_ord':        feats['mag_ord'],
                'recomendacion':  'SEÑAL' if prob >= PROB_UMBRAL else 'Débil',
            }
            señales.append(señal)
            print(f'        [{ticker}] ret={feats["ret_1d"]:+.2f}%  prob={prob:.2f}  -> {señal["recomendacion"]}')

        except Exception as e:
            print(f'        [{ticker}] Error: {e}')

    señales.sort(key=lambda x: x['prob'], reverse=True)

    # Revisar días pendientes (Yahoo no publicó el dato a tiempo en un run anterior)
    print('  [3.5/4] Revisando días pendientes...')
    if not cargar_pendientes():
        print('        (sin días pendientes)')
    fechas_revisadas, señales_retro = revisar_pendientes(spy_df, datos_cache, model, medianas, features)

    # Señales históricas enriquecidas con precios reales
    historico = cargar_historico_reciente(datos_cache, n=30)

    # Exportar JSON
    print('  [4/4] Exportando JSON...')
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        'generated_at':    datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'market_date':     fecha_mercado,
        'spy_ret_hoy':     round(spy_ret_hoy, 3),
        'prob_umbral':     PROB_UMBRAL,
        'stats': {
            'tickers_analizados': len(TICKERS),
            'señales_hoy':        len(señales),
            'señales_fuertes':    sum(1 for s in señales if s['recomendacion'] == 'SEÑAL'),
        },
        'signals':   señales,
        'historico': historico,
        'revision_pendientes': {
            'fechas_revisadas': fechas_revisadas,
            'señales':          señales_retro,
        },
    }

    json_path = DOCS_DIR / 'signals_live.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f'        Guardado en {json_path}')
    print()
    print(f'  Senales detectadas hoy: {len(señales)}')
    for s in señales:
        print(f'    {s["ticker"]:<6} ret={s["ret_1d"]:+.2f}%  prob={s["prob"]:.2f}  {s["recomendacion"]}')
    if not señales:
        print('    (ninguna caida anomala hoy)')
    if fechas_revisadas:
        print(f'  Dias pendientes revisados: {fechas_revisadas}  |  Señales retroactivas: {len(señales_retro)}')
    print('=' * 55)


if __name__ == '__main__':
    main()
