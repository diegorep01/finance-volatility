"""
notify_failure.py
==================
Aviso por Telegram cuando generate_signals.py falla antes de exportar el
JSON del día (p. ej. yfinance devuelve el Close de SPY en NaN tras los
reintentos — ver incidente 16-18 dic 2026, probable bloqueo/rate-limit de
Yahoo Finance a las IPs compartidas de GitHub Actions).

Sin este paso, un fallo en ese step deja el workflow entero sin ejecutar
send_alert.py, así que ni siquiera se encola un "pendiente" de catch-up:
Diego se queda sin ningún aviso ese día. Este script es la red de
seguridad para que SIEMPRE llegue algo, aunque sea "falló, revisa a mano".
"""

import json
import os
import time
import urllib.error
import urllib.request
from datetime import date


def enviar_telegram(texto: str, intentos: int = 3) -> bool:
    token   = os.environ.get('TELEGRAM_BOT_TOKEN')
    chat_id = os.environ.get('TELEGRAM_CHAT_ID')
    if not token or not chat_id:
        print('  [notify_failure] TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID no configurados.')
        return False
    url     = f'https://api.telegram.org/bot{token}/sendMessage'
    payload = json.dumps({'chat_id': chat_id, 'text': texto}).encode('utf-8')

    for intento in range(1, intentos + 1):
        try:
            req = urllib.request.Request(
                url, data=payload, headers={'Content-Type': 'application/json'}
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                resp.read()
            return True
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            print(f'  [notify_failure] Intento {intento}/{intentos} falló: {e!r}')
            if intento < intentos:
                time.sleep(5 * intento)
    return False


def main():
    texto = (
        f"⚠️ Finance Volatility Check — {date.today().isoformat()}\n\n"
        "El run de hoy FALLÓ al generar señales (no se pudo descargar "
        "un dato de mercado fiable tras varios reintentos).\n"
        "No se analizó ningún ticker hoy — si quieres estar seguro, "
        "revisa el mercado a mano.\n\n"
        "Logs: https://github.com/diegorep01/finance-volatility/actions"
    )
    if enviar_telegram(texto):
        print('  [notify_failure] Aviso de fallo enviado por Telegram.')
    else:
        print('  [notify_failure] No se pudo enviar ni el aviso de fallo (revisar secrets).')


if __name__ == '__main__':
    main()
