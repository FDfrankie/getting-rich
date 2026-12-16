import json
import os
import sys
import threading
import time
import unittest
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crypto_trading.bitunix_client import BitunixClient
from crypto_trading.data_loader import CryptoDataLoader
from crypto_trading.feature_engineer import CryptoFeatureEngineer
from crypto_trading.testnet_client import BinanceTestnetClient
from web_ui.server import run_server
from worldquant_brain.alpha_vault import AlphaVault


class TestWebUIAndServices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_port = 8999
        cls.server_thread = threading.Thread(
            target=run_server,
            kwargs={"port": cls.test_port, "host": "127.0.0.1"},
            daemon=True,
        )
        cls.server_thread.start()
        time.sleep(1.5)

    def test_01_alpha_vault_qualification(self):
        """測試 Alpha Vault 門檻驗證與存取功能"""
        vault = AlphaVault(db_path=":memory:")
        res_fail = vault.save_alpha(
            name="Low_Sharpe_Alpha",
            expression="close / open",
            sharpe=0.8,
            fitness=0.7,
            turnover=15.0,
        )
        self.assertFalse(res_fail["success"])

        res_ok = vault.save_alpha(
            name="Super_Alpha",
            expression="rank(ts_argmax(high, 20))",
            sharpe=1.65,
            fitness=1.35,
            turnover=22.0,
        )
        self.assertTrue(res_ok["success"])
        alphas = vault.list_alphas()
        self.assertEqual(len(alphas), 1)
        self.assertEqual(alphas[0]["name"], "Super_Alpha")

        payout = vault.calculate_payout_projection(50000.0, 1.85, 32.0, is_consultant=True)
        self.assertEqual(payout["final_estimated_payout_usd"], 4800.0)

    def test_02_binance_testnet_client(self):
        """測試幣安測試網 Client 行情與 USDC 0費率掛單（離線 Mock 模式，不打實盤）"""
        from unittest.mock import patch

        with patch.dict(os.environ, {"BINANCE_TESTNET_API_KEY": "", "BINANCE_TESTNET_API_SECRET": ""}):
            client = BinanceTestnetClient(api_key="", api_secret="", settlement="USDC")
            client.exchange = None
            client.mock_mode = True
            ticker_usdc = client.fetch_ticker("BTC/USDC")
            self.assertIn("last", ticker_usdc)
            self.assertGreater(ticker_usdc["last"], 0)
            self.assertTrue(ticker_usdc.get("zero_fee_usdc"))

            usdt_client = BinanceTestnetClient(api_key="", api_secret="", settlement="USDT")
            usdt_client.exchange = None
            usdt_client.mock_mode = True
            ticker_usdt = usdt_client.fetch_ticker("BTC/USDT")
            self.assertFalse(ticker_usdt.get("zero_fee_usdc"))

            order_res = client.create_order("BTC/USDT", "buy", "market", 0.01)
            self.assertTrue(order_res["success"])

            pos = client.fetch_positions()
            self.assertIsInstance(pos, list)

    def test_03_bitunix_client(self):
        """測試 Bitunix 實盤對接客戶端 (含離線 Fail-Closed 與 Live Mock 報價驗證)"""
        from unittest.mock import MagicMock, patch
        client = BitunixClient()
        ticker = client.fetch_ticker("BTC/USDT")
        self.assertEqual(ticker["exchange"], "bitunix")
        self.assertIsNone(ticker["last"])
        self.assertEqual(ticker["status"], "OFFLINE")
        self.assertFalse(ticker["success"])

        bal = client.fetch_balance()
        self.assertIn("total_equity", bal)
        self.assertIsNone(bal["total_equity"])
        self.assertEqual(bal["error"], "BITUNIX_STANDBY_MODE")

        ord_fail = client.create_order("BTC/USDT", "BUY", "MARKET", 0.01)
        self.assertFalse(ord_fail["success"])
        self.assertEqual(ord_fail["error"], "TICKER_UNAVAILABLE")

        ord_limit = client.create_order("BTC/USDT", "BUY", "LIMIT", 0.01, price=68000.0)
        self.assertTrue(ord_limit["success"])

        client.is_live = True
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": {"lastPrice": "68000.0", "highPrice": "69000.0", "lowPrice": "67000.0", "volume": "1234.5"}}
        with patch("requests.get", return_value=mock_resp):
            live_t = client.fetch_ticker("BTC/USDT")
            self.assertEqual(live_t["exchange"], "bitunix")
            self.assertEqual(live_t["last"], 68000.0)
            self.assertEqual(live_t["status"], "LIVE")
            self.assertTrue(live_t["success"])

    def test_04_multi_asset_features(self):
        """測試多週期多幣種資料加載與特徵工程"""
        loader = CryptoDataLoader()
        df_1m = loader.fetch_ohlcv(limit=30, symbol="BTC/USDT", timeframe="1m")
        df_1h = loader.fetch_ohlcv(limit=30, symbol="ETH/USDT", timeframe="1h")
        self.assertEqual(len(df_1m), 30)
        self.assertEqual(len(df_1h), 30)

        fe = CryptoFeatureEngineer()
        btc_df = loader.fetch_ohlcv(limit=50, symbol="BTC/USDT")
        eth_df = loader.fetch_ohlcv(limit=50, symbol="ETH/USDT")
        sol_df = loader.fetch_ohlcv(limit=50, symbol="SOL/USDT")
        cross = fe.compute_multi_asset_cross_features({"BTC": btc_df, "ETH": eth_df, "SOL": sol_df})
        self.assertIn("ETH_corr_BTC_24", cross.columns)
        self.assertIn("SOL_to_ETH_ratio", cross.columns)

    def test_05_web_server_endpoints(self):
        """測試 Web Server 核心 API 路由響應"""
        base_url = f"http://127.0.0.1:{self.test_port}"

        with urlopen(f"{base_url}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("Antigravity Quant", html)

        with urlopen(f"{base_url}/api/status") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "online")

        with urlopen(f"{base_url}/api/crypto/account") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIn("total_equity", data)

        with urlopen(f"{base_url}/api/brain/alphas") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIn("roadmap", data)
            self.assertIn("payout_sample", data)

        with urlopen(f"{base_url}/api/taiwan/report") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIn("html_content", data)

        with urlopen(f"{base_url}/api/crypto/klines?symbol=BTC/USDT&interval=1m") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIn("candles", data)
            self.assertIn("overlay", data)
            self.assertIn("markers", data)
            self.assertGreater(len(data["candles"]), 0)

        with urlopen(f"{base_url}/api/crypto/klines?symbol=2330.TW&interval=1d") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIn("candles", data)

    def test_06_crypto_order_via_api(self):
        """測試透過 API 提交下單與平倉指令（沙盒與暫存 DB 隔離模式，不打真實測試網也不污染正式 SQLite）"""
        import tempfile
        from unittest.mock import patch
        from data_persistence.gdrive_sync import LocalPersistenceService
        from web_ui.auth import Role, auth_manager
        from web_ui.server import APP_STATE

        base_url = f"http://127.0.0.1:{self.test_port}"
        token = auth_manager.create_session("test_operator", Role.OPERATOR)
        sess = auth_manager.get_session(token) or {}
        auth_headers = {
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{self.test_port}",
            "Sec-Fetch-Site": "same-origin",
            "X-Session-Token": token,
            "X-CSRF-Token": str(sess.get("csrf_token", "")),
        }

        prev_mode = APP_STATE.execution_mode
        prev_sync = getattr(APP_STATE.active_bot, "sync", None)
        APP_STATE.execution_mode = "PAPER_SANDBOX"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            if prev_sync is not None:
                APP_STATE.active_bot.sync = LocalPersistenceService(db_path=os.path.join(td, "test_state.db"))
            try:
                with patch.object(
                    APP_STATE.testnet_client,
                    "fetch_ticker",
                    return_value={"symbol": "BTC/USDT", "last": 60000.0},
                ):
                    req = Request(
                        f"{base_url}/api/crypto/order",
                        data=json.dumps({"side": "BUY", "amount": 0.01, "symbol": "BTC/USDT"}).encode("utf-8"),
                        headers=auth_headers,
                    )
                    with urlopen(req) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(data["success"])

                    req_close = Request(
                        f"{base_url}/api/crypto/close_all",
                        data=b"{}",
                        headers=auth_headers,
                    )
                    with urlopen(req_close) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(data["success"])
            finally:
                APP_STATE.execution_mode = prev_mode
                if prev_sync is not None:
                    APP_STATE.active_bot.sync = prev_sync

    def test_external_crypto_headless_guard_respects_fresh_heartbeat(self):
        import tempfile
        from unittest.mock import patch
        from web_ui import server as srv_mod
        from web_ui.server import APP_STATE

        with tempfile.TemporaryDirectory() as td:
            hb_path = os.path.join(td, "crypto_bot_heartbeat.json")
            with open(hb_path, "w", encoding="utf-8") as fh:
                json.dump({"updated_at_utc": "2099-01-01T00:00:00+00:00", "total_equity_usdt": 5321.5}, fh)
            with patch.object(srv_mod, "DATA_DIR", td), patch.dict(
                os.environ, {"WEBUI_EMBEDDED_BOT": "false"}, clear=False
            ):
                prev_pyt = os.environ.pop("PYTEST_CURRENT_TEST", None)
                try:
                    self.assertTrue(APP_STATE._is_external_crypto_headless_active())
                finally:
                    if prev_pyt is not None:
                        os.environ["PYTEST_CURRENT_TEST"] = prev_pyt


if __name__ == "__main__":
    unittest.main()
