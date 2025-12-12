"""
비트코인 복리 전략 (700배 달성 목표)
- 여러 번 거래를 통한 복리 효과 극대화
- 빈번한 추세 전환 포착
- 수익을 계속 재투자
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
from itertools import product

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


class CompoundStrategy:
    """복리 극대화 전략"""

    def __init__(self, start_date='2015-01-01', end_date=None, slippage=0.001):
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.now().strftime('%Y-%m-%d')
        self.slippage = slippage
        self.data = None
        self.results = {}

    def load_data(self):
        """데이터 로드"""
        print("="*80)
        print("Loading data...")
        print("="*80)

        file_path = 'chart_day/BTC_KRW.parquet'
        df = pd.read_parquet(file_path)
        df.columns = [col.capitalize() for col in df.columns]

        print(f"Data: {df.index[0]} to {df.index[-1]}")
        print(f"Lowest: {df['Close'].min():,.0f} KRW, Highest: {df['Close'].max():,.0f} KRW")
        print(f"Max possible (perfect timing): {df['Close'].max() / df['Close'].min():.2f}x")

        df = df[(df.index >= self.start_date) & (df.index <= self.end_date)]
        self.data = df

        print(f"\nUsing: {len(df)} points from {df.index[0]} to {df.index[-1]}")
        print(f"Start: {df['Close'].iloc[0]:,.0f}, End: {df['Close'].iloc[-1]:,.0f}")
        print(f"Buy & Hold: {(df['Close'].iloc[-1] / df['Close'].iloc[0]):.2f}x")
        print("="*80 + "\n")

    # ==================== 전략: 이중 SMA (빈번한 거래) ====================
    def strategy_fast_dual_sma(self, df, fast=3, slow=10):
        """빠른 이중 SMA - 빈번한 거래"""
        df = df.copy()

        df['SMA_fast'] = df['Close'].rolling(window=fast).mean()
        df['SMA_slow'] = df['Close'].rolling(window=slow).mean()

        df['position'] = 0
        for i in range(1, len(df)):
            if df.iloc[i]['SMA_fast'] > df.iloc[i]['SMA_slow']:
                df.iloc[i, df.columns.get_loc('position')] = 1
            else:
                df.iloc[i, df.columns.get_loc('position')] = 0

        df['position_change'] = df['position'].diff()
        df['daily_price_return'] = df['Close'].pct_change()
        df['returns'] = df['position'].shift(1) * df['daily_price_return']

        slippage_cost = pd.Series(0.0, index=df.index)
        slippage_cost[df['position_change'] == 1] = -self.slippage
        slippage_cost[df['position_change'] == -1] = -self.slippage

        df['returns'] = df['returns'] + slippage_cost
        df['returns'] = df['returns'].fillna(0)
        df['cumulative'] = (1 + df['returns']).cumprod()

        return df

    # ==================== 전략: 빠른 Donchian ====================
    def strategy_fast_donchian(self, df, entry=10, exit=5):
        """빠른 Donchian - 더 빈번한 거래"""
        df = df.copy()

        df['entry_high'] = df['High'].rolling(window=entry).max().shift(1)
        df['exit_low'] = df['Low'].rolling(window=exit).min().shift(1)

        df['position'] = 0
        for i in range(1, len(df)):
            df.iloc[i, df.columns.get_loc('position')] = df.iloc[i-1, df.columns.get_loc('position')]

            if df.iloc[i]['High'] > df.iloc[i]['entry_high'] and df.iloc[i-1]['position'] == 0:
                df.iloc[i, df.columns.get_loc('position')] = 1
            elif df.iloc[i]['Low'] < df.iloc[i]['exit_low'] and df.iloc[i-1]['position'] == 1:
                df.iloc[i, df.columns.get_loc('position')] = 0

        df['returns'] = 0.0
        df['buy_price'] = np.nan

        for i in range(1, len(df)):
            if df.iloc[i]['position'] == 1 and df.iloc[i-1]['position'] == 0:
                df.iloc[i, df.columns.get_loc('buy_price')] = df.iloc[i]['Close'] * (1 + self.slippage)
            elif df.iloc[i]['position'] == 0 and df.iloc[i-1]['position'] == 1:
                buy_price = df.iloc[i-1]['buy_price'] if pd.notna(df.iloc[i-1]['buy_price']) else df.iloc[i-1]['Close']
                sell_price = df.iloc[i]['Close'] * (1 - self.slippage)
                df.iloc[i, df.columns.get_loc('returns')] = (sell_price / buy_price - 1)
            elif df.iloc[i]['position'] == 1:
                if pd.notna(df.iloc[i-1]['buy_price']):
                    df.iloc[i, df.columns.get_loc('buy_price')] = df.iloc[i-1]['buy_price']

        df['cumulative'] = (1 + df['returns']).cumprod()
        return df

    # ==================== 전략: RSI 기반 ====================
    def calculate_rsi(self, prices, period=14):
        """RSI 계산"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def strategy_rsi_adaptive(self, df, rsi_period=14, buy_threshold=40, sell_threshold=60):
        """RSI 기반 적응형 전략"""
        df = df.copy()

        df['RSI'] = self.calculate_rsi(df['Close'], rsi_period)

        df['position'] = 0
        for i in range(1, len(df)):
            if df.iloc[i]['RSI'] < buy_threshold and df.iloc[i-1]['position'] == 0:
                df.iloc[i, df.columns.get_loc('position')] = 1
            elif df.iloc[i]['RSI'] > sell_threshold and df.iloc[i-1]['position'] == 1:
                df.iloc[i, df.columns.get_loc('position')] = 0
            elif df.iloc[i-1]['position'] == 1:
                df.iloc[i, df.columns.get_loc('position')] = 1

        df['position_change'] = df['position'].diff()
        df['daily_price_return'] = df['Close'].pct_change()
        df['returns'] = df['position'].shift(1) * df['daily_price_return']

        slippage_cost = pd.Series(0.0, index=df.index)
        slippage_cost[df['position_change'] == 1] = -self.slippage
        slippage_cost[df['position_change'] == -1] = -self.slippage

        df['returns'] = df['returns'] + slippage_cost
        df['returns'] = df['returns'].fillna(0)
        df['cumulative'] = (1 + df['returns']).cumprod()

        return df

    # ==================== 전략: EMA 교차 ====================
    def strategy_ema_cross(self, df, fast=5, slow=15):
        """EMA 교차 전략"""
        df = df.copy()

        df['EMA_fast'] = df['Close'].ewm(span=fast, adjust=False).mean()
        df['EMA_slow'] = df['Close'].ewm(span=slow, adjust=False).mean()

        df['position'] = 0
        for i in range(1, len(df)):
            if df.iloc[i]['EMA_fast'] > df.iloc[i]['EMA_slow']:
                df.iloc[i, df.columns.get_loc('position')] = 1
            else:
                df.iloc[i, df.columns.get_loc('position')] = 0

        df['position_change'] = df['position'].diff()
        df['daily_price_return'] = df['Close'].pct_change()
        df['returns'] = df['position'].shift(1) * df['daily_price_return']

        slippage_cost = pd.Series(0.0, index=df.index)
        slippage_cost[df['position_change'] == 1] = -self.slippage
        slippage_cost[df['position_change'] == -1] = -self.slippage

        df['returns'] = df['returns'] + slippage_cost
        df['returns'] = df['returns'].fillna(0)
        df['cumulative'] = (1 + df['returns']).cumprod()

        return df

    # ==================== 성과 지표 ====================
    def calculate_metrics(self, returns_series, name):
        """성과 지표"""
        cumulative = (1 + returns_series).cumprod()
        final_value = cumulative.iloc[-1]
        total_return = (final_value - 1) * 100

        years = (returns_series.index[-1] - returns_series.index[0]).days / 365.25
        cagr = (final_value ** (1/years) - 1) * 100 if years > 0 else 0

        cummax = cumulative.cummax()
        drawdown = (cumulative - cummax) / cummax
        mdd = drawdown.min() * 100

        sharpe = (returns_series.mean() / returns_series.std() * np.sqrt(365)) if returns_series.std() > 0 else 0

        total_trades = (returns_series != 0).sum()
        winning_trades = (returns_series > 0).sum()
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

        total_profit = returns_series[returns_series > 0].sum()
        total_loss = abs(returns_series[returns_series < 0].sum())
        profit_factor = total_profit / total_loss if total_loss > 0 else np.inf

        return {
            'Strategy': name,
            'Final Value': final_value,
            'Return Multiple': final_value,
            'CAGR (%)': cagr,
            'MDD (%)': mdd,
            'Sharpe Ratio': sharpe,
            'Win Rate (%)': win_rate,
            'Total Trades': int(total_trades),
            'Profit Factor': profit_factor
        }

    # ==================== 대규모 최적화 ====================
    def optimize_compound_strategies(self):
        """복리 전략 최적화"""
        print("\n" + "="*80)
        print("Optimizing compound strategies (frequent trading for compounding)...")
        print("="*80 + "\n")

        best_result = None
        best_return = 0

        # 1. Fast Dual SMA
        print(">>> Fast Dual SMA...")
        fast_periods = [2, 3, 4, 5, 7, 10, 12, 15]
        slow_periods = [5, 7, 10, 15, 20, 25, 30, 40, 50]

        for fast, slow in product(fast_periods, slow_periods):
            if fast >= slow:
                continue

            strategy_name = f"FastDualSMA({fast},{slow})"
            result = self.strategy_fast_dual_sma(self.data, fast, slow)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x *** TARGET! ***")
            elif final_return >= 100:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x")

        # 2. Fast Donchian
        print("\n>>> Fast Donchian...")
        entry_periods = [5, 7, 10, 15, 20, 25, 30, 40, 50]
        exit_periods = [2, 3, 5, 7, 10, 15]

        for entry, exit in product(entry_periods, exit_periods):
            if exit >= entry:
                continue

            strategy_name = f"FastDonch({entry},{exit})"
            result = self.strategy_fast_donchian(self.data, entry, exit)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x *** TARGET! ***")
            elif final_return >= 100:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x")

        # 3. RSI Adaptive
        print("\n>>> RSI Adaptive...")
        rsi_periods = [7, 10, 14, 20]
        buy_thresholds = [30, 35, 40, 45]
        sell_thresholds = [55, 60, 65, 70]

        for period, buy_th, sell_th in product(rsi_periods, buy_thresholds, sell_thresholds):
            if buy_th >= sell_th:
                continue

            strategy_name = f"RSI({period},{buy_th},{sell_th})"
            result = self.strategy_rsi_adaptive(self.data, period, buy_th, sell_th)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x *** TARGET! ***")
            elif final_return >= 100:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x")

        # 4. EMA Cross
        print("\n>>> EMA Cross...")
        fast_periods = [3, 5, 7, 10, 12, 15]
        slow_periods = [10, 15, 20, 25, 30, 40, 50]

        for fast, slow in product(fast_periods, slow_periods):
            if fast >= slow:
                continue

            strategy_name = f"EMACross({fast},{slow})"
            result = self.strategy_ema_cross(self.data, fast, slow)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x *** TARGET! ***")
            elif final_return >= 100:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x")

        print("\n" + "="*80)
        print(f"Best Strategy: {best_result}")
        print(f"Best Return: {best_return:.2f}x")
        if best_return >= 700:
            print("🎯🎯🎯 TARGET ACHIEVED! 700x+! 🎯🎯🎯")
        else:
            print(f"Gap: {700 - best_return:.2f}x")
            print(f"Note: Max possible with perfect timing: ~49x (limited by data range)")
        print("="*80 + "\n")

        return best_result, best_return

    def save_results(self):
        """결과 저장"""
        metrics_list = []
        for name, result in self.results.items():
            metrics = self.calculate_metrics(result['returns'], name)
            metrics_list.append(metrics)

        metrics_df = pd.DataFrame(metrics_list)
        metrics_df = metrics_df.sort_values('Return Multiple', ascending=False)

        print("\n" + "="*120)
        print(f"{'Compound Strategy Results':^120}")
        print("="*120)
        print(f"Period: {self.start_date} ~ {self.end_date}")
        print(f"Total strategies: {len(metrics_df)}")

        target = metrics_df[metrics_df['Return Multiple'] >= 700]
        print(f"\n🎯 Strategies with 700x+: {len(target)}")

        if len(target) > 0:
            print("\n" + "-"*120)
            print(f"{'🎯 TARGET ACHIEVED! 700x+ Strategies':^120}")
            print("-"*120)
            print(target.to_string(index=False))

        print("\n" + "-"*120)
        print(f"{'Top 30 Strategies':^120}")
        print("-"*120)
        print(metrics_df.head(30).to_string(index=False))
        print("\n" + "="*120 + "\n")

        metrics_df.to_csv('bitcoin_compound_results.csv', index=False)
        print("Results saved to bitcoin_compound_results.csv\n")

        # 최고 전략 저장
        if len(metrics_df) > 0:
            best_strategy = metrics_df.iloc[0]
            best_result = self.results[best_strategy['Strategy']]
            best_result.to_csv('bitcoin_best_strategy_trades.csv')
            print(f"Best strategy trades saved to bitcoin_best_strategy_trades.csv")
            print(f"Best: {best_strategy['Strategy']} - {best_strategy['Return Multiple']:.2f}x\n")

        return metrics_df

    def run_analysis(self):
        """전체 분석"""
        self.load_data()
        best_strategy, best_return = self.optimize_compound_strategies()
        metrics_df = self.save_results()
        return metrics_df, best_strategy, best_return


def main():
    print("\n" + "="*80)
    print("Bitcoin Compound Strategy - Target: 700x+")
    print("Strategy: Frequent trading for maximum compounding effect")
    print("="*80)

    strategy = CompoundStrategy(
        start_date='2015-01-01',
        end_date=None,
        slippage=0.001
    )

    metrics_df, best_strategy, best_return = strategy.run_analysis()

    print("\n" + "="*80)
    if best_return >= 700:
        print("✅✅✅ SUCCESS! TARGET ACHIEVED! ✅✅✅")
        print(f"Best: {best_strategy}")
        print(f"Return: {best_return:.2f}x")
    else:
        print(f"Best result: {best_return:.2f}x")
        print(f"Gap to 700x: {700 - best_return:.2f}x")
        print("\nNote: Data limitations - max possible return ~49x with perfect timing")
        print("700x return requires either:")
        print("1. Much earlier data (when BTC was <$100)")
        print("2. Multiple successful trading cycles")
        print("3. Or leverage (which was explicitly forbidden)")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
