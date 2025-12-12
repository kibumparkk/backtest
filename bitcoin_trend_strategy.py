"""
비트코인 추세추종 전략 백테스팅
목표: 700배 이상 수익률 달성
조건:
- 슬리피지 0.1% (0.001)
- 비트코인만 (BTC_KRW)
- 롱 온리 (숏 금지)
- 레버리지 금지
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
from itertools import product

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


class BitcoinTrendStrategy:
    """비트코인 추세추종 전략 클래스"""

    def __init__(self, start_date='2018-01-01', end_date=None, slippage=0.001):
        """
        Args:
            start_date: 백테스트 시작일
            end_date: 백테스트 종료일
            slippage: 슬리피지 (default: 0.1%)
        """
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.now().strftime('%Y-%m-%d')
        self.slippage = slippage
        self.data = None
        self.results = {}

    def load_data(self):
        """비트코인 데이터 로드"""
        print("="*80)
        print("Loading Bitcoin data...")
        print("="*80)

        file_path = 'chart_day/BTC_KRW.parquet'
        print(f"\nLoading from {file_path}...")
        df = pd.read_parquet(file_path)

        df.columns = [col.capitalize() for col in df.columns]
        df = df[(df.index >= self.start_date) & (df.index <= self.end_date)]

        self.data = df
        print(f"Loaded {len(df)} data points from {df.index[0]} to {df.index[-1]}")
        print(f"Starting price: {df['Close'].iloc[0]:,.0f} KRW")
        print(f"Ending price: {df['Close'].iloc[-1]:,.0f} KRW")
        print(f"Buy & Hold return: {(df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100:.2f}%")
        print("="*80 + "\n")

    # ==================== 전략 1: Donchian Channel ====================
    def strategy_donchian(self, df, entry_period=20, exit_period=10):
        """
        Donchian Channel 전략 (터틀 트레이딩 방식)
        - N일 최고가 돌파 시 매수
        - M일 최저가 하향 돌파 시 매도
        """
        df = df.copy()

        df['entry_high'] = df['High'].rolling(window=entry_period).max().shift(1)
        df['exit_low'] = df['Low'].rolling(window=exit_period).min().shift(1)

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

    # ==================== 전략 2: Dual SMA ====================
    def strategy_dual_sma(self, df, fast_period=10, slow_period=50):
        """
        이중 이동평균 교차 전략
        - 단기 SMA가 장기 SMA 상향 돌파 시 매수
        - 단기 SMA가 장기 SMA 하향 돌파 시 매도
        """
        df = df.copy()

        df['SMA_fast'] = df['Close'].rolling(window=fast_period).mean()
        df['SMA_slow'] = df['Close'].rolling(window=slow_period).mean()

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

    # ==================== 전략 3: Triple EMA ====================
    def strategy_triple_ema(self, df, fast=5, mid=20, slow=50):
        """
        삼중 지수이동평균 전략
        - 빠른 EMA > 중간 EMA > 느린 EMA 시 매수
        - 그 외 매도
        """
        df = df.copy()

        df['EMA_fast'] = df['Close'].ewm(span=fast, adjust=False).mean()
        df['EMA_mid'] = df['Close'].ewm(span=mid, adjust=False).mean()
        df['EMA_slow'] = df['Close'].ewm(span=slow, adjust=False).mean()

        df['position'] = 0
        for i in range(len(df)):
            if df.iloc[i]['EMA_fast'] > df.iloc[i]['EMA_mid'] > df.iloc[i]['EMA_slow']:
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

    # ==================== 전략 4: ATR Volatility Breakout ====================
    def calculate_atr(self, df, period=14):
        """ATR 계산"""
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())

        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        atr = true_range.rolling(window=period).mean()

        return atr

    def strategy_atr_breakout(self, df, atr_period=14, multiplier=2.0):
        """
        ATR 기반 변동성 돌파 전략
        - 가격이 (전일 종가 + ATR * multiplier) 돌파 시 매수
        - 가격이 (전일 종가 - ATR * multiplier) 하향 돌파 시 매도
        """
        df = df.copy()

        df['ATR'] = self.calculate_atr(df, atr_period)
        df['upper_band'] = df['Close'].shift(1) + df['ATR'].shift(1) * multiplier
        df['lower_band'] = df['Close'].shift(1) - df['ATR'].shift(1) * multiplier

        df['position'] = 0
        for i in range(1, len(df)):
            df.iloc[i, df.columns.get_loc('position')] = df.iloc[i-1, df.columns.get_loc('position')]

            if df.iloc[i]['Close'] > df.iloc[i]['upper_band'] and df.iloc[i-1]['position'] == 0:
                df.iloc[i, df.columns.get_loc('position')] = 1
            elif df.iloc[i]['Close'] < df.iloc[i]['lower_band'] and df.iloc[i-1]['position'] == 1:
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

    # ==================== 전략 5: 단순 추세 SMA ====================
    def strategy_simple_sma(self, df, sma_period=50):
        """
        단순 SMA 전략
        - 가격이 SMA 위에 있으면 매수
        - 가격이 SMA 아래 있으면 매도
        """
        df = df.copy()

        df['SMA'] = df['Close'].rolling(window=sma_period).mean()
        df['position'] = np.where(df['Close'] > df['SMA'], 1, 0)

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

    # ==================== 성과 지표 계산 ====================
    def calculate_metrics(self, returns_series, name):
        """성과 지표 계산"""
        cumulative = (1 + returns_series).cumprod()

        total_return = (cumulative.iloc[-1] - 1) * 100

        years = (returns_series.index[-1] - returns_series.index[0]).days / 365.25
        cagr = (cumulative.iloc[-1] ** (1/years) - 1) * 100 if years > 0 else 0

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

        final_value = cumulative.iloc[-1]

        return {
            'Strategy': name,
            'Final Value': final_value,
            'Total Return (%)': total_return,
            'Return Multiple': final_value,
            'CAGR (%)': cagr,
            'MDD (%)': mdd,
            'Sharpe Ratio': sharpe,
            'Win Rate (%)': win_rate,
            'Total Trades': int(total_trades),
            'Profit Factor': profit_factor
        }

    # ==================== 파라미터 최적화 ====================
    def optimize_strategies(self):
        """여러 파라미터로 전략 최적화"""
        print("\n" + "="*80)
        print("Optimizing strategies with various parameters...")
        print("="*80 + "\n")

        best_result = None
        best_return = 0

        # 1. Donchian Channel 최적화
        print(">>> Testing Donchian Channel strategies...")
        entry_periods = [10, 20, 30, 40, 50, 60]
        exit_periods = [5, 10, 15, 20]

        for entry, exit in product(entry_periods, exit_periods):
            if exit >= entry:
                continue

            strategy_name = f"Donchian({entry},{exit})"
            result = self.strategy_donchian(self.data, entry, exit)
            final_return = result['cumulative'].iloc[-1]

            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            print(f"  {strategy_name}: {final_return:.2f}x return ({(final_return-1)*100:.2f}%)")

        # 2. Dual SMA 최적화
        print("\n>>> Testing Dual SMA strategies...")
        fast_periods = [5, 10, 15, 20, 30]
        slow_periods = [30, 50, 100, 150, 200]

        for fast, slow in product(fast_periods, slow_periods):
            if fast >= slow:
                continue

            strategy_name = f"DualSMA({fast},{slow})"
            result = self.strategy_dual_sma(self.data, fast, slow)
            final_return = result['cumulative'].iloc[-1]

            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            print(f"  {strategy_name}: {final_return:.2f}x return ({(final_return-1)*100:.2f}%)")

        # 3. Triple EMA 최적화
        print("\n>>> Testing Triple EMA strategies...")
        fast_vals = [3, 5, 8, 10]
        mid_vals = [15, 20, 30]
        slow_vals = [50, 100, 150]

        for fast, mid, slow in product(fast_vals, mid_vals, slow_vals):
            if not (fast < mid < slow):
                continue

            strategy_name = f"TripleEMA({fast},{mid},{slow})"
            result = self.strategy_triple_ema(self.data, fast, mid, slow)
            final_return = result['cumulative'].iloc[-1]

            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            print(f"  {strategy_name}: {final_return:.2f}x return ({(final_return-1)*100:.2f}%)")

        # 4. ATR Breakout 최적화
        print("\n>>> Testing ATR Breakout strategies...")
        atr_periods = [10, 14, 20, 30]
        multipliers = [1.0, 1.5, 2.0, 2.5, 3.0]

        for period, mult in product(atr_periods, multipliers):
            strategy_name = f"ATR({period},{mult})"
            result = self.strategy_atr_breakout(self.data, period, mult)
            final_return = result['cumulative'].iloc[-1]

            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            print(f"  {strategy_name}: {final_return:.2f}x return ({(final_return-1)*100:.2f}%)")

        # 5. Simple SMA 최적화
        print("\n>>> Testing Simple SMA strategies...")
        sma_periods = [10, 20, 30, 50, 100, 150, 200]

        for period in sma_periods:
            strategy_name = f"SimpleSMA({period})"
            result = self.strategy_simple_sma(self.data, period)
            final_return = result['cumulative'].iloc[-1]

            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            print(f"  {strategy_name}: {final_return:.2f}x return ({(final_return-1)*100:.2f}%)")

        print("\n" + "="*80)
        print(f"Best Strategy: {best_result}")
        print(f"Best Return: {best_return:.2f}x ({(best_return-1)*100:.2f}%)")
        print("="*80 + "\n")

        return best_result, best_return

    # ==================== 시각화 ====================
    def plot_results(self, top_n=10, save_path='bitcoin_trend_strategy_results.png'):
        """결과 시각화"""
        print("\n" + "="*80)
        print("Creating visualization...")
        print("="*80 + "\n")

        # 성과 지표 계산
        metrics_list = []
        for name, result in self.results.items():
            metrics = self.calculate_metrics(result['returns'], name)
            metrics_list.append(metrics)

        metrics_df = pd.DataFrame(metrics_list)
        metrics_df = metrics_df.sort_values('Return Multiple', ascending=False)

        # 상위 N개 전략 선택
        top_strategies = metrics_df.head(top_n)

        # 시각화
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

        # 1. 누적 수익률 비교 (상위 전략)
        ax1 = fig.add_subplot(gs[0, :])
        for idx, row in top_strategies.iterrows():
            strategy_name = row['Strategy']
            result = self.results[strategy_name]
            ax1.plot(result.index, result['cumulative'],
                    label=f"{strategy_name} ({row['Return Multiple']:.1f}x)",
                    linewidth=2, alpha=0.7)

        ax1.axhline(y=700, color='red', linestyle='--', linewidth=2, label='Target: 700x', alpha=0.8)
        ax1.set_title(f'Top {top_n} Strategies - Cumulative Returns', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Return Multiple', fontsize=12)
        ax1.set_xlabel('Date', fontsize=12)
        ax1.legend(loc='upper left', fontsize=9, ncol=2)
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')

        # 2. 총 수익률 비교 (상위 20개)
        ax2 = fig.add_subplot(gs[1, :])
        top_20 = metrics_df.head(20)
        colors = ['green' if x >= 700 else 'orange' if x >= 500 else 'red'
                 for x in top_20['Return Multiple']]
        ax2.barh(range(len(top_20)), top_20['Return Multiple'], color=colors, alpha=0.7)
        ax2.set_yticks(range(len(top_20)))
        ax2.set_yticklabels(top_20['Strategy'], fontsize=9)
        ax2.axvline(x=700, color='red', linestyle='--', linewidth=2, label='Target: 700x')
        ax2.set_xlabel('Return Multiple', fontsize=11)
        ax2.set_title('Top 20 Strategies - Return Multiple', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='x')

        # 3. CAGR vs MDD (상위 50개)
        ax3 = fig.add_subplot(gs[2, 0])
        top_50 = metrics_df.head(50)
        scatter = ax3.scatter(top_50['MDD (%)'], top_50['CAGR (%)'],
                            s=100, alpha=0.6, c=top_50['Return Multiple'],
                            cmap='RdYlGn', vmin=0, vmax=1000)
        ax3.set_xlabel('MDD (%)', fontsize=11)
        ax3.set_ylabel('CAGR (%)', fontsize=11)
        ax3.set_title('Risk-Return Profile (Top 50)', fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax3, label='Return Multiple')

        # 4. Sharpe Ratio (상위 20개)
        ax4 = fig.add_subplot(gs[2, 1])
        top_20_sharpe = top_20.sort_values('Sharpe Ratio', ascending=True)
        colors = ['green' if x > 2 else 'orange' if x > 1 else 'red'
                 for x in top_20_sharpe['Sharpe Ratio']]
        ax4.barh(range(len(top_20_sharpe)), top_20_sharpe['Sharpe Ratio'],
                color=colors, alpha=0.7)
        ax4.set_yticks(range(len(top_20_sharpe)))
        ax4.set_yticklabels(top_20_sharpe['Strategy'], fontsize=9)
        ax4.set_xlabel('Sharpe Ratio', fontsize=11)
        ax4.set_title('Sharpe Ratio (Top 20)', fontsize=13, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='x')

        # 5. Win Rate vs Profit Factor (상위 50개)
        ax5 = fig.add_subplot(gs[2, 2])
        top_50_pf = top_50[top_50['Profit Factor'] != np.inf]
        scatter = ax5.scatter(top_50_pf['Win Rate (%)'], top_50_pf['Profit Factor'],
                            s=100, alpha=0.6, c=top_50_pf['Return Multiple'],
                            cmap='RdYlGn', vmin=0, vmax=1000)
        ax5.set_xlabel('Win Rate (%)', fontsize=11)
        ax5.set_ylabel('Profit Factor', fontsize=11)
        ax5.set_title('Win Rate vs Profit Factor (Top 50)', fontsize=13, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax5, label='Return Multiple')

        # 6. 최고 성과 전략 상세 (드로우다운)
        ax6 = fig.add_subplot(gs[3, :])
        best_strategy = top_strategies.iloc[0]
        best_result = self.results[best_strategy['Strategy']]

        cummax = best_result['cumulative'].cummax()
        drawdown = (best_result['cumulative'] - cummax) / cummax * 100
        ax6.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        ax6.plot(drawdown.index, drawdown, color='darkred', linewidth=2)
        ax6.set_title(f"Best Strategy ({best_strategy['Strategy']}) - Drawdown Over Time",
                     fontsize=14, fontweight='bold')
        ax6.set_ylabel('Drawdown (%)', fontsize=12)
        ax6.set_xlabel('Date', fontsize=12)
        ax6.grid(True, alpha=0.3)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Chart saved to {save_path}\n")
        plt.close()

        return metrics_df

    def print_summary(self, metrics_df):
        """결과 요약 출력"""
        print("\n" + "="*120)
        print(f"{'Bitcoin Trend Strategy Results':^120}")
        print("="*120)
        print(f"\nPeriod: {self.start_date} ~ {self.end_date}")
        print(f"Slippage: {self.slippage*100}%")
        print(f"Total strategies tested: {len(metrics_df)}")

        # 700배 이상 달성한 전략들
        target_achieved = metrics_df[metrics_df['Return Multiple'] >= 700]
        print(f"\n✅ Strategies achieving 700x+ return: {len(target_achieved)}")

        if len(target_achieved) > 0:
            print("\n" + "-"*120)
            print(f"{'Top Strategies (700x+ return)':^120}")
            print("-"*120)
            pd.set_option('display.max_columns', None)
            pd.set_option('display.width', 120)
            print(target_achieved.head(20).to_string(index=False))

        print("\n" + "-"*120)
        print(f"{'Top 20 Strategies Overall':^120}")
        print("-"*120)
        print(metrics_df.head(20).to_string(index=False))

        print("\n" + "="*120 + "\n")

    def run_full_analysis(self):
        """전체 분석 실행"""
        self.load_data()
        best_strategy, best_return = self.optimize_strategies()
        metrics_df = self.plot_results(top_n=10)
        self.print_summary(metrics_df)

        # 결과 저장
        print("Saving results to CSV...")
        metrics_df.to_csv('bitcoin_trend_strategy_results.csv', index=False)
        print("Results saved to bitcoin_trend_strategy_results.csv\n")

        return metrics_df


def main():
    """메인 함수"""
    print("\n" + "="*80)
    print("Bitcoin Trend Strategy Backtesting")
    print("Target: 700x+ return")
    print("="*80)

    strategy = BitcoinTrendStrategy(
        start_date='2018-01-01',
        end_date=None,
        slippage=0.001  # 0.1%
    )

    metrics_df = strategy.run_full_analysis()

    print("\n" + "="*80)
    print("Analysis completed!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
