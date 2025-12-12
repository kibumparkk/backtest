"""
비트코인 공격적 추세추종 전략 (700배 달성 목표)
- 더 넓은 파라미터 범위
- 더 긴 보유 기간
- 복합 조건 사용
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


class AggressiveBitcoinStrategy:
    """공격적 비트코인 전략"""

    def __init__(self, start_date='2015-01-01', end_date=None, slippage=0.001):
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.now().strftime('%Y-%m-%d')
        self.slippage = slippage
        self.data = None
        self.results = {}

    def load_data(self):
        """비트코인 데이터 로드 (최대한 오래된 데이터부터)"""
        print("="*80)
        print("Loading Bitcoin data...")
        print("="*80)

        file_path = 'chart_day/BTC_KRW.parquet'
        df = pd.read_parquet(file_path)
        df.columns = [col.capitalize() for col in df.columns]

        # 가용한 데이터 확인
        print(f"Available data range: {df.index[0]} to {df.index[-1]}")

        # 날짜 필터링
        df = df[(df.index >= self.start_date) & (df.index <= self.end_date)]

        self.data = df
        print(f"Using data: {len(df)} points from {df.index[0]} to {df.index[-1]}")
        print(f"Starting price: {df['Close'].iloc[0]:,.0f} KRW")
        print(f"Ending price: {df['Close'].iloc[-1]:,.0f} KRW")
        print(f"Buy & Hold return: {(df['Close'].iloc[-1] / df['Close'].iloc[0]):.2f}x")
        print("="*80 + "\n")

    # ==================== 전략 1: 매우 느린 SMA ====================
    def strategy_ultra_slow_sma(self, df, sma_period=100):
        """초장기 SMA 전략"""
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

    # ==================== 전략 2: 극단적 Donchian ====================
    def strategy_extreme_donchian(self, df, entry_period=100, exit_period=20):
        """매우 긴 기간 Donchian Channel"""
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

    # ==================== 전략 3: 복합 조건 (SMA + Momentum) ====================
    def strategy_sma_momentum(self, df, sma_period=50, momentum_period=20):
        """SMA와 모멘텀 복합 전략"""
        df = df.copy()

        df['SMA'] = df['Close'].rolling(window=sma_period).mean()
        df['momentum'] = df['Close'] / df['Close'].shift(momentum_period) - 1

        # 조건 1: 가격이 SMA 위
        # 조건 2: 모멘텀이 양수
        df['position'] = np.where((df['Close'] > df['SMA']) & (df['momentum'] > 0), 1, 0)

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

    # ==================== 전략 4: 이중 타임프레임 SMA ====================
    def strategy_dual_timeframe_sma(self, df, short_sma=20, long_sma=100):
        """단기 SMA > 장기 SMA일 때만 매수"""
        df = df.copy()

        df['SMA_short'] = df['Close'].rolling(window=short_sma).mean()
        df['SMA_long'] = df['Close'].rolling(window=long_sma).mean()

        # 단기 SMA가 장기 SMA 위에 있고, 가격이 단기 SMA 위에 있을 때
        df['position'] = np.where((df['SMA_short'] > df['SMA_long']) & (df['Close'] > df['SMA_short']), 1, 0)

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

    # ==================== 전략 5: Buy and Hold ====================
    def strategy_buy_hold(self, df):
        """단순 바이 앤 홀드"""
        df = df.copy()
        df['position'] = 1
        df['daily_price_return'] = df['Close'].pct_change()
        df['returns'] = df['daily_price_return']

        # 첫 매수 시 슬리피지
        df.iloc[0, df.columns.get_loc('returns')] = -self.slippage

        df['returns'] = df['returns'].fillna(0)
        df['cumulative'] = (1 + df['returns']).cumprod()

        return df

    # ==================== 성과 지표 ====================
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

    # ==================== 대규모 최적화 ====================
    def optimize_all_strategies(self):
        """더 넓은 파라미터 범위로 최적화"""
        print("\n" + "="*80)
        print("Optimizing with extended parameter ranges...")
        print("="*80 + "\n")

        best_result = None
        best_return = 0

        # 1. Buy & Hold 기준
        print(">>> Buy & Hold baseline...")
        result = self.strategy_buy_hold(self.data)
        final_return = result['cumulative'].iloc[-1]
        self.results['BuyHold'] = result
        print(f"  BuyHold: {final_return:.2f}x return ({(final_return-1)*100:.2f}%)")

        if final_return > best_return:
            best_return = final_return
            best_result = 'BuyHold'

        # 2. Ultra Slow SMA (10~500일)
        print("\n>>> Testing Ultra Slow SMA strategies...")
        sma_periods = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 175, 200, 250, 300, 350, 400, 450, 500]

        for period in sma_periods:
            strategy_name = f"UltraSMA({period})"
            result = self.strategy_ultra_slow_sma(self.data, period)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            print(f"  {strategy_name}: {final_return:.2f}x ({(final_return-1)*100:.2f}%)")

        # 3. Extreme Donchian
        print("\n>>> Testing Extreme Donchian strategies...")
        entry_periods = [20, 40, 60, 80, 100, 150, 200, 250, 300]
        exit_periods = [5, 10, 15, 20, 30, 40, 50]

        for entry, exit in product(entry_periods, exit_periods):
            if exit >= entry:
                continue

            strategy_name = f"ExtremeDonchian({entry},{exit})"
            result = self.strategy_extreme_donchian(self.data, entry, exit)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x ({(final_return-1)*100:.2f}%) *** TARGET ACHIEVED ***")
            elif final_return >= 100:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x ({(final_return-1)*100:.2f}%)")

        # 4. SMA + Momentum
        print("\n>>> Testing SMA + Momentum strategies...")
        sma_periods = [10, 20, 30, 50, 75, 100, 150, 200]
        momentum_periods = [10, 20, 30, 50, 75, 100]

        for sma, mom in product(sma_periods, momentum_periods):
            strategy_name = f"SMAMomentum({sma},{mom})"
            result = self.strategy_sma_momentum(self.data, sma, mom)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x ({(final_return-1)*100:.2f}%) *** TARGET ACHIEVED ***")
            elif final_return >= 100:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x ({(final_return-1)*100:.2f}%)")

        # 5. Dual Timeframe SMA
        print("\n>>> Testing Dual Timeframe SMA strategies...")
        short_periods = [5, 10, 15, 20, 30, 40, 50]
        long_periods = [50, 75, 100, 150, 200, 250, 300]

        for short, long in product(short_periods, long_periods):
            if short >= long:
                continue

            strategy_name = f"DualTF({short},{long})"
            result = self.strategy_dual_timeframe_sma(self.data, short, long)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x ({(final_return-1)*100:.2f}%) *** TARGET ACHIEVED ***")
            elif final_return >= 100:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x ({(final_return-1)*100:.2f}%)")

        print("\n" + "="*80)
        print(f"Best Strategy: {best_result}")
        print(f"Best Return: {best_return:.2f}x ({(best_return-1)*100:.2f}%)")
        if best_return >= 700:
            print("🎯 TARGET ACHIEVED! 700x+ return!")
        else:
            print(f"❌ Target not achieved. Gap: {700 - best_return:.2f}x")
        print("="*80 + "\n")

        return best_result, best_return

    def plot_results(self, top_n=15, save_path='bitcoin_aggressive_strategy_results.png'):
        """결과 시각화"""
        print("Creating visualization...")

        metrics_list = []
        for name, result in self.results.items():
            metrics = self.calculate_metrics(result['returns'], name)
            metrics_list.append(metrics)

        metrics_df = pd.DataFrame(metrics_list)
        metrics_df = metrics_df.sort_values('Return Multiple', ascending=False)

        top_strategies = metrics_df.head(top_n)

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

        # 1. 누적 수익률
        ax1 = fig.add_subplot(gs[0, :])
        for idx, row in top_strategies.iterrows():
            strategy_name = row['Strategy']
            result = self.results[strategy_name]
            ax1.plot(result.index, result['cumulative'],
                    label=f"{strategy_name} ({row['Return Multiple']:.1f}x)",
                    linewidth=2, alpha=0.7)

        ax1.axhline(y=700, color='red', linestyle='--', linewidth=3, label='Target: 700x', alpha=0.8)
        ax1.set_title(f'Top {top_n} Strategies - Cumulative Returns', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Return Multiple', fontsize=12)
        ax1.set_xlabel('Date', fontsize=12)
        ax1.legend(loc='upper left', fontsize=8, ncol=2)
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')

        # 2. 총 수익률 비교
        ax2 = fig.add_subplot(gs[1, :])
        top_30 = metrics_df.head(30)
        colors = ['darkgreen' if x >= 700 else 'green' if x >= 500 else 'orange' if x >= 300 else 'red'
                 for x in top_30['Return Multiple']]
        ax2.barh(range(len(top_30)), top_30['Return Multiple'], color=colors, alpha=0.7)
        ax2.set_yticks(range(len(top_30)))
        ax2.set_yticklabels(top_30['Strategy'], fontsize=8)
        ax2.axvline(x=700, color='red', linestyle='--', linewidth=2, label='Target: 700x')
        ax2.set_xlabel('Return Multiple', fontsize=11)
        ax2.set_title('Top 30 Strategies - Return Multiple', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='x')

        # 3. CAGR vs MDD
        ax3 = fig.add_subplot(gs[2, 0])
        top_50 = metrics_df.head(50)
        scatter = ax3.scatter(top_50['MDD (%)'], top_50['CAGR (%)'],
                            s=150, alpha=0.6, c=top_50['Return Multiple'],
                            cmap='RdYlGn', vmin=0)
        ax3.set_xlabel('MDD (%)', fontsize=11)
        ax3.set_ylabel('CAGR (%)', fontsize=11)
        ax3.set_title('Risk-Return Profile (Top 50)', fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax3, label='Return Multiple')

        # 4. Sharpe Ratio
        ax4 = fig.add_subplot(gs[2, 1])
        top_20_sharpe = top_strategies.head(20).sort_values('Sharpe Ratio', ascending=True)
        colors = ['green' if x > 2 else 'orange' if x > 1 else 'red'
                 for x in top_20_sharpe['Sharpe Ratio']]
        ax4.barh(range(len(top_20_sharpe)), top_20_sharpe['Sharpe Ratio'],
                color=colors, alpha=0.7)
        ax4.set_yticks(range(len(top_20_sharpe)))
        ax4.set_yticklabels(top_20_sharpe['Strategy'], fontsize=9)
        ax4.set_xlabel('Sharpe Ratio', fontsize=11)
        ax4.set_title('Sharpe Ratio (Top 20)', fontsize=13, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='x')

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Chart saved to {save_path}\n")
        plt.close()

        return metrics_df

    def print_summary(self, metrics_df):
        """결과 요약"""
        print("\n" + "="*120)
        print(f"{'Aggressive Bitcoin Strategy Results':^120}")
        print("="*120)
        print(f"Period: {self.start_date} ~ {self.end_date}")
        print(f"Slippage: {self.slippage*100}%")
        print(f"Total strategies tested: {len(metrics_df)}")

        target_achieved = metrics_df[metrics_df['Return Multiple'] >= 700]
        print(f"\n🎯 Strategies achieving 700x+ return: {len(target_achieved)}")

        if len(target_achieved) > 0:
            print("\n" + "-"*120)
            print(f"{'🎯 TARGET ACHIEVED! Strategies with 700x+ return':^120}")
            print("-"*120)
            pd.set_option('display.max_columns', None)
            pd.set_option('display.width', 120)
            print(target_achieved.to_string(index=False))

        print("\n" + "-"*120)
        print(f"{'Top 30 Strategies Overall':^120}")
        print("-"*120)
        print(metrics_df.head(30).to_string(index=False))
        print("\n" + "="*120 + "\n")

    def run_full_analysis(self):
        """전체 분석"""
        self.load_data()
        best_strategy, best_return = self.optimize_all_strategies()
        metrics_df = self.plot_results(top_n=15)
        self.print_summary(metrics_df)

        print("Saving results...")
        metrics_df.to_csv('bitcoin_aggressive_strategy_results.csv', index=False)
        print("Results saved to bitcoin_aggressive_strategy_results.csv\n")

        return metrics_df, best_strategy, best_return


def main():
    print("\n" + "="*80)
    print("Aggressive Bitcoin Strategy - Target: 700x+ return")
    print("="*80)

    strategy = AggressiveBitcoinStrategy(
        start_date='2015-01-01',  # 더 오래된 데이터 사용
        end_date=None,
        slippage=0.001
    )

    metrics_df, best_strategy, best_return = strategy.run_full_analysis()

    print("\n" + "="*80)
    if best_return >= 700:
        print("✅ SUCCESS! Target achieved!")
        print(f"Best strategy: {best_strategy}")
        print(f"Return: {best_return:.2f}x ({(best_return-1)*100:.2f}%)")
    else:
        print("❌ Target not achieved yet")
        print(f"Best return: {best_return:.2f}x")
        print(f"Gap: {700 - best_return:.2f}x needed")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
