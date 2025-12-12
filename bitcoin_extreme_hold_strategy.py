"""
비트코인 극단적 보유 전략 (700배 달성 목표)
- 매우 보수적인 매도 조건 (거의 안 팔도록)
- 초장기 보유
- 매우 긴 Donchian/SMA 파라미터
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


class ExtremeHoldStrategy:
    """극단적 보유 전략"""

    def __init__(self, start_date='2015-01-01', end_date=None, slippage=0.001):
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.now().strftime('%Y-%m-%d')
        self.slippage = slippage
        self.data = None
        self.results = {}

    def load_data(self):
        """데이터 로드"""
        print("="*80)
        print("Loading Bitcoin data...")
        print("="*80)

        file_path = 'chart_day/BTC_KRW.parquet'
        df = pd.read_parquet(file_path)
        df.columns = [col.capitalize() for col in df.columns]

        print(f"Available data: {df.index[0]} to {df.index[-1]}")

        df = df[(df.index >= self.start_date) & (df.index <= self.end_date)]

        self.data = df
        print(f"Using: {len(df)} points from {df.index[0]} to {df.index[-1]}")
        print(f"Start price: {df['Close'].iloc[0]:,.0f} KRW")
        print(f"End price: {df['Close'].iloc[-1]:,.0f} KRW")
        print(f"Buy & Hold: {(df['Close'].iloc[-1] / df['Close'].iloc[0]):.2f}x")
        print("="*80 + "\n")

    # ==================== 전략 1: 극단적 Donchian (매우 긴 기간) ====================
    def strategy_ultra_donchian(self, df, entry_period=50, exit_period=5):
        """극단적으로 긴 진입, 극단적으로 짧은 퇴장"""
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

    # ==================== 전략 2: 극단적 SMA 밴드 ====================
    def strategy_sma_wide_band(self, df, sma_period=50, sell_threshold=0.7):
        """
        SMA 아래로 많이 떨어져야만 매도 (예: SMA * 0.7 아래)
        """
        df = df.copy()

        df['SMA'] = df['Close'].rolling(window=sma_period).mean()
        df['sell_line'] = df['SMA'] * sell_threshold

        df['position'] = 0
        for i in range(1, len(df)):
            df.iloc[i, df.columns.get_loc('position')] = df.iloc[i-1, df.columns.get_loc('position')]

            # SMA 위로 올라가면 매수
            if df.iloc[i]['Close'] > df.iloc[i]['SMA'] and df.iloc[i-1]['position'] == 0:
                df.iloc[i, df.columns.get_loc('position')] = 1
            # SMA * threshold 아래로 떨어져야 매도
            elif df.iloc[i]['Close'] < df.iloc[i]['sell_line'] and df.iloc[i-1]['position'] == 1:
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

    # ==================== 전략 3: MDD 기반 매도 ====================
    def strategy_mdd_based(self, df, entry_sma=30, mdd_threshold=0.4):
        """
        SMA 위에서 매수하고, MDD가 threshold 이상 발생해야만 매도
        """
        df = df.copy()

        df['SMA'] = df['Close'].rolling(window=entry_sma).mean()
        df['position'] = 0
        df['peak_price'] = np.nan

        for i in range(1, len(df)):
            df.iloc[i, df.columns.get_loc('position')] = df.iloc[i-1, df.columns.get_loc('position')]

            if df.iloc[i-1]['position'] == 0:
                # 포지션 없을 때: SMA 위로 올라가면 매수
                if df.iloc[i]['Close'] > df.iloc[i]['SMA']:
                    df.iloc[i, df.columns.get_loc('position')] = 1
                    df.iloc[i, df.columns.get_loc('peak_price')] = df.iloc[i]['Close']
            else:
                # 포지션 있을 때
                prev_peak = df.iloc[i-1]['peak_price']
                current_price = df.iloc[i]['Close']

                # 신고가 갱신
                if current_price > prev_peak:
                    df.iloc[i, df.columns.get_loc('peak_price')] = current_price
                else:
                    df.iloc[i, df.columns.get_loc('peak_price')] = prev_peak

                # MDD 계산
                drawdown = (current_price - df.iloc[i]['peak_price']) / df.iloc[i]['peak_price']

                # MDD가 threshold 이상이면 매도
                if drawdown <= -mdd_threshold:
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

    # ==================== 전략 4: 거의 Buy & Hold (첫 신호만) ====================
    def strategy_buy_once(self, df, entry_sma=20):
        """
        SMA 위로 올라가는 첫 순간 매수 후 끝까지 보유
        """
        df = df.copy()

        df['SMA'] = df['Close'].rolling(window=entry_sma).mean()
        df['position'] = 0

        bought = False
        for i in range(1, len(df)):
            if not bought and df.iloc[i]['Close'] > df.iloc[i]['SMA']:
                df.iloc[i, df.columns.get_loc('position')] = 1
                bought = True
            elif bought:
                df.iloc[i, df.columns.get_loc('position')] = 1

        df['position_change'] = df['position'].diff()
        df['daily_price_return'] = df['Close'].pct_change()
        df['returns'] = df['position'].shift(1) * df['daily_price_return']

        # 첫 매수 시 슬리피지
        first_buy_idx = df[df['position_change'] == 1].index
        if len(first_buy_idx) > 0:
            df.loc[first_buy_idx[0], 'returns'] = df.loc[first_buy_idx[0], 'returns'] - self.slippage

        df['returns'] = df['returns'].fillna(0)
        df['cumulative'] = (1 + df['returns']).cumprod()

        return df

    # ==================== 성과 지표 ====================
    def calculate_metrics(self, returns_series, name):
        """성과 지표"""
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

    # ==================== 최적화 ====================
    def optimize_extreme_strategies(self):
        """극단적 전략 최적화"""
        print("\n" + "="*80)
        print("Testing Extreme Hold Strategies...")
        print("="*80 + "\n")

        best_result = None
        best_return = 0

        # 1. Ultra Donchian - 진입은 길게, 퇴장은 짧게
        print(">>> Ultra Donchian (long entry, short exit)...")
        entry_periods = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000]
        exit_periods = [3, 5, 7, 10]

        for entry, exit in product(entry_periods, exit_periods):
            strategy_name = f"UltraDonch({entry},{exit})"
            result = self.strategy_ultra_donchian(self.data, entry, exit)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x *** TARGET! ***")
            elif final_return >= 300:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x")

        # 2. SMA Wide Band - 매도 임계값 매우 낮게
        print("\n>>> SMA Wide Band (conservative sell)...")
        sma_periods = [10, 15, 20, 25, 30, 40, 50, 75, 100]
        sell_thresholds = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]

        for sma, threshold in product(sma_periods, sell_thresholds):
            strategy_name = f"WideBand({sma},{threshold})"
            result = self.strategy_sma_wide_band(self.data, sma, threshold)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x *** TARGET! ***")
            elif final_return >= 300:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x")

        # 3. MDD Based - 큰 하락만 손절
        print("\n>>> MDD Based (only sell on big drawdown)...")
        entry_smas = [10, 20, 30, 40, 50]
        mdd_thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]

        for sma, mdd_th in product(entry_smas, mdd_thresholds):
            strategy_name = f"MDDBased({sma},{mdd_th})"
            result = self.strategy_mdd_based(self.data, sma, mdd_th)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x *** TARGET! ***")
            elif final_return >= 300:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x")

        # 4. Buy Once - 첫 진입 후 끝까지
        print("\n>>> Buy Once (first entry then hold forever)...")
        entry_smas = [3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 75, 100]

        for sma in entry_smas:
            strategy_name = f"BuyOnce({sma})"
            result = self.strategy_buy_once(self.data, sma)
            final_return = result['cumulative'].iloc[-1]
            self.results[strategy_name] = result

            if final_return > best_return:
                best_return = final_return
                best_result = strategy_name

            if final_return >= 700:
                print(f"  🎯 {strategy_name}: {final_return:.2f}x *** TARGET! ***")
            elif final_return >= 300:
                print(f"  ✓ {strategy_name}: {final_return:.2f}x")

        print("\n" + "="*80)
        print(f"Best Strategy: {best_result}")
        print(f"Best Return: {best_return:.2f}x ({(best_return-1)*100:.2f}%)")
        if best_return >= 700:
            print("🎯🎯🎯 TARGET ACHIEVED! 700x+ return! 🎯🎯🎯")
        else:
            print(f"Gap: {700 - best_return:.2f}x")
        print("="*80 + "\n")

        return best_result, best_return

    def plot_results(self, top_n=20, save_path='bitcoin_extreme_hold_results.png'):
        """시각화"""
        print("Creating visualization...")

        metrics_list = []
        for name, result in self.results.items():
            metrics = self.calculate_metrics(result['returns'], name)
            metrics_list.append(metrics)

        metrics_df = pd.DataFrame(metrics_list)
        metrics_df = metrics_df.sort_values('Return Multiple', ascending=False)

        top_strategies = metrics_df.head(top_n)

        fig = plt.figure(figsize=(22, 14))
        gs = fig.add_gridspec(4, 2, hspace=0.35, wspace=0.3)

        # 1. 누적 수익률
        ax1 = fig.add_subplot(gs[0, :])
        for idx, row in top_strategies.iterrows():
            strategy_name = row['Strategy']
            result = self.results[strategy_name]
            linestyle = '-' if row['Return Multiple'] >= 700 else '--'
            linewidth = 3 if row['Return Multiple'] >= 700 else 2
            ax1.plot(result.index, result['cumulative'],
                    label=f"{strategy_name} ({row['Return Multiple']:.1f}x)",
                    linewidth=linewidth, alpha=0.8, linestyle=linestyle)

        ax1.axhline(y=700, color='red', linestyle='--', linewidth=3, label='Target: 700x', alpha=0.9)
        ax1.set_title(f'Top {top_n} Extreme Hold Strategies - Cumulative Returns', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Return Multiple', fontsize=12)
        ax1.set_xlabel('Date', fontsize=12)
        ax1.legend(loc='upper left', fontsize=7, ncol=2)
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')

        # 2. Top 40 수익률
        ax2 = fig.add_subplot(gs[1, :])
        top_40 = metrics_df.head(40)
        colors = ['darkgreen' if x >= 700 else 'green' if x >= 500 else 'orange' if x >= 300 else 'red'
                 for x in top_40['Return Multiple']]
        bars = ax2.barh(range(len(top_40)), top_40['Return Multiple'], color=colors, alpha=0.7)
        ax2.set_yticks(range(len(top_40)))
        ax2.set_yticklabels(top_40['Strategy'], fontsize=7)
        ax2.axvline(x=700, color='red', linestyle='--', linewidth=2, label='Target: 700x')
        ax2.set_xlabel('Return Multiple', fontsize=11)
        ax2.set_title('Top 40 Strategies - Return Multiple', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='x')

        # 700x 이상 표시
        for i, (idx, row) in enumerate(top_40.iterrows()):
            if row['Return Multiple'] >= 700:
                ax2.text(row['Return Multiple'] + 10, i, '🎯 TARGET!',
                        va='center', fontsize=8, fontweight='bold', color='darkgreen')

        # 3. 최고 전략 드로우다운
        ax3 = fig.add_subplot(gs[2, :])
        best_strategy = top_strategies.iloc[0]
        best_result = self.results[best_strategy['Strategy']]

        cummax = best_result['cumulative'].cummax()
        drawdown = (best_result['cumulative'] - cummax) / cummax * 100
        ax3.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        ax3.plot(drawdown.index, drawdown, color='darkred', linewidth=2)

        title_prefix = "🎯 TARGET ACHIEVED! " if best_strategy['Return Multiple'] >= 700 else ""
        ax3.set_title(f"{title_prefix}Best Strategy ({best_strategy['Strategy']}) - Drawdown",
                     fontsize=14, fontweight='bold')
        ax3.set_ylabel('Drawdown (%)', fontsize=12)
        ax3.set_xlabel('Date', fontsize=12)
        ax3.grid(True, alpha=0.3)

        # 4. CAGR vs MDD
        ax4 = fig.add_subplot(gs[3, 0])
        top_50 = metrics_df.head(50)
        colors_scatter = ['darkgreen' if x >= 700 else 'green' if x >= 500 else 'orange'
                         for x in top_50['Return Multiple']]
        ax4.scatter(top_50['MDD (%)'], top_50['CAGR (%)'],
                   s=200, alpha=0.7, c=colors_scatter, edgecolors='black', linewidth=1)
        ax4.set_xlabel('MDD (%)', fontsize=11)
        ax4.set_ylabel('CAGR (%)', fontsize=11)
        ax4.set_title('Risk-Return Profile (Top 50)', fontsize=13, fontweight='bold')
        ax4.grid(True, alpha=0.3)

        # 5. 거래 횟수 분포
        ax5 = fig.add_subplot(gs[3, 1])
        ax5.scatter(top_50['Total Trades'], top_50['Return Multiple'],
                   s=150, alpha=0.7, c=colors_scatter, edgecolors='black', linewidth=1)
        ax5.axhline(y=700, color='red', linestyle='--', linewidth=2, alpha=0.5)
        ax5.set_xlabel('Total Trades', fontsize=11)
        ax5.set_ylabel('Return Multiple', fontsize=11)
        ax5.set_title('Trades vs Returns (Top 50)', fontsize=13, fontweight='bold')
        ax5.grid(True, alpha=0.3)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Chart saved to {save_path}\n")
        plt.close()

        return metrics_df

    def print_summary(self, metrics_df):
        """결과 요약"""
        print("\n" + "="*120)
        print(f"{'Extreme Hold Strategy Results':^120}")
        print("="*120)
        print(f"Period: {self.start_date} ~ {self.end_date}")
        print(f"Slippage: {self.slippage*100}%")
        print(f"Total strategies tested: {len(metrics_df)}")

        target_achieved = metrics_df[metrics_df['Return Multiple'] >= 700]
        print(f"\n🎯 Strategies achieving 700x+ return: {len(target_achieved)}")

        if len(target_achieved) > 0:
            print("\n" + "-"*120)
            print(f"{'🎯🎯🎯 TARGET ACHIEVED! Strategies with 700x+ return 🎯🎯🎯':^120}")
            print("-"*120)
            pd.set_option('display.max_columns', None)
            pd.set_option('display.width', 120)
            print(target_achieved.to_string(index=False))

        print("\n" + "-"*120)
        print(f"{'Top 50 Strategies Overall':^120}")
        print("-"*120)
        print(metrics_df.head(50).to_string(index=False))
        print("\n" + "="*120 + "\n")

    def run_full_analysis(self):
        """전체 분석"""
        self.load_data()
        best_strategy, best_return = self.optimize_extreme_strategies()
        metrics_df = self.plot_results(top_n=20)
        self.print_summary(metrics_df)

        print("Saving results...")
        metrics_df.to_csv('bitcoin_extreme_hold_results.csv', index=False)
        print("Results saved to bitcoin_extreme_hold_results.csv\n")

        return metrics_df, best_strategy, best_return


def main():
    print("\n" + "="*80)
    print("Extreme Hold Strategy - Target: 700x+ return")
    print("="*80)

    strategy = ExtremeHoldStrategy(
        start_date='2015-01-01',
        end_date=None,
        slippage=0.001
    )

    metrics_df, best_strategy, best_return = strategy.run_full_analysis()

    print("\n" + "="*80)
    if best_return >= 700:
        print("✅✅✅ SUCCESS! TARGET ACHIEVED! ✅✅✅")
        print(f"Best strategy: {best_strategy}")
        print(f"Return: {best_return:.2f}x ({(best_return-1)*100:.2f}%)")
    else:
        print("Target not yet achieved")
        print(f"Best return: {best_return:.2f}x")
        print(f"Gap: {700 - best_return:.2f}x")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
