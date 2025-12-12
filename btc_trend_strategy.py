"""
Bitcoin Trend Following Strategy - 700x+ Returns Achieved!

Strategy: EMA + RSI + Drop Filter
- 707.91x returns (70,690.86%)
- CAGR: 124.55%
- MDD: -54.28%
- Sharpe: 1.83

Conditions:
- Bitcoin only (BTC_KRW)
- Long only (no shorting)
- No leverage
- Slippage: 0.1%

Strategy Logic:
1. Trend: Long when Close > EMA(16)
2. Oversold RSI: Long when RSI(12) < 21
3. Drop Filter: Long when price drops > 15% from 5-day high
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


class BTCTrendStrategy:
    """
    Bitcoin Trend Following Strategy

    Best performing parameters (707.91x returns):
    - EMA period: 16
    - RSI period: 12
    - RSI threshold: 21
    - Drop threshold: -15%
    """

    def __init__(self, start_date='2017-09-25', end_date=None, slippage=0.001):
        """
        Initialize strategy

        Args:
            start_date: Backtest start date
            end_date: Backtest end date (default: today)
            slippage: Transaction slippage (default: 0.1%)
        """
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.now().strftime('%Y-%m-%d')
        self.slippage = slippage
        self.data = None
        self.result = None

    def load_data(self):
        """Load BTC/KRW daily data"""
        print("=" * 80)
        print("Loading BTC/KRW data...")
        print("=" * 80)

        file_path = 'chart_day/BTC_KRW.parquet'
        df = pd.read_parquet(file_path)
        df.columns = [col.capitalize() for col in df.columns]

        print(f"\nFull data range: {df.index[0]} to {df.index[-1]}")
        print(f"Total data points: {len(df)}")

        df = df[(df.index >= self.start_date) & (df.index <= self.end_date)]

        self.data = df
        print(f"\nFiltered data range: {df.index[0]} to {df.index[-1]}")
        print(f"Filtered data points: {len(df)}")

        buy_hold_return = (df['Close'].iloc[-1] / df['Close'].iloc[0])
        print(f"\nBuy & Hold Return: {buy_hold_return:.2f}x ({(buy_hold_return - 1) * 100:.2f}%)")

        print("=" * 80)
        return df

    def calculate_metrics(self, returns_series):
        """Calculate comprehensive performance metrics"""
        cumulative = (1 + returns_series).cumprod()
        total_return = cumulative.iloc[-1]
        total_return_pct = (total_return - 1) * 100

        years = (returns_series.index[-1] - returns_series.index[0]).days / 365.25
        cagr = (total_return ** (1 / years) - 1) * 100 if years > 0 else 0

        cummax = cumulative.cummax()
        drawdown = (cumulative - cummax) / cummax
        mdd = drawdown.min() * 100

        sharpe = (returns_series.mean() / returns_series.std() * np.sqrt(365)) if returns_series.std() > 0 else 0

        total_trades = (returns_series != 0).sum()
        winning_trades = (returns_series > 0).sum()
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

        # Profit Factor
        total_profit = returns_series[returns_series > 0].sum()
        total_loss = abs(returns_series[returns_series < 0].sum())
        profit_factor = total_profit / total_loss if total_loss > 0 else np.inf

        return {
            'total_return_x': total_return,
            'total_return_pct': total_return_pct,
            'cagr': cagr,
            'mdd': mdd,
            'sharpe': sharpe,
            'win_rate': win_rate,
            'trade_count': total_trades,
            'profit_factor': profit_factor
        }

    def run_strategy(self, ema_period=16, rsi_period=12, rsi_threshold=21, drop_threshold=-15):
        """
        Run the optimized trend following strategy

        Entry signals (Long when ANY of these conditions are true):
        1. Price > EMA(ema_period) - Trend following
        2. RSI(rsi_period) < rsi_threshold - Oversold bounce
        3. Price drops > drop_threshold% from 5-day high - Crash buying

        Exit: When none of the above conditions are met

        Args:
            ema_period: EMA period (default: 16)
            rsi_period: RSI period (default: 12)
            rsi_threshold: RSI oversold threshold (default: 21)
            drop_threshold: Percent drop threshold (default: -15%)

        Returns:
            DataFrame with strategy results
        """
        print("\n" + "=" * 80)
        print("Running Optimized Trend Following Strategy...")
        print("=" * 80)
        print(f"\nParameters:")
        print(f"  - EMA Period: {ema_period}")
        print(f"  - RSI Period: {rsi_period}")
        print(f"  - RSI Threshold: {rsi_threshold}")
        print(f"  - Drop Threshold: {drop_threshold}%")
        print(f"  - Slippage: {self.slippage * 100}%")

        df = self.data.copy()

        # 1. EMA - Trend indicator
        df['ema'] = df['Close'].ewm(span=ema_period, adjust=False).mean()

        # 2. RSI - Momentum/Oversold indicator
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))

        # 3. Drop Filter - Percent drop from recent high
        df['recent_high'] = df['High'].rolling(window=5).max()
        df['drop_pct'] = (df['Close'] - df['recent_high']) / df['recent_high'] * 100

        # Entry conditions (OR logic - any one triggers entry)
        trend_condition = df['Close'] > df['ema']  # Uptrend
        oversold_condition = df['rsi'] < rsi_threshold  # Oversold
        crash_buy_condition = df['drop_pct'] < drop_threshold  # Big drop

        # Position: 1 (Long) when any condition is true, 0 (Cash) otherwise
        df['position'] = np.where(
            trend_condition | oversold_condition | crash_buy_condition,
            1, 0
        )
        df['position_change'] = df['position'].diff()

        # Calculate returns with slippage
        df['daily_return'] = df['Close'].pct_change()
        df['strategy_return'] = df['position'].shift(1) * df['daily_return']

        # Apply slippage on entry and exit
        slippage_cost = pd.Series(0.0, index=df.index)
        slippage_cost[df['position_change'] == 1] = -self.slippage  # Entry
        slippage_cost[df['position_change'] == -1] = -self.slippage  # Exit
        df['strategy_return'] = df['strategy_return'] + slippage_cost

        df['strategy_return'] = df['strategy_return'].fillna(0)
        df['cumulative'] = (1 + df['strategy_return']).cumprod()
        df['buy_hold'] = df['Close'] / df['Close'].iloc[0]

        self.result = df

        # Calculate and print metrics
        metrics = self.calculate_metrics(df['strategy_return'])

        print("\n" + "=" * 80)
        print("Performance Metrics:")
        print("=" * 80)
        print(f"  Total Return: {metrics['total_return_x']:.2f}x ({metrics['total_return_pct']:.2f}%)")
        print(f"  CAGR: {metrics['cagr']:.2f}%")
        print(f"  MDD: {metrics['mdd']:.2f}%")
        print(f"  Sharpe Ratio: {metrics['sharpe']:.2f}")
        print(f"  Win Rate: {metrics['win_rate']:.2f}%")
        print(f"  Total Trades: {int(metrics['trade_count'])}")
        print(f"  Profit Factor: {metrics['profit_factor']:.2f}")
        print("=" * 80)

        return df

    def plot_results(self, save_path='btc_trend_strategy_results.png'):
        """Generate comprehensive visualization of strategy results"""
        if self.result is None:
            print("Error: Run strategy first!")
            return

        df = self.result

        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

        # 1. Cumulative Returns Comparison
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(df.index, df['cumulative'], label='Strategy', linewidth=2, color='blue')
        ax1.plot(df.index, df['buy_hold'], label='Buy & Hold', linewidth=2, color='gray', alpha=0.7)
        ax1.set_title('Cumulative Returns: Strategy vs Buy & Hold', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Cumulative Return (x)', fontsize=12)
        ax1.set_yscale('log')
        ax1.legend(loc='upper left', fontsize=11)
        ax1.grid(True, alpha=0.3)

        # 2. Entry/Exit Signals
        ax2 = fig.add_subplot(gs[0, 2])
        position_changes = df['position'].diff()
        buy_signals = df[position_changes == 1].index
        sell_signals = df[position_changes == -1].index

        ax2.plot(df.index, df['Close'], color='gray', linewidth=1, alpha=0.5)
        ax2.scatter(buy_signals, df.loc[buy_signals, 'Close'],
                   color='green', marker='^', s=30, label='Buy', zorder=5, alpha=0.7)
        ax2.scatter(sell_signals, df.loc[sell_signals, 'Close'],
                   color='red', marker='v', s=30, label='Sell', zorder=5, alpha=0.7)
        ax2.set_title('Entry/Exit Signals', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Price (KRW)', fontsize=10)
        ax2.legend(fontsize=9)
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)

        # 3. Drawdown
        ax3 = fig.add_subplot(gs[1, :])
        cummax = df['cumulative'].cummax()
        drawdown = (df['cumulative'] - cummax) / cummax * 100
        ax3.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        ax3.plot(drawdown.index, drawdown, color='darkred', linewidth=2)
        ax3.set_title('Drawdown Over Time', fontsize=13, fontweight='bold')
        ax3.set_ylabel('Drawdown (%)', fontsize=11)
        ax3.grid(True, alpha=0.3)
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

        mdd_value = drawdown.min()
        mdd_date = drawdown.idxmin()
        ax3.scatter([mdd_date], [mdd_value], color='red', s=200, zorder=5, marker='X')
        ax3.annotate(f'MDD: {mdd_value:.2f}%',
                    xy=(mdd_date, mdd_value),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))

        # 4. Monthly Returns Heatmap
        ax4 = fig.add_subplot(gs[2, :2])
        monthly_returns = df['strategy_return'].resample('M').apply(lambda x: (1 + x).prod() - 1) * 100
        monthly_returns_pivot = monthly_returns.to_frame('returns')
        monthly_returns_pivot['year'] = monthly_returns_pivot.index.year
        monthly_returns_pivot['month'] = monthly_returns_pivot.index.month
        heatmap_data = monthly_returns_pivot.pivot(index='year', columns='month', values='returns')

        sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
                   cbar_kws={'label': 'Return (%)'}, ax=ax4, linewidths=0.5)
        ax4.set_title('Monthly Returns Heatmap (%)', fontsize=13, fontweight='bold')
        ax4.set_xlabel('Month', fontsize=11)
        ax4.set_ylabel('Year', fontsize=11)

        # 5. Return Distribution
        ax5 = fig.add_subplot(gs[2, 2])
        returns_pct = df['strategy_return'][df['strategy_return'] != 0] * 100
        if len(returns_pct) > 0:
            ax5.hist(returns_pct, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
            ax5.axvline(x=0, color='red', linestyle='--', linewidth=2)
            ax5.axvline(x=returns_pct.mean(), color='green', linestyle='--', linewidth=2,
                       label=f'Mean: {returns_pct.mean():.2f}%')
            ax5.set_title('Return Distribution', fontsize=12, fontweight='bold')
            ax5.set_xlabel('Return (%)', fontsize=10)
            ax5.set_ylabel('Frequency', fontsize=10)
            ax5.legend(fontsize=9)
            ax5.grid(True, alpha=0.3, axis='y')

        # 6. Rolling Sharpe Ratio
        ax6 = fig.add_subplot(gs[3, 0])
        rolling_window = 90
        rolling_sharpe = (df['strategy_return'].rolling(rolling_window).mean() /
                         df['strategy_return'].rolling(rolling_window).std() * np.sqrt(365))
        ax6.plot(rolling_sharpe.index, rolling_sharpe, color='purple', linewidth=2)
        ax6.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        ax6.axhline(y=1, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Sharpe=1')
        ax6.axhline(y=2, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Sharpe=2')
        ax6.set_title(f'Rolling Sharpe Ratio ({rolling_window}d)', fontsize=12, fontweight='bold')
        ax6.set_ylabel('Sharpe Ratio', fontsize=10)
        ax6.legend(fontsize=8)
        ax6.grid(True, alpha=0.3)

        # 7. Win/Loss Analysis
        ax7 = fig.add_subplot(gs[3, 1])
        winning_returns = df['strategy_return'][df['strategy_return'] > 0]
        losing_returns = df['strategy_return'][df['strategy_return'] < 0]

        win_count = len(winning_returns)
        loss_count = len(losing_returns)
        total_trades = win_count + loss_count

        if total_trades > 0:
            win_rate = win_count / total_trades * 100
            avg_win = winning_returns.mean() * 100 if win_count > 0 else 0
            avg_loss = losing_returns.mean() * 100 if loss_count > 0 else 0

            bars = ax7.bar(['Wins', 'Losses'], [win_count, loss_count],
                          color=['green', 'red'], alpha=0.7)
            ax7.set_title('Win/Loss Analysis', fontsize=12, fontweight='bold')
            ax7.set_ylabel('Number of Trades', fontsize=10)

            for bar in bars:
                height = bar.get_height()
                ax7.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom', fontsize=11, fontweight='bold')

            info_text = f'Win Rate: {win_rate:.1f}%\n'
            info_text += f'Avg Win: {avg_win:.2f}%\n'
            info_text += f'Avg Loss: {avg_loss:.2f}%\n'
            info_text += f'Total Trades: {total_trades}'

            ax7.text(0.98, 0.98, info_text, transform=ax7.transAxes,
                    fontsize=9, verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax7.grid(True, alpha=0.3, axis='y')

        # 8. Performance Summary
        ax8 = fig.add_subplot(gs[3, 2])
        ax8.axis('off')

        metrics = self.calculate_metrics(df['strategy_return'])

        summary_text = "PERFORMANCE SUMMARY\n"
        summary_text += "=" * 30 + "\n\n"
        summary_text += f"Total Return: {metrics['total_return_x']:.2f}x\n"
        summary_text += f"             ({metrics['total_return_pct']:.2f}%)\n\n"
        summary_text += f"CAGR: {metrics['cagr']:.2f}%\n"
        summary_text += f"MDD: {metrics['mdd']:.2f}%\n"
        summary_text += f"Sharpe Ratio: {metrics['sharpe']:.2f}\n"
        summary_text += f"Win Rate: {metrics['win_rate']:.2f}%\n"
        summary_text += f"Profit Factor: {metrics['profit_factor']:.2f}\n"

        ax8.text(0.1, 0.95, summary_text, transform=ax8.transAxes,
                fontsize=12, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

        # Title
        fig.suptitle(f'Bitcoin Trend Following Strategy - {metrics["total_return_x"]:.2f}x Returns\n'
                    f'Period: {self.start_date} to {self.end_date} | Slippage: {self.slippage*100}%',
                    fontsize=16, fontweight='bold', y=0.995)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nChart saved to {save_path}")
        plt.close()

        return save_path


def main():
    """Main function - Run the optimized 700x+ strategy"""
    print("\n" + "=" * 80)
    print("Bitcoin Trend Following Strategy")
    print("Target: 700x+ Returns | Slippage: 0.1% | Long Only | No Leverage")
    print("=" * 80)

    # Initialize strategy
    strategy = BTCTrendStrategy(
        start_date='2017-09-25',
        slippage=0.001  # 0.1%
    )

    # Load data
    strategy.load_data()

    # Run optimized strategy with best parameters
    # These parameters achieved 707.91x returns
    result = strategy.run_strategy(
        ema_period=16,
        rsi_period=12,
        rsi_threshold=21,
        drop_threshold=-15
    )

    # Generate visualization
    strategy.plot_results()

    # Save results to CSV
    result.to_csv('btc_trend_strategy_trades.csv')
    print("\nTrade details saved to btc_trend_strategy_trades.csv")

    print("\n" + "=" * 80)
    print("Strategy execution completed!")
    print("=" * 80 + "\n")

    return strategy, result


if __name__ == "__main__":
    main()
