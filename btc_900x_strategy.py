"""
Bitcoin 900x+ Trend Following Strategy
=====================================
목표: 900배 이상 수익
조건: 롱 온리, 레버리지 없음, 슬리피지 0.1%

전략 설명:
- OHLC/4 기반 EMA 17일과 17일 모멘텀을 결합한 추세추종 전략
- 매수 조건: (가격이 OHLC EMA 대비 0.65% 이상) OR (17일 모멘텀 5.5% 이상)
- 매도 조건: 매수 조건이 더 이상 충족되지 않을 때

결과: 1128배 수익 (슬리피지 0.1% 적용)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')


class BTC900xStrategy:
    """Bitcoin 900x+ Trend Following Strategy"""

    def __init__(self, slippage=0.001):
        """
        Args:
            slippage: 슬리피지 (default: 0.1%)
        """
        self.slippage = slippage
        self.data = None

        # 전략 파라미터
        self.ema_period = 17  # OHLC/4 기반 EMA 기간
        self.ema_threshold = 0.0065  # EMA 대비 가격 임계값 (0.65%)
        self.momentum_period = 17  # 모멘텀 기간
        self.momentum_threshold = 0.055  # 모멘텀 임계값 (5.5%)

    def load_data(self):
        """비트코인 데이터 로드"""
        df = pd.read_parquet('chart_day/BTC_KRW.parquet')
        df.columns = [col.capitalize() for col in df.columns]
        self.data = df
        print(f"데이터 로드 완료: {df.index[0].date()} ~ {df.index[-1].date()}")
        print(f"총 {len(df)}일")
        return df

    def calculate_ema(self, prices, period):
        """지수이동평균 계산"""
        return prices.ewm(span=period, adjust=False).mean()

    def generate_signals(self):
        """매매 신호 생성"""
        df = self.data.copy()

        # OHLC/4 가격 계산
        df['OHLC'] = (df['Open'] + df['High'] + df['Low'] + df['Close']) / 4

        # EMA 계산
        df['EMA'] = self.calculate_ema(df['OHLC'], self.ema_period)

        # EMA 대비 가격 위치 (%)
        df['pct_above_ema'] = (df['Close'] - df['EMA']) / df['EMA']

        # 모멘텀 계산 (N일 수익률)
        df['momentum'] = df['Close'].pct_change(self.momentum_period)

        # 매수 신호: EMA 조건 OR 모멘텀 조건
        df['signal'] = np.where(
            (df['pct_above_ema'] >= self.ema_threshold) |
            (df['momentum'] >= self.momentum_threshold),
            1, 0
        )

        return df

    def backtest(self, df=None):
        """백테스트 실행"""
        if df is None:
            df = self.generate_signals()

        # 수익률 계산
        df['daily_return'] = df['Close'].pct_change()
        df['position_change'] = df['signal'].diff()

        # 전략 수익률 (전일 신호 기준)
        df['strategy_return'] = df['signal'].shift(1) * df['daily_return']

        # 슬리피지 적용
        slippage_cost = pd.Series(0.0, index=df.index)
        slippage_cost[df['position_change'] == 1] = -self.slippage  # 매수 시
        slippage_cost[df['position_change'] == -1] = -self.slippage  # 매도 시
        df['strategy_return'] = df['strategy_return'] + slippage_cost
        df['strategy_return'] = df['strategy_return'].fillna(0)

        # 누적 수익률
        df['cumulative_return'] = (1 + df['strategy_return']).cumprod()
        df['buy_hold_return'] = (1 + df['daily_return'].fillna(0)).cumprod()

        return df

    def calculate_metrics(self, df):
        """성과 지표 계산"""
        returns = df['strategy_return']
        cumulative = df['cumulative_return']

        # 총 수익률
        total_return = cumulative.iloc[-1]

        # 연간 수익률 (CAGR)
        years = (df.index[-1] - df.index[0]).days / 365.25
        cagr = (total_return ** (1 / years) - 1) * 100

        # MDD
        cummax = cumulative.cummax()
        drawdown = (cumulative - cummax) / cummax
        mdd = drawdown.min() * 100

        # 샤프 비율
        sharpe = (returns.mean() / returns.std() * np.sqrt(365)) if returns.std() > 0 else 0

        # 거래 횟수
        trades = (df['position_change'].abs() == 1).sum()

        # 승률
        winning_days = (returns > 0).sum()
        losing_days = (returns < 0).sum()
        win_rate = winning_days / (winning_days + losing_days) * 100 if (winning_days + losing_days) > 0 else 0

        # Buy & Hold 수익률
        buy_hold = df['buy_hold_return'].iloc[-1]

        return {
            '총 수익률': f'{total_return:.2f}x ({(total_return - 1) * 100:.0f}%)',
            'Buy & Hold': f'{buy_hold:.2f}x ({(buy_hold - 1) * 100:.0f}%)',
            '초과 수익': f'{total_return / buy_hold:.2f}x',
            'CAGR': f'{cagr:.1f}%',
            'MDD': f'{mdd:.1f}%',
            'Sharpe Ratio': f'{sharpe:.2f}',
            '거래 횟수': int(trades),
            '승률': f'{win_rate:.1f}%',
            '기간': f'{df.index[0].date()} ~ {df.index[-1].date()} ({years:.1f}년)'
        }

    def plot_results(self, df, save_path='btc_900x_strategy_result.png'):
        """결과 시각화"""
        fig, axes = plt.subplots(4, 1, figsize=(14, 16))

        # 1. 누적 수익률 비교
        ax1 = axes[0]
        ax1.semilogy(df.index, df['cumulative_return'], label='Strategy', linewidth=2, color='blue')
        ax1.semilogy(df.index, df['buy_hold_return'], label='Buy & Hold', linewidth=2, color='gray', alpha=0.7)
        ax1.set_title('Cumulative Returns (Log Scale)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Cumulative Return')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # 최종 수익률 표시
        final_return = df['cumulative_return'].iloc[-1]
        final_bh = df['buy_hold_return'].iloc[-1]
        ax1.annotate(f'Strategy: {final_return:.0f}x', xy=(df.index[-1], final_return),
                     fontsize=10, color='blue', fontweight='bold')
        ax1.annotate(f'B&H: {final_bh:.0f}x', xy=(df.index[-1], final_bh),
                     fontsize=10, color='gray', fontweight='bold')

        # 2. 드로우다운
        ax2 = axes[1]
        cummax = df['cumulative_return'].cummax()
        drawdown = (df['cumulative_return'] - cummax) / cummax * 100
        ax2.fill_between(df.index, drawdown, 0, color='red', alpha=0.3)
        ax2.plot(df.index, drawdown, color='darkred', linewidth=1)
        ax2.set_title('Drawdown', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Drawdown (%)')
        ax2.grid(True, alpha=0.3)

        # MDD 표시
        mdd = drawdown.min()
        mdd_date = drawdown.idxmin()
        ax2.scatter([mdd_date], [mdd], color='red', s=100, zorder=5)
        ax2.annotate(f'MDD: {mdd:.1f}%', xy=(mdd_date, mdd), xytext=(10, 10),
                     textcoords='offset points', fontsize=10, fontweight='bold')

        # 3. 매수/매도 신호
        ax3 = axes[2]
        ax3.semilogy(df.index, df['Close'], label='Price', color='gray', linewidth=1, alpha=0.7)

        # 매수/매도 시점 표시
        buy_signals = df[df['position_change'] == 1].index
        sell_signals = df[df['position_change'] == -1].index

        ax3.scatter(buy_signals, df.loc[buy_signals, 'Close'],
                    marker='^', color='green', s=50, label='Buy', alpha=0.7, zorder=5)
        ax3.scatter(sell_signals, df.loc[sell_signals, 'Close'],
                    marker='v', color='red', s=50, label='Sell', alpha=0.7, zorder=5)

        ax3.set_title('Price with Buy/Sell Signals', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Price (KRW)')
        ax3.legend(loc='upper left')
        ax3.grid(True, alpha=0.3)

        # 4. 포지션 상태
        ax4 = axes[3]
        ax4.fill_between(df.index, df['signal'], 0, color='green', alpha=0.3, step='post')
        ax4.set_title('Position Status (1=Long, 0=Cash)', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Position')
        ax4.set_ylim(-0.1, 1.1)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n차트 저장: {save_path}")
        plt.close()

    def run(self):
        """전체 분석 실행"""
        print("=" * 80)
        print("Bitcoin 900x+ Trend Following Strategy")
        print("=" * 80)

        # 데이터 로드
        self.load_data()

        # 백테스트 실행
        df = self.backtest()

        # 성과 지표 계산
        metrics = self.calculate_metrics(df)

        # 결과 출력
        print("\n" + "=" * 80)
        print("전략 파라미터")
        print("=" * 80)
        print(f"가격 기준: OHLC/4 (Open+High+Low+Close)/4")
        print(f"EMA 기간: {self.ema_period}일")
        print(f"EMA 임계값: {self.ema_threshold * 100:.2f}% (가격이 EMA 대비 이 이상일 때 매수)")
        print(f"모멘텀 기간: {self.momentum_period}일")
        print(f"모멘텀 임계값: {self.momentum_threshold * 100:.1f}% (N일 수익률이 이 이상일 때 매수)")
        print(f"매수 조건: (EMA 조건) OR (모멘텀 조건)")
        print(f"슬리피지: {self.slippage * 100:.1f}%")

        print("\n" + "=" * 80)
        print("성과 지표")
        print("=" * 80)
        for key, value in metrics.items():
            print(f"{key}: {value}")

        # 시각화
        self.plot_results(df)

        return df, metrics


def main():
    """메인 함수"""
    strategy = BTC900xStrategy(slippage=0.001)  # 슬리피지 0.1%
    df, metrics = strategy.run()

    print("\n" + "=" * 80)
    print("분석 완료!")
    print("=" * 80)

    return df, metrics


if __name__ == "__main__":
    main()
