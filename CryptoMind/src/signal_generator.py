from src.config import RSI_OVERBOUGHT, RSI_OVERSOLD


class SignalGenerator:
    def __init__(self, indicators, current_price):
        self.indicators = indicators
        self.current_price = current_price
        self.signals = []
        self.signal_strength = 0
        
    def analyze_rsi(self):
        rsi = self.indicators.get('rsi')
        if rsi is None:
            return "NEUTRAL"
        
        if rsi > RSI_OVERBOUGHT:
            self.signals.append("RSI: OVERBOUGHT (Sell signal)")
            self.signal_strength -= 1
            return "SELL"
        elif rsi < RSI_OVERSOLD:
            self.signals.append("RSI: OVERSOLD (Buy signal)")
            self.signal_strength += 1
            return "BUY"
        else:
            self.signals.append("RSI: NEUTRAL")
            return "NEUTRAL"
    
    def analyze_macd(self):
        macd = self.indicators.get('macd')
        macd_signal = self.indicators.get('macd_signal')
        macd_diff = self.indicators.get('macd_diff')
        
        if macd is None or macd_signal is None:
            return "NEUTRAL"
        
        if macd > macd_signal and macd_diff > 0:
            self.signals.append("MACD: BULLISH (Buy signal)")
            self.signal_strength += 1
            return "BUY"
        elif macd < macd_signal and macd_diff < 0:
            self.signals.append("MACD: BEARISH (Sell signal)")
            self.signal_strength -= 1
            return "SELL"
        else:
            self.signals.append("MACD: NEUTRAL")
            return "NEUTRAL"
    
    def analyze_moving_averages(self):
        sma_short = self.indicators.get('sma_short')
        sma_long = self.indicators.get('sma_long')
        ema_short = self.indicators.get('ema_short')
        ema_long = self.indicators.get('ema_long')
        
        if sma_short is None or sma_long is None:
            return "NEUTRAL"
        
        if sma_short > sma_long and ema_short > ema_long:
            self.signals.append("Moving Averages: GOLDEN CROSS (Buy signal)")
            self.signal_strength += 1
            return "BUY"
        elif sma_short < sma_long and ema_short < ema_long:
            self.signals.append("Moving Averages: DEATH CROSS (Sell signal)")
            self.signal_strength -= 1
            return "SELL"
        else:
            self.signals.append("Moving Averages: NEUTRAL")
            return "NEUTRAL"
    
    def analyze_price_trend(self):
        sma_short = self.indicators.get('sma_short')
        
        if sma_short is None or self.current_price is None:
            return "NEUTRAL"
        
        price_above_sma = self.current_price > sma_short
        
        if price_above_sma:
            self.signals.append(f"Price Trend: Above SMA (Bullish)")
            self.signal_strength += 0.5
            return "BUY"
        else:
            self.signals.append(f"Price Trend: Below SMA (Bearish)")
            self.signal_strength -= 0.5
            return "SELL"
    
    def generate_signal(self):
        self.analyze_rsi()
        self.analyze_macd()
        self.analyze_moving_averages()
        self.analyze_price_trend()
        
        if self.signal_strength > 1:
            final_signal = "BUY"
        elif self.signal_strength < -1:
            final_signal = "SELL"
        else:
            final_signal = "HOLD"
        
        return {
            'signal': final_signal,
            'strength': self.signal_strength,
            'individual_signals': self.signals
        }
