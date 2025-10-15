import pandas as pd
import numpy as np
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator
from src.config import (
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    SMA_SHORT, SMA_LONG, EMA_SHORT, EMA_LONG
)


class TechnicalAnalyzer:
    def __init__(self, df):
        self.df = df.copy()
        self.indicators = {}
        
    def calculate_rsi(self):
        rsi_indicator = RSIIndicator(close=self.df['close'], window=RSI_PERIOD)
        self.df['rsi'] = rsi_indicator.rsi()
        current_rsi = self.df['rsi'].iloc[-1]
        self.indicators['rsi'] = current_rsi
        return current_rsi
    
    def calculate_macd(self):
        macd_indicator = MACD(
            close=self.df['close'],
            window_fast=MACD_FAST,
            window_slow=MACD_SLOW,
            window_sign=MACD_SIGNAL
        )
        self.df['macd'] = macd_indicator.macd()
        self.df['macd_signal'] = macd_indicator.macd_signal()
        self.df['macd_diff'] = macd_indicator.macd_diff()
        
        current_macd = self.df['macd'].iloc[-1]
        current_signal = self.df['macd_signal'].iloc[-1]
        current_diff = self.df['macd_diff'].iloc[-1]
        
        self.indicators['macd'] = current_macd
        self.indicators['macd_signal'] = current_signal
        self.indicators['macd_diff'] = current_diff
        
        return current_macd, current_signal, current_diff
    
    def calculate_sma(self):
        sma_short_indicator = SMAIndicator(close=self.df['close'], window=SMA_SHORT)
        sma_long_indicator = SMAIndicator(close=self.df['close'], window=SMA_LONG)
        
        self.df['sma_short'] = sma_short_indicator.sma_indicator()
        self.df['sma_long'] = sma_long_indicator.sma_indicator()
        
        current_sma_short = self.df['sma_short'].iloc[-1]
        current_sma_long = self.df['sma_long'].iloc[-1]
        
        self.indicators['sma_short'] = current_sma_short
        self.indicators['sma_long'] = current_sma_long
        
        return current_sma_short, current_sma_long
    
    def calculate_ema(self):
        ema_short_indicator = EMAIndicator(close=self.df['close'], window=EMA_SHORT)
        ema_long_indicator = EMAIndicator(close=self.df['close'], window=EMA_LONG)
        
        self.df['ema_short'] = ema_short_indicator.ema_indicator()
        self.df['ema_long'] = ema_long_indicator.ema_indicator()
        
        current_ema_short = self.df['ema_short'].iloc[-1]
        current_ema_long = self.df['ema_long'].iloc[-1]
        
        self.indicators['ema_short'] = current_ema_short
        self.indicators['ema_long'] = current_ema_long
        
        return current_ema_short, current_ema_long
    
    def calculate_all_indicators(self):
        self.calculate_rsi()
        self.calculate_macd()
        self.calculate_sma()
        self.calculate_ema()
        return self.indicators
    
    def get_indicator_summary(self):
        if not self.indicators:
            self.calculate_all_indicators()
        return self.indicators
