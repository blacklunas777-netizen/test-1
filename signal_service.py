"""
Signal service for calculating technical indicators and trading signals.
Implements various technical analysis indicators and signal generation.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Optional

from models.data_models import Signal, SignalResult
from utils.exceptions import AppException

logger = logging.getLogger(__name__)


class SignalService:
    """Service for calculating technical indicators and trading signals."""
    
    def __init__(self, config):
        """
        Initialize signal service.
        
        Args:
            config: Application configuration
        """
        self.config = config
        logger.info("Signal service initialized")
    
    def calculate_signals(self, df: pd.DataFrame, signal_group: str = 'group1') -> SignalResult:
        """
        Calculate trading signals for the specified group.
        
        Args:
            df: Market data DataFrame with OHLCV columns
            signal_group: Signal group identifier
            
        Returns:
            SignalResult with calculated signals and indicators
        """
        try:
            if df.empty:
                raise AppException("Cannot calculate signals on empty data")
            
            group_config = self.config.get_signal_group_config(signal_group)
            if not group_config:
                raise AppException(f"Unknown signal group: {signal_group}")
            
            indicators = {}
            signals = []
            
            # Calculate indicators based on group
            for indicator_name in group_config.get('indicators', []):
                try:
                    if indicator_name == 'rsi':
                        rsi_data = self._calculate_rsi(df)
                        indicators['rsi'] = rsi_data
                        signals.extend(self._generate_rsi_signals(df, rsi_data))
                    
                    elif indicator_name == 'macd':
                        macd_data = self._calculate_macd(df)
                        indicators.update(macd_data)
                        signals.extend(self._generate_macd_signals(df, macd_data))
                    
                    elif indicator_name == 'moving_average':
                        ma_data = self._calculate_moving_averages(df)
                        indicators.update(ma_data)
                        signals.extend(self._generate_ma_signals(df, ma_data))
                    
                    elif indicator_name == 'bollinger_bands':
                        bb_data = self._calculate_bollinger_bands(df)
                        indicators.update(bb_data)
                        signals.extend(self._generate_bb_signals(df, bb_data))
                    
                    # Add more indicators as needed for other groups
                    elif indicator_name in ['atr', 'volatility']:
                        vol_data = self._calculate_volatility(df)
                        indicators.update(vol_data)
                        signals.extend(self._generate_volatility_signals(df, vol_data))
                    
                    elif indicator_name in ['momentum', 'roc']:
                        mom_data = self._calculate_momentum(df)
                        indicators.update(mom_data)
                        signals.extend(self._generate_momentum_signals(df, mom_data))
                    
                    elif indicator_name in ['support_resistance', 'range_analysis']:
                        range_data = self._calculate_range_analysis(df)
                        indicators.update(range_data)
                        signals.extend(self._generate_range_signals(df, range_data))
                    
                except Exception as e:
                    logger.warning(f"Failed to calculate {indicator_name}: {str(e)}")
                    continue
            
            # Generate summary
            summary = self._generate_summary(signals, indicators)
            
            logger.info(f"Calculated {len(signals)} signals for group {signal_group}")
            return SignalResult(
                signals=signals,
                indicators=indicators,
                summary=summary
            )
            
        except Exception as e:
            logger.error(f"Error calculating signals: {str(e)}")
            raise AppException(f"Failed to calculate signals: {str(e)}")
    
    def _calculate_rsi(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Relative Strength Index using Wilder's smoothing method with proper data preprocessing."""
        try:
            period = self.config.INDICATOR_PARAMS['rsi']['period']
            
            # Ensure data is sorted by timestamp and clean
            df_clean = df.sort_index().dropna(subset=['close'])
            
            # Calculate price changes
            delta = df_clean['close'].diff()
            
            # Separate gains and losses
            gains = delta.where(delta > 0, 0)
            losses = -delta.where(delta < 0, 0)
            
            # Use Wilder's smoothing (EWM with alpha=1/period) - the standard RSI method
            alpha = 1.0 / period
            avg_gains = gains.ewm(alpha=alpha, adjust=False).mean()
            avg_losses = losses.ewm(alpha=alpha, adjust=False).mean()
            
            # Calculate Relative Strength
            rs = avg_gains / avg_losses.replace(0, np.finfo(float).eps)
            
            # Calculate RSI
            rsi = 100 - (100 / (1 + rs))
            
            # Fill NaN values with neutral RSI value (first few values will be NaN)
            return rsi.fillna(50)
            
        except Exception as e:
            logger.error(f"Error calculating RSI: {str(e)}")
            return pd.Series(index=df.index, data=50)  # Return neutral RSI
    
    def _generate_rsi_signals(self, df: pd.DataFrame, rsi: pd.Series) -> List[Signal]:
        """Generate trading signals based on RSI."""
        signals = []
        
        try:
            config = self.config.INDICATOR_PARAMS['rsi']
            oversold = config['oversold_threshold']
            overbought = config['overbought_threshold']
            
            current_rsi = rsi.iloc[-1]
            # Convert timestamp to proper datetime format
            current_time = pd.to_datetime(df.index[-1]) if not isinstance(df.index[-1], pd.Timestamp) else df.index[-1]
            
            if current_rsi <= oversold:
                signals.append(Signal(
                    indicator='rsi',
                    signal_type='buy',
                    strength=min(1.0, (oversold - current_rsi) / oversold),
                    value=current_rsi,
                    timestamp=current_time,
                    description=f"RSI oversold at {current_rsi:.2f}"
                ))
            
            elif current_rsi >= overbought:
                signals.append(Signal(
                    indicator='rsi',
                    signal_type='sell',
                    strength=min(1.0, (current_rsi - overbought) / (100 - overbought)),
                    value=current_rsi,
                    timestamp=current_time,
                    description=f"RSI overbought at {current_rsi:.2f}"
                ))
            
            else:
                signals.append(Signal(
                    indicator='rsi',
                    signal_type='hold',
                    strength=0.5,
                    value=current_rsi,
                    timestamp=current_time,
                    description=f"RSI neutral at {current_rsi:.2f}"
                ))
            
        except Exception as e:
            logger.error(f"Error generating RSI signals: {str(e)}")
        
        return signals
    
    def _calculate_macd(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Calculate MACD indicator using standard methodology."""
        try:
            config = self.config.INDICATOR_PARAMS['macd']
            fast = config['fast_period']
            slow = config['slow_period']
            signal = config['signal_period']
            
            # Ensure data is sorted by timestamp and clean
            df_clean = df.sort_index().dropna(subset=['close'])
            
            # Use standard EMA span method (most common in trading platforms)
            ema_fast = df_clean['close'].ewm(span=fast, adjust=False).mean()
            ema_slow = df_clean['close'].ewm(span=slow, adjust=False).mean()
            
            # Standard MACD calculation - simple difference
            macd_line = ema_fast - ema_slow
            signal_line = macd_line.ewm(span=signal, adjust=False).mean()
            histogram = macd_line - signal_line
            
            return {
                'macd_line': macd_line,
                'signal_line': signal_line,
                'macd_histogram': histogram
            }
            
        except Exception as e:
            logger.error(f"Error calculating MACD: {str(e)}")
            return {
                'macd_line': pd.Series(index=df.index, data=0),
                'signal_line': pd.Series(index=df.index, data=0),
                'macd_histogram': pd.Series(index=df.index, data=0)
            }
    
    def _generate_macd_signals(self, df: pd.DataFrame, macd_data: Dict[str, pd.Series]) -> List[Signal]:
        """Generate trading signals based on MACD."""
        signals = []
        
        try:
            macd_line = macd_data['macd_line']
            signal_line = macd_data['signal_line']
            histogram = macd_data['macd_histogram']
            
            # Convert timestamp to proper datetime format
            current_time = pd.to_datetime(df.index[-1]) if not isinstance(df.index[-1], pd.Timestamp) else df.index[-1]
            current_macd = macd_line.iloc[-1]
            current_signal = signal_line.iloc[-1]
            current_hist = histogram.iloc[-1]
            
            # MACD crossover signals
            if len(macd_line) >= 2:
                prev_macd = macd_line.iloc[-2]
                prev_signal = signal_line.iloc[-2]
                
                # Bullish crossover
                if prev_macd <= prev_signal and current_macd > current_signal:
                    signals.append(Signal(
                        indicator='macd',
                        signal_type='buy',
                        strength=min(1.0, abs(current_hist) / abs(current_macd) if current_macd != 0 else 0.5),
                        value=current_macd,
                        timestamp=current_time,
                        description="MACD bullish crossover"
                    ))
                
                # Bearish crossover
                elif prev_macd >= prev_signal and current_macd < current_signal:
                    signals.append(Signal(
                        indicator='macd',
                        signal_type='sell',
                        strength=min(1.0, abs(current_hist) / abs(current_macd) if current_macd != 0 else 0.5),
                        value=current_macd,
                        timestamp=current_time,
                        description="MACD bearish crossover"
                    ))
                
                else:
                    signals.append(Signal(
                        indicator='macd',
                        signal_type='hold',
                        strength=0.5,
                        value=current_macd,
                        timestamp=current_time,
                        description="MACD no clear signal"
                    ))
            
        except Exception as e:
            logger.error(f"Error generating MACD signals: {str(e)}")
        
        return signals
    
    def _calculate_moving_averages(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Calculate moving averages with proper data preprocessing."""
        try:
            config = self.config.INDICATOR_PARAMS['moving_average']
            short_period = config['short_period']
            long_period = config['long_period']
            
            # Ensure data is sorted by timestamp and clean
            df_clean = df.sort_index().dropna(subset=['close'])
            
            ma_short = df_clean['close'].rolling(window=short_period).mean()
            ma_long = df_clean['close'].rolling(window=long_period).mean()
            
            return {
                'ma_short': ma_short,
                'ma_long': ma_long
            }
            
        except Exception as e:
            logger.error(f"Error calculating moving averages: {str(e)}")
            return {
                'ma_short': pd.Series(index=df.index, data=df['close']),
                'ma_long': pd.Series(index=df.index, data=df['close'])
            }
    
    def _generate_ma_signals(self, df: pd.DataFrame, ma_data: Dict[str, pd.Series]) -> List[Signal]:
        """Generate trading signals based on moving averages."""
        signals = []
        
        try:
            ma_short = ma_data['ma_short']
            ma_long = ma_data['ma_long']
            
            # Convert timestamp to proper datetime format
            current_time = pd.to_datetime(df.index[-1]) if not isinstance(df.index[-1], pd.Timestamp) else df.index[-1]
            current_short = ma_short.iloc[-1]
            current_long = ma_long.iloc[-1]
            current_price = df['close'].iloc[-1]
            
            # Moving average crossover signals
            if not pd.isna(current_short) and not pd.isna(current_long):
                if current_short > current_long:
                    strength = min(1.0, (current_short - current_long) / current_long if current_long != 0 else 0.5)
                    signals.append(Signal(
                        indicator='moving_average',
                        signal_type='buy',
                        strength=strength,
                        value=current_price,
                        timestamp=current_time,
                        description=f"Short MA above Long MA"
                    ))
                
                elif current_short < current_long:
                    strength = min(1.0, (current_long - current_short) / current_long if current_long != 0 else 0.5)
                    signals.append(Signal(
                        indicator='moving_average',
                        signal_type='sell',
                        strength=strength,
                        value=current_price,
                        timestamp=current_time,
                        description=f"Short MA below Long MA"
                    ))
                
                else:
                    signals.append(Signal(
                        indicator='moving_average',
                        signal_type='hold',
                        strength=0.5,
                        value=current_price,
                        timestamp=current_time,
                        description="Moving averages converged"
                    ))
            
        except Exception as e:
            logger.error(f"Error generating MA signals: {str(e)}")
        
        return signals
    
    def _calculate_bollinger_bands(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Calculate Bollinger Bands with proper data preprocessing."""
        try:
            config = self.config.INDICATOR_PARAMS['bollinger_bands']
            period = config['period']
            std_dev = config['std_dev']
            
            # Ensure data is sorted by timestamp and clean
            df_clean = df.sort_index().dropna(subset=['close'])
            
            ma = df_clean['close'].rolling(window=period).mean()
            std = df_clean['close'].rolling(window=period).std()
            
            upper_band = ma + (std * std_dev)
            lower_band = ma - (std * std_dev)
            
            return {
                'bb_upper': upper_band,
                'bb_middle': ma,
                'bb_lower': lower_band
            }
            
        except Exception as e:
            logger.error(f"Error calculating Bollinger Bands: {str(e)}")
            return {
                'bb_upper': pd.Series(index=df.index, data=df['close']),
                'bb_middle': pd.Series(index=df.index, data=df['close']),
                'bb_lower': pd.Series(index=df.index, data=df['close'])
            }
    
    def _generate_bb_signals(self, df: pd.DataFrame, bb_data: Dict[str, pd.Series]) -> List[Signal]:
        """Generate trading signals based on Bollinger Bands."""
        signals = []
        
        try:
            upper_band = bb_data['bb_upper']
            lower_band = bb_data['bb_lower']
            
            # Convert timestamp to proper datetime format
            current_time = pd.to_datetime(df.index[-1]) if not isinstance(df.index[-1], pd.Timestamp) else df.index[-1]
            current_price = df['close'].iloc[-1]
            current_upper = upper_band.iloc[-1]
            current_lower = lower_band.iloc[-1]
            
            if not pd.isna(current_upper) and not pd.isna(current_lower):
                if current_price <= current_lower:
                    strength = min(1.0, (current_lower - current_price) / current_lower if current_lower != 0 else 0.5)
                    signals.append(Signal(
                        indicator='bollinger_bands',
                        signal_type='buy',
                        strength=strength,
                        value=current_price,
                        timestamp=current_time,
                        description="Price at lower Bollinger Band"
                    ))
                
                elif current_price >= current_upper:
                    strength = min(1.0, (current_price - current_upper) / current_upper if current_upper != 0 else 0.5)
                    signals.append(Signal(
                        indicator='bollinger_bands',
                        signal_type='sell',
                        strength=strength,
                        value=current_price,
                        timestamp=current_time,
                        description="Price at upper Bollinger Band"
                    ))
                
                else:
                    signals.append(Signal(
                        indicator='bollinger_bands',
                        signal_type='hold',
                        strength=0.5,
                        value=current_price,
                        timestamp=current_time,
                        description="Price within Bollinger Bands"
                    ))
            
        except Exception as e:
            logger.error(f"Error generating Bollinger Bands signals: {str(e)}")
        
        return signals
    
    def _calculate_volatility(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Calculate volatility indicators with simplified methodology."""
        try:
            # Ensure data is sorted by timestamp and clean
            df_clean = df.sort_index().dropna(subset=['close'])
            
            # Standard volatility using rolling standard deviation
            volatility = df_clean['close'].rolling(window=20).std()
            
            # Simplified Average True Range
            if 'high' in df_clean.columns and 'low' in df_clean.columns:
                high_low = df_clean['high'] - df_clean['low']
                high_close = np.abs(df_clean['high'] - df_clean['close'].shift())
                low_close = np.abs(df_clean['low'] - df_clean['close'].shift())
                
                true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
                atr = true_range.rolling(window=14).mean()
            else:
                # Fallback to price volatility if OHLC not available
                atr = volatility
            
            return {
                'volatility': volatility,
                'atr': atr
            }
            
        except Exception as e:
            logger.error(f"Error calculating volatility: {str(e)}")
            return {
                'volatility': pd.Series(index=df.index, data=0),
                'atr': pd.Series(index=df.index, data=0)
            }
    
    def _generate_volatility_signals(self, df: pd.DataFrame, vol_data: Dict[str, pd.Series]) -> List[Signal]:
        """Generate signals based on volatility."""
        signals = []
        
        try:
            volatility = vol_data['volatility']
            # Convert timestamp to proper datetime format
            current_time = pd.to_datetime(df.index[-1]) if not isinstance(df.index[-1], pd.Timestamp) else df.index[-1]
            current_vol = volatility.iloc[-1]
            
            if not pd.isna(current_vol):
                vol_mean = volatility.mean()
                vol_std = volatility.std()
                
                if current_vol > vol_mean + vol_std:
                    signals.append(Signal(
                        indicator='volatility',
                        signal_type='hold',  # High volatility suggests caution
                        strength=0.3,
                        value=current_vol,
                        timestamp=current_time,
                        description="High volatility detected"
                    ))
                
                elif current_vol < vol_mean - vol_std:
                    signals.append(Signal(
                        indicator='volatility',
                        signal_type='hold',  # Low volatility might suggest breakout coming
                        strength=0.7,
                        value=current_vol,
                        timestamp=current_time,
                        description="Low volatility - potential breakout"
                    ))
            
        except Exception as e:
            logger.error(f"Error generating volatility signals: {str(e)}")
        
        return signals
    
    def _calculate_momentum(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Calculate momentum indicators with simplified methodology."""
        try:
            config = self.config.INDICATOR_PARAMS['momentum']
            roc_period = config['roc_period']
            momentum_period = config['momentum_period']
            
            # Ensure data is sorted by timestamp and clean
            df_clean = df.sort_index().dropna(subset=['close'])
            
            # Standard Rate of Change (ROC) - percentage change
            roc = df_clean['close'].pct_change(periods=roc_period) * 100
            roc = roc.fillna(0)
            
            # Standard momentum - price difference
            momentum = df_clean['close'] - df_clean['close'].shift(momentum_period)
            momentum = momentum.fillna(0)
            
            return {
                'roc': roc,
                'momentum': momentum
            }
            
        except Exception as e:
            logger.error(f"Error calculating momentum: {str(e)}")
            return {
                'roc': pd.Series(index=df.index, data=0),
                'momentum': pd.Series(index=df.index, data=0)
            }
    
    def _generate_momentum_signals(self, df: pd.DataFrame, mom_data: Dict[str, pd.Series]) -> List[Signal]:
        """Generate signals based on momentum with simplified logic."""
        signals = []
        
        try:
            roc = mom_data['roc']
            momentum = mom_data['momentum']
            # Convert timestamp to proper datetime format
            current_time = pd.to_datetime(df.index[-1]) if not isinstance(df.index[-1], pd.Timestamp) else df.index[-1]
            current_roc = roc.iloc[-1]
            current_momentum = momentum.iloc[-1]
            
            # Standard momentum signal
            if not pd.isna(current_momentum):
                if current_momentum > 0:
                    signal_type = 'buy'
                    strength = min(1.0, abs(current_momentum) / df['close'].iloc[-1] * 100)
                elif current_momentum < 0:
                    signal_type = 'sell'
                    strength = min(1.0, abs(current_momentum) / df['close'].iloc[-1] * 100)
                else:
                    signal_type = 'hold'
                    strength = 0.5
                
                signals.append(Signal(
                    indicator='momentum',
                    signal_type=signal_type,
                    strength=max(0.1, strength),
                    value=current_momentum,
                    timestamp=current_time,
                    description=f"Momentum: {current_momentum:.2f}"
                ))
            
            # Standard ROC signal
            if not pd.isna(current_roc):
                if current_roc > 5:
                    signal_type = 'buy'
                elif current_roc < -5:
                    signal_type = 'sell'
                else:
                    signal_type = 'hold'
                
                signals.append(Signal(
                    indicator='roc',
                    signal_type=signal_type,
                    strength=min(1.0, abs(current_roc) / 20),
                    value=current_roc,
                    timestamp=current_time,
                    description=f"ROC: {current_roc:.2f}%"
                ))
            
        except Exception as e:
            logger.error(f"Error generating momentum signals: {str(e)}")
        
        return signals
    
    def _calculate_range_analysis(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Calculate range and support/resistance levels with proper data preprocessing."""
        try:
            # Ensure data is sorted by timestamp and clean
            df_clean = df.sort_index()
            
            # Calculate support and resistance using rolling min/max
            period = 20
            if 'high' in df_clean.columns and 'low' in df_clean.columns:
                support = df_clean['low'].rolling(window=period).min()
                resistance = df_clean['high'].rolling(window=period).max()
            else:
                # Fallback to close prices if OHLC not available
                support = df_clean['close'].rolling(window=period).min()
                resistance = df_clean['close'].rolling(window=period).max()
            
            # Range width
            range_width = resistance - support
            
            # Price position within range (0 = at support, 1 = at resistance)
            current_price = df_clean['close']
            price_position = (current_price - support) / (resistance - support)
            price_position = price_position.fillna(0.5)
            
            # Breakout detection
            upper_breakout = current_price > resistance
            lower_breakout = current_price < support
            
            return {
                'support': support,
                'resistance': resistance,
                'range_width': range_width,
                'price_position': price_position,
                'upper_breakout': upper_breakout,
                'lower_breakout': lower_breakout
            }
            
        except Exception as e:
            logger.error(f"Error calculating range analysis: {str(e)}")
            return {
                'support': pd.Series(index=df.index, data=df['close']),
                'resistance': pd.Series(index=df.index, data=df['close']),
                'range_width': pd.Series(index=df.index, data=0),
                'price_position': pd.Series(index=df.index, data=0.5),
                'upper_breakout': pd.Series(index=df.index, data=False),
                'lower_breakout': pd.Series(index=df.index, data=False)
            }
    
    def _generate_range_signals(self, df: pd.DataFrame, range_data: Dict[str, pd.Series]) -> List[Signal]:
        """Generate signals based on range analysis."""
        signals = []
        
        try:
            # Convert timestamp to proper datetime format
            current_time = pd.to_datetime(df.index[-1]) if not isinstance(df.index[-1], pd.Timestamp) else df.index[-1]
            current_price = df['close'].iloc[-1]
            current_support = range_data['support'].iloc[-1]
            current_resistance = range_data['resistance'].iloc[-1]
            price_position = range_data['price_position'].iloc[-1]
            upper_breakout = range_data['upper_breakout'].iloc[-1]
            lower_breakout = range_data['lower_breakout'].iloc[-1]
            
            # Breakout signals
            if upper_breakout:
                signals.append(Signal(
                    indicator='range_analysis',
                    signal_type='buy',
                    strength=0.8,
                    value=current_price,
                    timestamp=current_time,
                    description=f"Upward breakout above resistance at {current_resistance:.2f}"
                ))
            
            elif lower_breakout:
                signals.append(Signal(
                    indicator='range_analysis',
                    signal_type='sell',
                    strength=0.8,
                    value=current_price,
                    timestamp=current_time,
                    description=f"Downward breakout below support at {current_support:.2f}"
                ))
            
            # Range-bound signals
            elif price_position <= 0.2:  # Near support
                signals.append(Signal(
                    indicator='range_analysis',
                    signal_type='buy',
                    strength=0.6,
                    value=current_price,
                    timestamp=current_time,
                    description=f"Price near support level at {current_support:.2f}"
                ))
            
            elif price_position >= 0.8:  # Near resistance
                signals.append(Signal(
                    indicator='range_analysis',
                    signal_type='sell',
                    strength=0.6,
                    value=current_price,
                    timestamp=current_time,
                    description=f"Price near resistance level at {current_resistance:.2f}"
                ))
            
            else:  # Mid-range
                signals.append(Signal(
                    indicator='range_analysis',
                    signal_type='hold',
                    strength=0.5,
                    value=current_price,
                    timestamp=current_time,
                    description=f"Price in mid-range between {current_support:.2f} and {current_resistance:.2f}"
                ))
            
        except Exception as e:
            logger.error(f"Error generating range signals: {str(e)}")
        
        return signals
    
    def _generate_summary(self, signals: List[Signal], indicators: Dict[str, pd.Series]) -> Dict[str, Any]:
        """Generate summary of signals and indicators."""
        try:
            if not signals:
                return {
                    'overall_signal': 'hold',
                    'signal_strength': 0.0,
                    'signal_count': 0,
                    'buy_signals': 0,
                    'sell_signals': 0,
                    'hold_signals': 0
                }
            
            buy_signals = [s for s in signals if s.signal_type == 'buy']
            sell_signals = [s for s in signals if s.signal_type == 'sell']
            hold_signals = [s for s in signals if s.signal_type == 'hold']
            
            # Calculate weighted scores
            buy_score = sum(s.strength for s in buy_signals)
            sell_score = sum(s.strength for s in sell_signals)
            
            # Determine overall signal
            if buy_score > sell_score:
                overall_signal = 'buy'
                signal_strength = min(1.0, buy_score / len(signals))
            elif sell_score > buy_score:
                overall_signal = 'sell'
                signal_strength = min(1.0, sell_score / len(signals))
            else:
                overall_signal = 'hold'
                signal_strength = 0.5
            
            return {
                'overall_signal': overall_signal,
                'signal_strength': signal_strength,
                'signal_count': len(signals),
                'buy_signals': len(buy_signals),
                'sell_signals': len(sell_signals),
                'hold_signals': len(hold_signals),
                'buy_score': buy_score,
                'sell_score': sell_score
            }
            
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            return {
                'overall_signal': 'hold',
                'signal_strength': 0.0,
                'signal_count': 0,
                'buy_signals': 0,
                'sell_signals': 0,
                'hold_signals': 0
            }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on signal service.
        
        Returns:
            Health status information
        """
        try:
            # Test signal calculation with dummy data
            test_data = pd.DataFrame({
                'open': [100, 101, 102, 103, 104],
                'high': [102, 103, 104, 105, 106],
                'low': [99, 100, 101, 102, 103],
                'close': [101, 102, 103, 104, 105],
                'volume': [1000, 1100, 1200, 1300, 1400]
            }, index=pd.date_range('2024-01-01', periods=5, freq='D'))
            
            result = self.calculate_signals(test_data, 'group1')
            
            if not isinstance(result, SignalResult):
                raise Exception("Signal calculation returned invalid result")
            
            return {
                "status": "healthy",
                "message": "Signal service is operational",
                "test_signals": len(result.signals)
            }
            
        except Exception as e:
            logger.error(f"Signal service health check failed: {str(e)}")
            return {
                "status": "unhealthy",
                "message": f"Signal service error: {str(e)}"
            }
