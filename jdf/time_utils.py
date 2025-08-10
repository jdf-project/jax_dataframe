"""Time period parsing and utilities for JDF.

Handles conversion of time period strings (e.g., "5m", "1h", "1d") to
appropriate numeric values for rolling window operations.
"""

from typing import Tuple, Optional
import re
from datetime import timedelta


def parse_time_period(period: str) -> Tuple[int, str]:
    """Parse a time period string into numeric value and unit.
    
    Args:
        period: Time period string (e.g., "5m", "1h", "30s", "1d", "1w")
        
    Returns:
        Tuple of (value, unit) where unit is one of:
        - 'ns': nanoseconds
        - 'us': microseconds  
        - 'ms': milliseconds
        - 's': seconds
        - 'm': minutes
        - 'h': hours
        - 'd': days
        - 'w': weeks
        
    Examples:
        >>> parse_time_period("5m")
        (5, 'm')
        >>> parse_time_period("1h30m")
        ValueError: Complex periods not yet supported
        >>> parse_time_period("2.5h")
        (2.5, 'h')
    """
    # Regular expression to match number (int or float) and unit
    pattern = r'^(\d+(?:\.\d+)?)\s*([a-zA-Z]+)$'
    match = re.match(pattern, period.strip())
    
    if not match:
        raise ValueError(f"Invalid time period format: {period}")
    
    value_str, unit = match.groups()
    value = float(value_str) if '.' in value_str else int(value_str)
    
    # Normalize unit names
    unit_map = {
        'ns': 'ns', 'nanosecond': 'ns', 'nanoseconds': 'ns',
        'us': 'us', 'microsecond': 'us', 'microseconds': 'us',
        'ms': 'ms', 'millisecond': 'ms', 'milliseconds': 'ms',
        's': 's', 'sec': 's', 'second': 's', 'seconds': 's',
        'm': 'm', 'min': 'm', 'minute': 'm', 'minutes': 'm',
        'h': 'h', 'hr': 'h', 'hour': 'h', 'hours': 'h',
        'd': 'd', 'day': 'd', 'days': 'd',
        'w': 'w', 'week': 'w', 'weeks': 'w',
    }
    
    normalized_unit = unit_map.get(unit.lower())
    if not normalized_unit:
        raise ValueError(f"Unknown time unit: {unit}")
    
    return value, normalized_unit


def time_period_to_nanoseconds(period: str) -> int:
    """Convert a time period string to nanoseconds.
    
    Args:
        period: Time period string (e.g., "5m", "1h", "30s")
        
    Returns:
        Number of nanoseconds
        
    Examples:
        >>> time_period_to_nanoseconds("1s")
        1000000000
        >>> time_period_to_nanoseconds("1m")
        60000000000
        >>> time_period_to_nanoseconds("1h")
        3600000000000
    """
    value, unit = parse_time_period(period)
    
    # Conversion factors to nanoseconds
    conversions = {
        'ns': 1,
        'us': 1_000,
        'ms': 1_000_000,
        's': 1_000_000_000,
        'm': 60 * 1_000_000_000,
        'h': 3600 * 1_000_000_000,
        'd': 86400 * 1_000_000_000,
        'w': 7 * 86400 * 1_000_000_000,
    }
    
    return int(value * conversions[unit])


def time_period_to_timedelta(period: str) -> timedelta:
    """Convert a time period string to a Python timedelta.
    
    Args:
        period: Time period string (e.g., "5m", "1h", "30s")
        
    Returns:
        timedelta object
        
    Examples:
        >>> time_period_to_timedelta("1h")
        timedelta(hours=1)
        >>> time_period_to_timedelta("30m")
        timedelta(minutes=30)
    """
    value, unit = parse_time_period(period)
    
    # Map units to timedelta kwargs
    if unit == 'ns':
        # timedelta doesn't support nanoseconds directly
        return timedelta(microseconds=value / 1000)
    elif unit == 'us':
        return timedelta(microseconds=value)
    elif unit == 'ms':
        return timedelta(milliseconds=value)
    elif unit == 's':
        return timedelta(seconds=value)
    elif unit == 'm':
        return timedelta(minutes=value)
    elif unit == 'h':
        return timedelta(hours=value)
    elif unit == 'd':
        return timedelta(days=value)
    elif unit == 'w':
        return timedelta(weeks=value)
    else:
        raise ValueError(f"Unsupported unit for timedelta: {unit}")


def calculate_window_size_for_period(
    period: str,
    time_column_resolution: str = 'ns'
) -> int:
    """Calculate window size in number of rows for a time period.
    
    This is an approximation that assumes regular time intervals.
    For irregular time series, use time-based windowing instead.
    
    Args:
        period: Time period string (e.g., "5m", "1h")
        time_column_resolution: Resolution of time column ('ns', 'us', 'ms', 's')
        
    Returns:
        Approximate window size in number of rows
    """
    period_ns = time_period_to_nanoseconds(period)
    
    # Assume 1-second intervals by default
    # This would need to be calculated from actual data
    interval_ns = 1_000_000_000  # 1 second
    
    return max(1, int(period_ns / interval_ns))


def get_time_boundaries_for_window(
    current_time_ns: int,
    window_period: str,
    center: bool = False
) -> Tuple[int, int]:
    """Calculate time boundaries for a rolling window.
    
    Args:
        current_time_ns: Current time in nanoseconds
        window_period: Window period string (e.g., "5m", "1h")
        center: Whether to center the window on current time
        
    Returns:
        Tuple of (start_time_ns, end_time_ns)
    """
    window_ns = time_period_to_nanoseconds(window_period)
    
    if center:
        half_window = window_ns // 2
        start_time = current_time_ns - half_window
        end_time = current_time_ns + half_window + (window_ns % 2)
    else:
        # Backward-looking window
        start_time = current_time_ns - window_ns + 1
        end_time = current_time_ns + 1
    
    return start_time, end_time