"""Data type definitions and conversions for JDF.

This module handles type conversions between Polars, NumPy, and JAX,
with special support for temporal types (datetime, date, time).
"""

from __future__ import annotations
from typing import Any, Union, Optional, Literal
from enum import Enum
import numpy as np
import jax
import jax.numpy as jnp
import polars as pl
from datetime import datetime, date, time
from dataclasses import dataclass

# Enable JAX 64-bit support by default
jax.config.update("jax_enable_x64", True)


class TemporalType(Enum):
    """Temporal type semantics for columns."""
    DATETIME_NS = "datetime_ns"  # int64: nanoseconds since Unix epoch (ONLY supported datetime)
    DATE_DAYS = "date_days"      # int32: days since Unix epoch
    DATE_INT = "date_int"        # int32: YYYYMMDD format (e.g., 20240110)
    TIME_NS = "time_ns"          # int64: nanoseconds since midnight (ONLY supported time)


class SemanticType(Enum):
    """Semantic type for columns beyond temporal."""
    SYMBOL = "symbol"  # Interned string (like KDB sym type)


@dataclass
class ColumnType:
    """Type information for a column."""
    jax_dtype: jnp.dtype  # The JAX dtype used for computation
    semantic_type: Optional[Union[TemporalType, SemanticType]] = None  # Optional semantics
    polars_dtype: Optional[Any] = None  # Original Polars dtype for restoration
    
    @property
    def is_temporal(self) -> bool:
        """Check if this is a temporal type."""
        return isinstance(self.semantic_type, TemporalType)
    
    @property
    def is_string(self) -> bool:
        """Check if this is a string type."""
        return self.polars_dtype == pl.Utf8 if self.polars_dtype else False
    
    @property
    def is_symbol(self) -> bool:
        """Check if this is a symbol type (interned string)."""
        return self.semantic_type == SemanticType.SYMBOL


# Mapping of Polars dtypes to JDF column types
POLARS_TO_JDF_TYPE = {
    # Numeric types
    pl.Float32: ColumnType(jnp.float32),
    pl.Float64: ColumnType(jnp.float64),
    pl.Int8: ColumnType(jnp.int8),
    pl.Int16: ColumnType(jnp.int16),
    pl.Int32: ColumnType(jnp.int32),
    pl.Int64: ColumnType(jnp.int64),
    pl.UInt8: ColumnType(jnp.uint8),
    pl.UInt16: ColumnType(jnp.uint16),
    pl.UInt32: ColumnType(jnp.uint32),
    pl.UInt64: ColumnType(jnp.uint64),
    pl.Boolean: ColumnType(jnp.bool_),
    
    # String type (special handling - not converted to JAX)
    pl.Utf8: ColumnType(jnp.int32, polars_dtype=pl.Utf8),  # Placeholder dtype
}


def get_datetime_column_type(time_unit: Literal["ns", "us", "ms"]) -> ColumnType:
    """Get column type for datetime - always converts to nanoseconds."""
    # We always use nanoseconds internally, regardless of input
    return ColumnType(jnp.int64, TemporalType.DATETIME_NS, pl.Datetime(time_unit=time_unit))


def get_date_column_type(format: Literal["days", "int"] = "days") -> ColumnType:
    """Get column type for date."""
    if format == "days":
        return ColumnType(jnp.int32, TemporalType.DATE_DAYS, pl.Date)
    elif format == "int":
        return ColumnType(jnp.int32, TemporalType.DATE_INT, pl.Date)
    else:
        raise ValueError(f"Unsupported date format: {format}")


def get_time_column_type() -> ColumnType:
    """Get column type for time - always uses nanoseconds."""
    return ColumnType(jnp.int64, TemporalType.TIME_NS, pl.Time)


def get_symbol_column_type() -> ColumnType:
    """Get column type for symbols (interned strings)."""
    return ColumnType(jnp.int32, SemanticType.SYMBOL, pl.Utf8)


def infer_column_type(series: pl.Series) -> ColumnType:
    """Infer JDF column type from a Polars series."""
    dtype = series.dtype
    
    # Handle datetime types
    if isinstance(dtype, pl.Datetime):
        return get_datetime_column_type(dtype.time_unit)
    
    # Handle date type
    if dtype == pl.Date:
        return get_date_column_type("int")
    
    # Handle time type  
    if dtype == pl.Time:
        return get_time_column_type()
    
    # Handle duration type
    if isinstance(dtype, pl.Duration):
        # Always convert to nanoseconds internally
        return ColumnType(jnp.int64, polars_dtype=dtype)
    
    # Handle numeric and other types
    if dtype in POLARS_TO_JDF_TYPE:
        return POLARS_TO_JDF_TYPE[dtype]
    
    # Default fallback
    raise ValueError(f"Unsupported Polars dtype: {dtype}")


def convert_to_jax(series: pl.Series, column_type: ColumnType) -> Union[jnp.ndarray, np.ndarray]:
    """Convert a Polars series to JAX array with proper type handling."""
    
    # Symbol columns - convert to interned integers (traceable)
    if column_type.is_symbol:
        from jdf.sym_type import SymType
        sym_data = SymType.from_strings(series)
        return sym_data.to_jax()
    
    # String columns stay as NumPy arrays
    if column_type.is_string:
        return series.to_numpy()
    
    # Handle temporal types
    if column_type.is_temporal:
        if column_type.semantic_type == TemporalType.DATE_INT:
            # Convert date to YYYYMMDD integer format
            if series.dtype == pl.Date:
                # Convert dates to YYYYMMDD integers
                dates = series.to_list()
                yyyymmdd = np.array([
                    d.year * 10000 + d.month * 100 + d.day 
                    if d is not None else 0
                    for d in dates
                ], dtype=np.int32)
                return jnp.array(yyyymmdd)
        elif column_type.semantic_type == TemporalType.DATE_DAYS:
            # Polars dates are already days since epoch when converted to numpy
            np_array = series.to_numpy()
            return jnp.array(np_array.astype(np.int32))
        elif column_type.semantic_type == TemporalType.TIME_NS:
            # Convert time to nanoseconds since midnight
            times = series.to_list()
            ns_array = np.array([
                (t.hour * 3600 + t.minute * 60 + t.second) * 1_000_000_000 + t.microsecond * 1000
                if t is not None else 0
                for t in times
            ], dtype=np.int64)
            return jnp.array(ns_array)
        elif column_type.semantic_type == TemporalType.DATETIME_NS:
            # Convert datetime to nanoseconds
            # Check the original dtype to see if we need to convert
            if hasattr(series.dtype, 'time_unit'):
                np_array = series.to_numpy()
                if series.dtype.time_unit == 'us':
                    # Convert microseconds to nanoseconds
                    return jnp.array(np_array.astype(np.int64) * 1000)
                elif series.dtype.time_unit == 'ms':
                    # Convert milliseconds to nanoseconds
                    return jnp.array(np_array.astype(np.int64) * 1_000_000)
                else:  # Already in nanoseconds
                    return jnp.array(np_array.astype(np.int64))
            else:
                # Fallback
                np_array = series.to_numpy()
                return jnp.array(np_array.astype(np.int64))
    
    # Regular numeric conversion with NaN handling
    np_array = series.to_numpy()
    with np.errstate(invalid='ignore'):  # Suppress NaN conversion warnings
        return jnp.array(np_array.astype(column_type.jax_dtype))


def convert_from_jax(
    array: Union[jnp.ndarray, np.ndarray], 
    column_type: ColumnType,
    column_name: str
) -> pl.Series:
    """Convert a JAX array back to Polars series with proper type restoration."""
    
    # Convert JAX to numpy
    if isinstance(array, jnp.ndarray):
        np_array = np.array(array)
    else:
        np_array = array
    
    # Handle symbol columns - convert back to strings
    if column_type.is_symbol:
        from jdf.sym_type import SymType, get_symbol_table
        symbol_table = get_symbol_table()
        strings = symbol_table.lookup_many(np_array)
        return pl.Series(column_name, strings, dtype=pl.Utf8)
    
    # Handle string columns
    if column_type.is_string:
        return pl.Series(column_name, np_array, dtype=pl.Utf8)
    
    # Handle temporal types
    if column_type.is_temporal:
        if column_type.semantic_type == TemporalType.DATETIME_NS:
            # Convert nanoseconds back to original polars datetime format
            if column_type.polars_dtype and hasattr(column_type.polars_dtype, 'time_unit'):
                if column_type.polars_dtype.time_unit == 'us':
                    # Convert nanoseconds to microseconds
                    us_array = np_array // 1000
                    return pl.Series(column_name, us_array, dtype=pl.Int64).cast(pl.Datetime("us"))
                elif column_type.polars_dtype.time_unit == 'ms':
                    # Convert nanoseconds to milliseconds
                    ms_array = np_array // 1_000_000
                    return pl.Series(column_name, ms_array, dtype=pl.Int64).cast(pl.Datetime("ms"))
                else:  # Keep as nanoseconds
                    return pl.Series(column_name, np_array, dtype=pl.Int64).cast(pl.Datetime("ns"))
            else:
                # Default to nanoseconds
                return pl.Series(column_name, np_array, dtype=pl.Int64).cast(pl.Datetime("ns"))
        elif column_type.semantic_type == TemporalType.DATE_DAYS:
            # Convert days to date
            return pl.Series(column_name, np_array, dtype=pl.Int32).cast(pl.Date)
        elif column_type.semantic_type == TemporalType.DATE_INT:
            # Convert YYYYMMDD integers to dates
            years = np_array // 10000
            months = (np_array % 10000) // 100
            days = np_array % 100
            # Create date strings and parse
            date_strings = [
                f"{y:04d}-{m:02d}-{d:02d}"
                for y, m, d in zip(years, months, days)
            ]
            return pl.Series(column_name, date_strings).str.to_date()
        elif column_type.semantic_type == TemporalType.TIME_NS:
            # Convert nanoseconds back to time objects
            times = []
            for ns in np_array:
                total_seconds = int(ns) // 1_000_000_000
                hours = total_seconds // 3600
                minutes = (total_seconds % 3600) // 60
                seconds = total_seconds % 60
                microseconds = (int(ns) % 1_000_000_000) // 1000
                times.append(time(hours, minutes, seconds, microseconds))
            return pl.Series(column_name, times, dtype=pl.Time)
    
    # Handle regular numeric types
    if column_type.polars_dtype:
        return pl.Series(column_name, np_array, dtype=column_type.polars_dtype)
    
    # Default: infer from numpy dtype
    return pl.Series(column_name, np_array)


def format_temporal_value(value: Union[int, float], temporal_type: TemporalType) -> str:
    """Format a temporal value for display."""
    if temporal_type == TemporalType.DATETIME_NS:
        # Convert nanoseconds to datetime
        dt = datetime.fromtimestamp(value / 1e9)
        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]  # Show milliseconds
    elif temporal_type == TemporalType.DATE_DAYS:
        # Convert days since epoch to date
        dt = datetime.fromtimestamp(value * 86400)
        return dt.strftime("%Y-%m-%d")
    elif temporal_type == TemporalType.DATE_INT:
        # Format YYYYMMDD integer
        value = int(value)
        year = value // 10000
        month = (value % 10000) // 100
        day = value % 100
        return f"{year:04d}-{month:02d}-{day:02d}"
    elif temporal_type == TemporalType.TIME_NS:
        # Convert nanoseconds since midnight to time
        total_seconds = value / 1e9
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
    else:
        return str(value)