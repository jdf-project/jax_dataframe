"""Datetime operations for JDF columns."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any
from dataclasses import dataclass
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jdf.expression import Column


@dataclass 
class DatetimeAccessor:
    """Datetime accessor providing methods like .dt.date() and .dt.time()."""
    
    column: Column
    
    def date(self) -> DateExtractExpr:
        """Extract the date part from a datetime column."""
        return DateExtractExpr(self.column, "date")
    
    def time(self) -> DateExtractExpr:
        """Extract the time part from a datetime column."""
        return DateExtractExpr(self.column, "time")
    
    def year(self) -> DateExtractExpr:
        """Extract the year from a datetime column."""
        return DateExtractExpr(self.column, "year")
    
    def month(self) -> DateExtractExpr:
        """Extract the month from a datetime column."""
        return DateExtractExpr(self.column, "month")
    
    def day(self) -> DateExtractExpr:
        """Extract the day from a datetime column."""
        return DateExtractExpr(self.column, "day")
    
    def hour(self) -> DateExtractExpr:
        """Extract the hour from a datetime column."""
        return DateExtractExpr(self.column, "hour")
    
    def minute(self) -> DateExtractExpr:
        """Extract the minute from a datetime column.""" 
        return DateExtractExpr(self.column, "minute")
    
    def second(self) -> DateExtractExpr:
        """Extract the second from a datetime column."""
        return DateExtractExpr(self.column, "second")
    
    def weekday(self) -> DateExtractExpr:
        """Extract the weekday (0=Monday, 6=Sunday) from a datetime column."""
        return DateExtractExpr(self.column, "weekday")
    


@dataclass
class DateExtractExpr:
    """Expression for extracting date/time components."""
    from jdf.expression import Expr
    
    column: Column
    component: str  # 'date', 'time', 'year', 'month', 'day', 'hour', 'minute', 'second', 'weekday'
    
    def __repr__(self) -> str:
        return f"col('{self.column.name}').dt.{self.component}()"
    
    def alias(self, name: str):
        """Alias this date extraction expression."""
        from jdf.expression import Alias
        return Alias(self, name)




def extract_date_component(dt_array: jnp.ndarray, component: str) -> jnp.ndarray:
    """Extract date/time components from datetime array.
    
    Args:
        dt_array: JAX array of datetime64 values (as nanoseconds since epoch)
        component: Component to extract ('date', 'time', 'year', etc.)
    
    Returns:
        JAX array with extracted component
    """
    # Convert to numpy and interpret as datetime64[ns]
    dt_ns = np.array(dt_array, dtype='datetime64[ns]')
    
    if component == "date":
        # Extract date part as KDB-style YYYYMMDD integer
        # Extract year, month, day components
        years = dt_ns.astype('datetime64[Y]').astype(int) + 1970
        year_start = dt_ns.astype('datetime64[Y]')
        months = (dt_ns.astype('datetime64[M]') - year_start.astype('datetime64[M]')).astype(int) + 1
        month_start = dt_ns.astype('datetime64[M]')
        days = (dt_ns.astype('datetime64[D]') - month_start.astype('datetime64[D]')).astype(int) + 1
        
        # Combine as YYYYMMDD
        date_ints = years * 10000 + months * 100 + days
        return jnp.array(date_ints)
    
    elif component == "time":
        # Extract time part as nanoseconds since midnight
        date_part = dt_ns.astype('datetime64[D]')
        time_nanoseconds = (dt_ns - date_part) / np.timedelta64(1, 'ns')
        return jnp.array(time_nanoseconds.astype('int64'))
    
    elif component == "year":
        years = dt_ns.astype('datetime64[Y]').astype(int) + 1970
        return jnp.array(years, dtype=jnp.int32)
    
    elif component == "month":
        # Get month (1-12)
        years = dt_ns.astype('datetime64[Y]')
        months = (dt_ns.astype('datetime64[M]') - years.astype('datetime64[M]')).astype(int) + 1
        return jnp.array(months)
    
    elif component == "day":
        # Get day of month (1-31)
        months = dt_ns.astype('datetime64[M]')
        days = (dt_ns.astype('datetime64[D]') - months.astype('datetime64[D]')).astype(int) + 1
        return jnp.array(days)
    
    elif component == "hour":
        # Get hour (0-23)
        date_part = dt_ns.astype('datetime64[D]')
        hours = ((dt_ns - date_part) / np.timedelta64(1, 'h')).astype(int)
        return jnp.array(hours)
    
    elif component == "minute":
        # Get minute (0-59)
        hour_part = dt_ns.astype('datetime64[h]')
        minutes = ((dt_ns - hour_part) / np.timedelta64(1, 'm')).astype(int)
        return jnp.array(minutes)
    
    elif component == "second":
        # Get second (0-59)
        minute_part = dt_ns.astype('datetime64[m]')
        seconds = ((dt_ns - minute_part) / np.timedelta64(1, 's')).astype(int)
        return jnp.array(seconds)
    
    elif component == "weekday":
        # Get weekday (0=Monday, 6=Sunday)
        # numpy's datetime64 weekday: 0=Monday, 6=Sunday (matches our convention)
        weekdays = (dt_ns.astype('datetime64[D]').view('int64') - 4) % 7
        return jnp.array(weekdays)
    
    else:
        raise ValueError(f"Unknown datetime component: {component}")


