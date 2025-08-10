"""Symbol type support for JDF, following KDB's sym type model.

In KDB, symbols are interned strings that are stored as integers internally
for efficient comparison and memory usage. This is crucial for HFT/quant
applications where you join on symbols millions of times.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, field
import numpy as np
import jax.numpy as jnp
import polars as pl


@dataclass
class SymbolTable:
    """Global symbol table for interning strings.
    
    Maps strings to integer codes for efficient operations.
    Similar to KDB's symbol table that backs the sym type.
    """
    _str_to_int: Dict[str, int] = field(default_factory=dict)
    _int_to_str: List[str] = field(default_factory=list)
    _next_id: int = 0
    
    def intern(self, value: str) -> int:
        """Intern a string and return its integer code."""
        if value in self._str_to_int:
            return self._str_to_int[value]
        
        # Assign new ID
        id = self._next_id
        self._str_to_int[value] = id
        self._int_to_str.append(value)
        self._next_id += 1
        return id
    
    def intern_many(self, values: Union[List[str], np.ndarray]) -> np.ndarray:
        """Intern multiple strings and return integer codes."""
        codes = np.zeros(len(values), dtype=np.int32)
        for i, val in enumerate(values):
            codes[i] = self.intern(val)
        return codes
    
    def lookup(self, code: int) -> str:
        """Look up string by integer code."""
        if 0 <= code < len(self._int_to_str):
            return self._int_to_str[code]
        raise ValueError(f"Invalid symbol code: {code}")
    
    def lookup_many(self, codes: Union[np.ndarray, jnp.ndarray]) -> List[str]:
        """Look up multiple strings by codes."""
        if isinstance(codes, jnp.ndarray):
            codes = np.array(codes)
        return [self.lookup(int(code)) for code in codes]
    
    def size(self) -> int:
        """Return number of interned symbols."""
        return len(self._int_to_str)
    
    def clear(self):
        """Clear the symbol table."""
        self._str_to_int.clear()
        self._int_to_str.clear()
        self._next_id = 0


# Global symbol table instance (like KDB's global sym table)
_global_symbol_table = SymbolTable()


def get_symbol_table() -> SymbolTable:
    """Get the global symbol table."""
    return _global_symbol_table


@dataclass
class SymType:
    """Symbol type for columns (like KDB's sym type).
    
    Stores data as integer codes but displays as strings.
    Enables traceable operations on symbolic data.
    """
    codes: jnp.ndarray  # Integer codes (traceable)
    symbol_table: SymbolTable = field(default_factory=get_symbol_table)
    
    @classmethod
    def from_strings(cls, strings: Union[List[str], np.ndarray, pl.Series]) -> 'SymType':
        """Create SymType from string data."""
        symbol_table = get_symbol_table()
        
        if isinstance(strings, pl.Series):
            strings = strings.to_list()
        elif isinstance(strings, np.ndarray):
            strings = strings.tolist()
        
        # Intern all strings
        codes_np = symbol_table.intern_many(strings)
        codes_jax = jnp.array(codes_np, dtype=jnp.int32)
        
        return cls(codes=codes_jax, symbol_table=symbol_table)
    
    def to_strings(self) -> np.ndarray:
        """Convert back to string array."""
        strings = self.symbol_table.lookup_many(self.codes)
        return np.array(strings, dtype=object)
    
    def to_jax(self) -> jnp.ndarray:
        """Get JAX array of codes (for traceable operations)."""
        return self.codes
    
    def __len__(self) -> int:
        """Return length of the symbol array."""
        return len(self.codes)
    
    def __getitem__(self, idx) -> Union[int, jnp.ndarray]:
        """Get symbol code(s) by index."""
        return self.codes[idx]
    
    def unique(self) -> jnp.ndarray:
        """Get unique symbol codes."""
        return jnp.unique(self.codes)
    
    def __eq__(self, other: Union['SymType', str, int]) -> jnp.ndarray:
        """Equality comparison (traceable)."""
        if isinstance(other, SymType):
            return self.codes == other.codes
        elif isinstance(other, str):
            # Compare with interned string
            code = self.symbol_table.intern(other)
            return self.codes == code
        elif isinstance(other, (int, np.integer)):
            return self.codes == other
        else:
            raise TypeError(f"Cannot compare SymType with {type(other)}")
    
    def isin(self, values: Union[List[str], 'SymType']) -> jnp.ndarray:
        """Check if symbols are in a list of values (traceable)."""
        if isinstance(values, SymType):
            value_codes = values.codes
        else:
            # Intern the strings
            value_codes = jnp.array([self.symbol_table.intern(v) for v in values])
        
        # Traceable membership test
        return jnp.isin(self.codes, value_codes)


def is_sym_type(obj: Any) -> bool:
    """Check if object is a SymType."""
    return isinstance(obj, SymType)


def create_sym_column(series: pl.Series) -> SymType:
    """Create a SymType from a Polars string series.
    
    This is the main entry point for converting string columns
    to symbol columns for efficient operations.
    """
    if series.dtype != pl.Utf8:
        raise ValueError(f"Expected string column, got {series.dtype}")
    
    return SymType.from_strings(series)