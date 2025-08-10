"""Core DataFrame classes for JDF - all DataFrames are lazy."""

from __future__ import annotations
from typing import Any, Optional, Union, Sequence, Dict, List, TYPE_CHECKING, Callable
from dataclasses import dataclass, field
import jax.numpy as jnp
import numpy as np
import polars as pl
from jdf.types import Schema, DType
from jdf.expression import Expr, Column, col
from jdf.operations import Operation, Select, Filter, WithColumns
from jdf.dtypes import infer_column_type, convert_to_jax, convert_from_jax, ColumnType

if TYPE_CHECKING:
    from jdf.groupby import GroupBy
    from jdf.rolling import GroupByDynamic

@dataclass
class DataFrame:
    """Lazy DataFrame that builds up a computation graph.
    
    Can be initialized with:
    - data: A Polars DataFrame to use as source data
    - schema: A Schema defining columns and types (for schema-only initialization)
    - name: Optional name for this DataFrame (used when collecting with external data)
    """
    
    operations: list[Operation] = field(default_factory=list)
    data: Optional[pl.DataFrame] = None
    schema: Optional[Schema] = None
    name: Optional[str] = None
    _parent: Optional[DataFrame] = None
    _dependencies: set[str] = field(default_factory=set)
    
    def __post_init__(self):
        if self.data is not None and self.schema is None:
            columns = self.data.columns
            dtypes = {}
            column_types = {}
            
            # Infer types for each column
            for col in columns:
                series = self.data[col]
                col_type = infer_column_type(series)
                column_types[col] = col_type
                dtypes[col] = col_type.jax_dtype if not col_type.is_string else str
            
            self.schema = Schema(columns=columns, dtypes=dtypes, column_types=column_types)
        elif self.data is None and self.schema is None:
            raise ValueError("DataFrame must be initialized with either data or schema")
        
        # Track dependencies if this is a schema-only DataFrame
        if self.data is None and self.name is not None:
            self._dependencies.add(self.name)
    
    def select(self, *exprs: Union[str, Expr]) -> DataFrame:
        """Select columns or expressions."""
        expressions = [col(e) if isinstance(e, str) else e for e in exprs]
        new_frame = DataFrame(
            operations=[],  # Don't copy parent operations
            data=None,
            schema=self.schema,
            name=self.name,
            _parent=self,
            _dependencies=self._dependencies.copy()
        )
        new_frame.operations.append(Select(expressions))
        return new_frame
    
    def filter(self, predicate: Union[Expr, bool]) -> DataFrame:
        """Filter rows based on a predicate."""
        if not isinstance(predicate, Expr):
            raise ValueError("Filter predicate must be an expression")
        new_frame = DataFrame(
            operations=[],  # Don't copy parent operations
            data=None,
            schema=self.schema,
            name=self.name,
            _parent=self,
            _dependencies=self._dependencies.copy()
        )
        new_frame.operations.append(Filter(predicate))
        return new_frame
    
    def with_columns(self, exprs: Union[Expr, 'jdf.ops.Operation', List[Union[Expr, 'jdf.ops.Operation']]] = None, **named_exprs: Any) -> DataFrame:
        """Add or modify columns.
        
        Can accept:
        - A single Expr or Operation object
        - A list of Expr or Operation objects
        - Keyword arguments for named expressions (deprecated, for backward compatibility)
        
        Examples:
            # Single expression
            df.with_columns(col("x") * 2)
            
            # List of expressions (Polars-style)
            df.with_columns([
                col("x") * 2,
                col("y") + 1
            ])
            
            # Keyword arguments (deprecated)
            df.with_columns(x2=col("x") * 2)
        """
        all_exprs = []
        
        # Process the main argument
        if exprs is not None:
            if isinstance(exprs, list):
                # List of expressions
                for expr in exprs:
                    # Check if it's an OpFunction from @op decorator
                    if hasattr(expr, '__class__') and expr.__class__.__name__ == 'OpFunction' and hasattr(expr, 'func'):
                        # It's an OpFunction from @op decorator
                        all_exprs.append(expr)
                    elif isinstance(expr, Expr):
                        all_exprs.append(expr)
                    else:
                        from jdf.expression import lit
                        all_exprs.append(lit(expr))
            else:
                # Single expression
                if hasattr(exprs, '__class__') and exprs.__class__.__name__ == 'OpFunction' and hasattr(exprs, 'func'):
                    # It's an OpFunction from @op decorator
                    all_exprs.append(exprs)
                elif isinstance(exprs, Expr):
                    all_exprs.append(exprs)
                else:
                    from jdf.expression import lit
                    all_exprs.append(lit(exprs))
        
        # Process keyword arguments (for backward compatibility)
        for name, expr in named_exprs.items():
            if isinstance(expr, Expr):
                all_exprs.append(expr.alias(name))
            else:
                from jdf.expression import lit
                all_exprs.append(lit(expr).alias(name))
        
        # If no expressions provided, raise an error
        if not all_exprs:
            raise ValueError("with_columns() requires at least one expression")
        
        new_frame = DataFrame(
            operations=[],  # Don't copy parent operations
            data=None,
            schema=self.schema,
            name=self.name,
            _parent=self,
            _dependencies=self._dependencies.copy()
        )
        new_frame.operations.append(WithColumns(all_exprs))
        return new_frame
    
    def groupby(self, *by: str) -> GroupBy:
        """Group by columns.
        
        Returns a GroupBy object that supports:
        - .agg(): For reduction operations (sum, mean, etc.)
        - .map(): For transformations (zscore, residuals, etc.)
        """
        from jdf.groupby import GroupBy
        # Convert to list of column names
        by_cols = list(by)
        return GroupBy(self, by_cols)
    
    
    def group_by_dynamic(
        self,
        index_column: str,
        every: str,
        period: Optional[str] = None,
        offset: Optional[str] = None,
        by: Optional[Union[str, List[str]]] = None,
        closed: str = "left"
    ) -> GroupByDynamic:
        """Create dynamic time-based groups.
        
        Similar to Polars' group_by_dynamic, creates time windows for aggregation.
        
        Args:
            index_column: Datetime column to use as index
            every: Window size (e.g., "1h", "1d", "1w")
            period: Period for overlapping windows (defaults to 'every')
            offset: Offset from start
            by: Additional grouping columns
            closed: Whether intervals are closed ("left", "right", "both", "neither")
            
        Returns:
            GroupByDynamic object for aggregation
        """
        from jdf.rolling import GroupByDynamic
        
        # Convert by to list
        if isinstance(by, str):
            by = [by]
        
        return GroupByDynamic(
            frame=self,
            index_column=index_column,
            every=every,
            period=period,
            offset=offset,
            by=by,
            closed=closed
        )
    
    def with_sym_columns(self, *columns: str) -> 'DataFrame':
        """Convert string columns to symbol columns (like KDB sym type).
        
        Symbol columns are interned strings stored as integers for:
        - Efficient comparison and joining (traceable)
        - Reduced memory usage
        - Faster operations
        
        Args:
            columns: Column names to convert to symbols
            
        Returns:
            DataFrame with specified columns as symbol type
            
        Example:
            >>> df = df.with_sym_columns('symbol', 'exchange')
            >>> # Now joins on these columns will be traceable
        """
        if not columns:
            return self
        
        # Mark columns as symbol type in schema
        new_schema = None
        if self.schema:
            from jdf.dtypes import get_symbol_column_type
            new_column_types = self.schema.column_types.copy()
            for col in columns:
                if col in self.schema.columns:
                    new_column_types[col] = get_symbol_column_type()
            
            new_schema = Schema(
                columns=self.schema.columns,
                dtypes=self.schema.dtypes,
                column_types=new_column_types
            )
        
        new_frame = DataFrame(
            operations=self._collect_all_operations().copy(),
            data=self.data,
            schema=new_schema,
            name=self.name,
            _parent=self,
            _dependencies=self._dependencies.copy()
        )
        
        return new_frame
    
    def _create_keyed(self, *columns: str) -> 'KeyedDataFrame':
        """Internal method to create keyed table for optimized joins.
        
        This is used internally by join operations for KDB-style performance.
        Not exposed to users to avoid confusion with unsupported operations.
        
        Args:
            columns: Column names to use as keys
            
        Returns:
            KeyedDataFrame with specified key columns
        """
        from jdf.keyed import KeyedDataFrame
        return KeyedDataFrame(frame=self, key_columns=list(columns))
    
    
    def lj(self, right: 'DataFrame', on: Union[str, List[str]]) -> 'DataFrame':
        """Left join with automatic keying for KDB-style performance.
        
        Performs a left join with first-match semantics.
        For duplicate keys in right table, only first match is used.
        
        Args:
            right: DataFrame to join with (will be automatically keyed)
            on: Column(s) to join on
            
        Returns:
            DataFrame with joined data
            
        Example:
            >>> trades.lj(quotes, on='symbol')
            >>> trades.lj(quotes, on=['symbol', 'exchange'])  # Multi-column
        """
        from jdf.joins import LeftJoin
        
        # Auto-key the right DataFrame
        key_cols = [on] if isinstance(on, str) else on
        right_keyed = right._create_keyed(*key_cols)
        
        # Track dependency
        new_deps = self._dependencies.copy()
        if right.name:
            new_deps.add(right.name)
        
        # Get the root data from left side
        left_root = self._find_root()
        left_data = left_root.data
        
        new_frame = DataFrame(
            operations=self._collect_all_operations().copy(),
            data=left_data,  # Use root data from left side
            schema=self.schema,  # Keep original schema for now
            name=self.name,
            _parent=None,
            _dependencies=new_deps
        )
        
        new_frame.operations.append(LeftJoin(right_keyed=right_keyed))
        return new_frame
    
    def aj(self, right: 'DataFrame', on: List[str], 
           time_col: Optional[str] = None) -> 'DataFrame':
        """As-of join - time-based join (like KDB aj).
        
        Does NOT require keyed tables. Automatically sorts data if needed.
        Matches on equality for all columns except time, which uses <=.
        
        Args:
            right: DataFrame to join with
            on: Column names to join on (last is time if time_col not specified)
            time_col: Explicit time column name (optional)
            
        Returns:
            DataFrame with as-of joined data
            
        Example:
            >>> # Join trades with most recent quote
            >>> trades.aj(quotes, on=['symbol', 'time'])
            >>> # Or with explicit time column
            >>> trades.aj(quotes, on=['symbol'], time_col='timestamp')
        """
        from jdf.joins import AsofJoin
        
        if time_col is None:
            # Last column in 'on' is the time column
            if not on:
                raise ValueError("aj requires at least one column in 'on'")
            time_col = on[-1]
            key_cols = on[:-1]
        else:
            key_cols = on
        
        # Track dependency
        new_deps = self._dependencies.copy()
        if right.name:
            new_deps.add(right.name)
        
        # Get the root data from left side
        left_root = self._find_root()
        left_data = left_root.data
        
        new_frame = DataFrame(
            operations=self._collect_all_operations().copy(),
            data=left_data,  # Use root data from left side
            schema=self.schema,  # Keep original schema for now
            name=self.name,
            _parent=None,
            _dependencies=new_deps
        )
        
        new_frame.operations.append(
            AsofJoin(
                right_frame=right,
                key_columns=key_cols,
                time_column=time_col,
                auto_sort=True
            )
        )
        return new_frame
    
    def ij(self, right: 'DataFrame', on: Union[str, List[str]]) -> 'DataFrame':
        """Inner join with automatic keying for KDB-style performance.
        
        Returns only rows where keys match in both tables.
        Uses first-match semantics for duplicate keys.
        
        Args:
            right: DataFrame to join with (will be automatically keyed)
            on: Column(s) to join on
            
        Returns:
            DataFrame with only matching rows
            
        Example:
            >>> trades.ij(quotes, on='symbol')  # Only matching symbols
            >>> trades.ij(quotes, on=['symbol', 'exchange'])  # Multi-column
        """
        from jdf.joins import InnerJoin
        
        # Auto-key the right DataFrame
        key_cols = [on] if isinstance(on, str) else on
        right_keyed = right._create_keyed(*key_cols)
        
        # Track dependency
        new_deps = self._dependencies.copy()
        if right.name:
            new_deps.add(right.name)
        
        # Get the root data from left side
        left_root = self._find_root()
        left_data = left_root.data
        
        new_frame = DataFrame(
            operations=self._collect_all_operations().copy(),
            data=left_data,  # Use root data from left side
            schema=self.schema,  # Keep original schema for now
            name=self.name,
            _parent=None,
            _dependencies=new_deps
        )
        
        new_frame.operations.append(InnerJoin(right_keyed=right_keyed))
        return new_frame
    
    def collect(self, data: Optional[Dict[str, pl.DataFrame]] = None) -> pl.DataFrame:
        """Execute the lazy operations and return a Polars DataFrame.
        
        Args:
            data: Optional dictionary mapping DataFrame names to Polars DataFrames.
                  Required if this DataFrame was initialized without data.
        
        Returns:
            Polars DataFrame with the results
        """
        from jdf.compute import execute_operations
        
        # Check if we need external data
        dependencies = self.get_dependencies()
        if dependencies:
            if data is None:
                raise ValueError(f"DataFrame requires data for: {dependencies}")
            missing = dependencies - set(data.keys())
            if missing:
                raise ValueError(f"Missing data for: {missing}")
        
        # Find the root DataFrame with data
        root = self._find_root()
        
        # Get source data
        if root.data is not None:
            # DataFrame was initialized with data
            source_pl = root.data
        elif data is not None and root.name is not None:
            # DataFrame needs external data
            if root.name not in data:
                raise ValueError(f"No data provided for DataFrame '{root.name}'")
            source_pl = data[root.name]
        else:
            raise ValueError("No data available. Provide data parameter to collect()")
        
        # Convert Polars to JAX arrays using proper type handling
        source_jax = {}
        column_types = {}
        
        # Get or infer column types
        for col_name in source_pl.columns:
            series = source_pl[col_name]
            
            # Check if we have type info in schema
            if root.schema and col_name in root.schema.column_types:
                col_type = root.schema.column_types[col_name]
            else:
                # Infer type from series
                col_type = infer_column_type(series)
            
            column_types[col_name] = col_type
            
            # Convert to JAX or numpy based on type
            source_jax[col_name] = convert_to_jax(series, col_type)
        
        # Collect all operations from root to current
        all_ops = self._collect_all_operations()
        
        # Execute operations
        result_data = execute_operations(source_jax, all_ops)
        
        # Convert back to Polars with proper type restoration
        polars_series = []
        for col_name, array in result_data.items():
            # Get column type if available
            col_type = column_types.get(col_name)
            
            if col_type:
                # Use proper conversion
                series = convert_from_jax(array, col_type, col_name)
            else:
                # Try to infer type for new columns created by datetime operations
                inferred_col_type = self._infer_datetime_column_type(col_name, array, all_ops)
                
                if inferred_col_type:
                    series = convert_from_jax(array, inferred_col_type, col_name)
                else:
                    # Fallback to basic conversion
                    if isinstance(array, jnp.ndarray):
                        np_array = np.array(array)
                    else:
                        np_array = array
                    series = pl.Series(col_name, np_array)
            
            polars_series.append(series)
        
        # Create DataFrame from series
        if polars_series:
            return pl.DataFrame(polars_series)
        else:
            return pl.DataFrame()
    
    def _find_root(self) -> DataFrame:
        """Find the root DataFrame in the chain."""
        current = self
        while current._parent is not None:
            current = current._parent
        return current
    
    def _collect_all_operations(self) -> list[Operation]:
        """Collect all operations from root to current."""
        if self._parent is None:
            return self.operations
        else:
            return self._parent._collect_all_operations() + self.operations
    
    def explain(self) -> str:
        """Explain the query plan."""
        all_ops = self._collect_all_operations()
        lines = ["Query Plan:"]
        for i, op in enumerate(all_ops):
            lines.append(f"  {i+1}. {op}")
        return "\n".join(lines)
    
    def to_xla_ir(self) -> Dict[str, Any]:
        """Convert DataFrame operations to XLA IR representation.
        
        Returns a DAG where:
        - Leaf nodes are dependent DataFrames
        - Internal nodes are operations
        - Simple DataFrames compile to minimal XLA
        
        Returns:
            Dictionary containing the operation DAG and XLA IR information
        """
        from jdf.xla_ir import DataFrameToXLA
        converter = DataFrameToXLA(self)
        return converter.to_xla_ir()
    
    def compile(self) -> Callable:
        """Compile DataFrame operations to an optimized JAX function.
        
        Returns:
            JIT-compiled function for executing the DataFrame operations
        """
        from jdf.xla_ir import XLACompiler
        compiler = XLACompiler(self)
        return compiler.compile()
    
    def get_stable_hlo(self) -> str:
        """Get StableHLO representation of this DataFrame's operations.
        
        Returns:
            StableHLO representation as text that can be converted to C++
        """
        from jdf.xla_ir import XLACompiler
        compiler = XLACompiler(self)
        return compiler.get_stable_hlo()
    
    def get_dependencies(self) -> set[str]:
        """Get all DataFrame names this DataFrame depends on."""
        if self._parent:
            return self._dependencies | self._parent.get_dependencies()
        return self._dependencies
    
    def _infer_datetime_column_type(self, col_name: str, array: jnp.ndarray, operations: List[Any]) -> Optional['ColumnType']:
        """Infer column type for datetime extraction operations."""
        from jdf.dtypes import ColumnType, TemporalType
        from jdf.datetime import DateExtractExpr
        from jdf.operations import WithColumns
        from jdf.expression import Alias
        
        # Look through operations to find datetime extractions
        from jdf.operations import Select
        
        for op in operations:
            if isinstance(op, (WithColumns, Select)):
                for expr in op.expressions:
                    # Handle aliased expressions
                    if isinstance(expr, Alias) and expr.name == col_name:
                        if isinstance(expr.expr, DateExtractExpr):
                            component = expr.expr.component
                            if component == "date":
                                return ColumnType(
                                    jax_dtype=jnp.int32,
                                    semantic_type=TemporalType.DATE_INT,
                                    polars_dtype=pl.Date
                                )
                            elif component == "time":
                                return ColumnType(
                                    jax_dtype=jnp.int64,
                                    semantic_type=TemporalType.TIME_NS,
                                    polars_dtype=pl.Time
                                )
                    # Handle non-aliased datetime extractions
                    elif isinstance(expr, DateExtractExpr):
                        # Generate expected column name
                        expected_name = f"{expr.column.name}_{expr.component}"
                        if col_name == expected_name or col_name.endswith(f"_{expr.component}"):
                            if expr.component == "date":
                                return ColumnType(
                                    jax_dtype=jnp.int32,
                                    semantic_type=TemporalType.DATE_INT,
                                    polars_dtype=pl.Date
                                )
                            elif expr.component == "time":
                                return ColumnType(
                                    jax_dtype=jnp.int64,
                                    semantic_type=TemporalType.TIME_NS,
                                    polars_dtype=pl.Time
                                )
        
        return None
    
    def __getstate__(self) -> Dict[str, Any]:
        """Custom pickling to preserve complete operation DAG.
        
        This ensures the quant → dev workflow works correctly:
        - Preserves all operations and dependencies
        - Maintains schema information
        - Serializes external data references
        - Captures symbol table state
        """
        state = {
            'operations': self.operations,
            'data': self.data,  # This will be None for most DataFrames
            'schema': self.schema,
            'name': self.name,
            '_parent': self._parent,  # Preserves DAG structure
            '_dependencies': self._dependencies,
            'version': '1.0',  # For future compatibility
        }
        
        # Capture symbol table state if we have symbol columns
        if self.schema and self.schema.column_types:
            from jdf.dtypes import SemanticType
            from jdf.sym_type import get_symbol_table
            
            symbol_cols = []
            for col, col_type in self.schema.column_types.items():
                if hasattr(col_type, 'semantic_type') and col_type.semantic_type == SemanticType.SYMBOL:
                    symbol_cols.append(col)
            
            if symbol_cols:
                # Serialize symbol table state for these columns
                symbol_table = get_symbol_table()
                state['symbol_table_state'] = {
                    'str_to_int': symbol_table._str_to_int.copy(),
                    'int_to_str': symbol_table._int_to_str.copy(),
                    'next_id': symbol_table._next_id,
                    'symbol_columns': symbol_cols
                }
        
        # Add metadata for debugging/validation
        state['metadata'] = {
            'operation_count': len(self._collect_all_operations()),
            'dependencies': list(self.get_dependencies()),
            'has_data': self.data is not None,
            'schema_columns': list(self.schema.columns) if self.schema else []
        }
        
        return state
    
    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Custom unpickling to restore complete operation DAG.
        
        Restores the DataFrame exactly as it was when pickled,
        including all dependencies and symbol table state.
        """
        # Restore basic attributes
        self.operations = state['operations']
        self.data = state['data']
        self.schema = state['schema']  
        self.name = state['name']
        self._parent = state['_parent']
        self._dependencies = state['_dependencies']
        
        # Restore symbol table state if present
        if 'symbol_table_state' in state:
            from jdf.sym_type import get_symbol_table
            symbol_table = get_symbol_table()
            symbol_state = state['symbol_table_state']
            
            # Clear existing state and restore
            symbol_table.clear()
            symbol_table._str_to_int = symbol_state['str_to_int']
            symbol_table._int_to_str = symbol_state['int_to_str']
            symbol_table._next_id = symbol_state['next_id']
        
        # Validate integrity (optional, for debugging)
        if 'metadata' in state:
            metadata = state['metadata']
            current_op_count = len(self._collect_all_operations())
            if current_op_count != metadata['operation_count']:
                import warnings
                warnings.warn(f"Operation count mismatch after unpickling: "
                            f"expected {metadata['operation_count']}, got {current_op_count}")
    
    def pickle_save(self, filepath: str) -> None:
        """Save DataFrame to pickle file with complete DAG preservation.
        
        This is the recommended way for quants to save DataFrames for devs.
        
        Args:
            filepath: Path to save the pickle file
            
        Example:
            >>> df = trades.lj(quotes.xkey('symbol')).with_columns(...)
            >>> df.pickle_save('complex_trading_strategy.pkl')  # Hand to dev
        """
        import pickle
        
        with open(filepath, 'wb') as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    @classmethod
    def pickle_load(cls, filepath: str) -> 'DataFrame':
        """Load DataFrame from pickle file.
        
        This is how devs can load DataFrames from quants and immediately
        call get_stable_hlo() for C++ integration.
        
        Args:
            filepath: Path to the pickle file
            
        Returns:
            Fully restored DataFrame with complete operation DAG
            
        Example:
            >>> df = DataFrame.pickle_load('complex_trading_strategy.pkl')
            >>> hlo_code = df.get_stable_hlo()  # Ready for C++
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    def __repr__(self) -> str:
        root = self._find_root()
        source = f"data={root.data is not None}" if root.name is None else f"name='{root.name}'"
        deps = self.get_dependencies()
        deps_str = f", deps={deps}" if deps else ""
        return f"DataFrame({source}, ops={len(self._collect_all_operations())}{deps_str})"


