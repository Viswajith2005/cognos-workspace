import pandas as pd
from typing import Dict, Optional

class GlobalDataState:
    _instance = None
    _dataframes: Dict[str, pd.DataFrame] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(GlobalDataState, cls).__new__(cls)
        return cls._instance

    def register_dataframe(self, file_path: str, df: pd.DataFrame):
        """
        Stores a DataFrame keyed by file path.
        """
        self._dataframes[file_path] = df
        print(f"GlobalState: Registered DataFrame for {file_path}")

    def get_dataframe(self, file_path: str) -> Optional[pd.DataFrame]:
        return self._dataframes.get(file_path)

    def clear(self):
        self._dataframes.clear()

# Singleton Instance
data_state = GlobalDataState()
