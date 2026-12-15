from io import BytesIO

import pandas as pd


def generate_csv(
    dataframe: pd.DataFrame,
) -> bytes:
    """
    Generate UTF-8 CSV export.
    """

    return dataframe.to_csv(
        index=False,
        encoding="utf-8-sig",
    ).encode("utf-8-sig")
    
def generate_guardrail_csv(
    dataframe: pd.DataFrame,
) -> bytes:

    return dataframe.to_csv(
        index=False,
        encoding="utf-8-sig",
    ).encode("utf-8-sig")
